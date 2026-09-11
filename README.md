# voice_analyzer

Learns a person's writing voice from a corpus of their work, then scores new writing
0–100 on how likely it is to have come from that voice — with a ranked, actionable list
of what to change.

Built so an AI agent can measure its own drafts against a body of work and revise until
it matches. Everything runs locally; the tool makes no network requests.

Real output, on a draft with one off-voice paragraph spliced into otherwise
characteristic writing:

```
$ voice_analyzer -p aaron -a draft.md --verify

SCORE  95/100   confidence: high
       95% interval 51..92 across passages
       pass mark 96 — not reached

VERIFY  reseeded score 95 (+0), tolerance +/-3
        HOLDS — the match survived a different sampling of the metric

DO THIS FIRST
  1. Too many nouns built from verbs (-tion, -ment, -ity). Turn them back into verbs:
     'the implementation of X' becomes 'implementing X'. (18 too many in a document
     this length)
  2. Sentence lengths swing more than the author's. Even out the extremes — fewer very
     long sentences next to very short ones. (0.82 versus the author's 0.65)
  3. The author refers to people and things with pronouns far more than this.
     Impersonal prose reads as a different writer. (8 too few in a document this length)

PASSAGE HEAT MAP
      0-142   █████████·  92  Entry 2
     71-213   █████████·  90  I keep circling this.
    142-296   ░░········  20  We shipped it.                            <- weakest
    219-356   ▓▓▓▓▓▓····  64  Furthermore, the evaluation of these outcomes should be
    287-431   █████████·  94  It took a week to admit the obvious thing.

Within 1 point of the pass mark. One or two targeted edits from the ranked list should
close it -- change one dimension at a time so you can see which moved the score.
```

Note the confidence interval: the document scores 95 overall, but its passages range
51–92. That spread is the spliced paragraph, and the heat map locates it exactly.

---

## Table of contents

- [What it does](#what-it-does)
- [Install](#install)
- [Getting started](#getting-started)
- [How scoring works](#how-scoring-works)
- [The revision loop](#the-revision-loop)
- [Command reference](#command-reference)
- [How well does it work](#how-well-does-it-work)
- [Architecture](#architecture)
- [Development](#development)
- [Licensing](#licensing)

---

## What it does

Three things:

1. **Ingest** — archives your writing, content-addressed, and extracts ~1,400 stylometric
   features per document. `.txt`, `.md`, `.html`, `.docx` and `.pdf` are read directly.
2. **Profile** — aggregates those into a voice profile, including *how much you vary*,
   which is what makes any later deviation interpretable.
3. **Analyze** — scores new writing against the profile and says specifically what to
   change.

It answers one question: *does this match this person's writing?* It is not a plagiarism
detector, not an AI-text detector, and not a judge of quality.

### What it measures

Nine families, 1,389 columns per document. Every value is a rate, so documents of
different lengths are directly comparable.

| Family | What it captures |
|---|---|
| **Rhythm** | Sentence length, its spread, burstiness, the long-then-short snap |
| **Function words** | 247 fixed words — the topic-independent backbone of authorship attribution |
| **Punctuation** | Comma, dash, semicolon rates; Oxford comma preference; glyph habits |
| **Character n-grams** | 768 hashed 3/4/5-gram buckets; robust across topics |
| **Syntax** | POS rates, passive voice, nominalization, subordination, sentence openers |
| **Discourse** | Hedging vs. assertion, transitions, conversational openers, pronoun use |
| **POS grams** | 49 tag rates plus 256 hashed bigram buckets |
| **Lexical** | MTLD, Yule's K, Latinate rate, syllable counts |
| **Structure** | Headings, lists, code and link density |

Plus **idiolect** at the report layer: the phrases you reach for constantly, and the ones
everyone else uses that you never do.

---

## Install

Requires a Rust toolchain (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`).

```bash
./install.sh
```

Builds release, symlinks `~/.local/bin/voice_analyzer`, creates `~/.voice_analyzer/`,
installs the Claude Code skill, and runs a 14-check self-test. It asks before touching
your shell profile.

The symlink means a later `cargo build --release` takes effect with no reinstall.

```bash
./install.sh --prefix /usr/local --copy --no-skill   # alternatives
./uninstall.sh                                        # leaves your archive alone
./uninstall.sh --purge                                # deletes it, after confirmation
```

---

## Getting started

### 1. Build a background corpus first

This is the highest-leverage step and it isn't close. Every score is z-scored against a
reference sample of how people write in general. The corpus shipped with the tool is a
580-document bootstrap; replacing it with a well-matched one measured **+0.13 AUC** in
validation — a larger effect than anything else in the tool.

```bash
voice_analyzer --build-background ~/reading/
voice_analyzer --background-stats
```

Point it at saved articles, newsletters, books, exported blogs — modern prose by *many
different people*. Targets: 200+ documents, 2M+ words, and **20+ distinct authors**, which
matters more than word count.

### 2. Ingest your writing, tagged by register

```bash
voice_analyzer -p aaron -i ~/writing/essays --recursive --tag essay
voice_analyzer -p aaron -i ~/mail/sent      --recursive --tag email
```

Tag as you go. Registers are not optional polish: a profile trained on one register scored
its *own author* in another at AUC 0.601, barely above chance. In practice, a short note
scored 67 against its own register and 0 against the essay register of the same profile.

Re-ingesting is safe — documents are content-addressed, so the same file twice is a no-op.
Quoted replies and block quotes are stripped by default; leave that alone for mail
archives, or you will train the profile on everyone you have ever corresponded with.

### 3. Check what you have

```bash
voice_analyzer -p aaron --stats
```

Read three things:

- **adequacy** — below 10 documents / 15,000 words there is no score at all, only
  diagnostics. The tool refuses rather than inventing a number.
- **REGISTERS** — each needs 5 documents / 5,000 words to be usable.
- **CALIBRATION** — AUC under 0.8 means the profile does not reliably separate you from
  other people, and scores are indicative only.

Target for a profile worth trusting: **20+ documents, 50,000+ words, 2+ registers.**

### 4. Use it

```bash
voice_analyzer -p aaron -a draft.md               # score and what to fix
voice_analyzer -p aaron -a draft.md --verify      # before trusting any draft
voice_analyzer -p aaron -a draft.md --against ben # is it you, or just competent prose?
voice_analyzer -p aaron --explain rhythm          # your own habits, in detail
```

Or ask Claude Code to write something in your voice — the skill is installed and drives
the loop itself.

---

## How scoring works

`style_score` is an uncapped 0–100 model score fitted against the training corpus and
reference documents. It is not a validated probability of authorship. `score` retains
the copying cap for draft acceptance; `copy_penalty` reports the point reduction.
Author comparisons and reseeded verification use `style_score` consistently.
`passage_mean_ci95` describes the bootstrap mean of overlapping passage scores;
it is not a confidence interval for the whole-document score. The old `ci95` field is null.

Three independent scorers, fused:

**A. Burrows's Delta** — function-word and character-n-gram rates, expressed in background
standard deviations on both sides before comparison. That is what makes it topic-robust: it
asks how unusual the author and the candidate each are *relative to writing in general*.

**B. Profile-normalized deviation** — every feature measured in units of *the author's own*
variation. An author who varies wildly should not be flagged for varying. This is the
scorer that produces the deviation table.

**C. Impostor verification** — 250 rounds, each resampling 40% of features and 25 random
other writers, counting how often the candidate is closer to the author than to any of
them. Because the feature subset moves every round, there is no fixed target to overfit —
this is the primary defense against gaming the metric.

Those three go through a logistic fit trained on two populations: the author's own
documents scored leave-one-out, and background documents scored against the full profile.
That fit maps distances to model scores. Its reliability depends on corpus composition;
leave-one-chapter-out calibration is not independent-book validation.

### Why there is a floor

Below ~10 documents the logistic fit has too few genuine points to be defined at all — not
imprecise, *undefined*. The tool emits the deviation table (which needs only per-feature
means) and exits 3 without a score. A number people will quote is worse than an error.

### Anti-gaming

Optimizing against a metric corrupts it, and here the "adversary" is your own agent working
on your behalf — so the real risk is self-deception, not attack.

- **Randomized feature subsets** — no fixed target (the primary defense).
- **`--verify`** — rescores with a fresh seed and a different impostor draw. A match that
  survives resampling is stable under that perturbation; this does not establish authorship.
  Verification reports uncapped scores and whether both draws met the style threshold.
- **Verbatim-overlap cap** — copying the author's sentences moves every metric at once, so
  high overlap caps the score. The threshold is derived from how much the author repeats
  *themselves* across their own documents, not a constant.
- **Symmetric overshoot** — being 3σ *above* the author's em-dash rate is penalized exactly
  like being below. Phrase-stuffing is detected and reported as pastiche.
- **Full disclosure** — the tool does *not* hide its weights. An agent holding the binary
  can recover them by probing anyway; secrecy would cost every honest iteration and buy a
  speed bump. Detection beats concealment.

---

## The revision loop

```
1. Prime from `--stats` — read the voice profile before drafting, not after
2. Draft, then: voice_analyzer -p NAME -a draft.md --json
3. exit 2 → fix the worst passage, then next_actions one or two at a time; repeat
4. exit 0 → voice_analyzer -p NAME -a draft.md --verify    ← required
5. Check verdict, threshold_holds, and copying diagnostics; reseed stability alone is not acceptance
```

Exit codes: `0` pass · `1` usage/IO · `2` below threshold · `3` profile too small ·
`4` stored data predates a change (run `--rebuild`).

The JSON is the contract. Act on `next_actions` first, then `passages` (find the lowest and
rewrite it), then `top_deviations` in order of `|z|`. Do not optimize the score directly —
optimize the deviations and the score follows.

**Rules that matter:** fix rhythm before vocabulary; change one or two dimensions per pass
or they trade off invisibly; never insert signature phrases mechanically; stop at the pass
mark or when `loop_advice` says the remaining gap is inside the author's own variation.
Chasing 100 is the failure mode.

---

## Command reference

### Actions
| Flag | Meaning |
|---|---|
| `-i, --ingest PATH...` | Ingest files or directories |
| `-a, --analyze PATH` | Score a file (`-` reads stdin) |
| `-p, --profile NAME` | Profile to use (env `VOICE_PROFILE`) |
| `--list` / `--stats` / `--ls-corpus` | Inspect |
| `--create` / `--delete NAME --yes` | Manage profiles |
| `--forget PATH\|SHA` | Remove one archived document |
| `--rebuild` | Recompute everything from the archive |
| `--export FILE.vaprof` / `--import FILE.vaprof` | Move a profile |
| `--self-test` / `--uninstall` | Verify or remove this build |

### Ingest
`--tag TAG[,TAG]` · `--title` · `--date YYYY-MM-DD` · `--recursive` · `--exclude GLOB` ·
`--no-strip-quotes` · `--keep-code` · `--dry-run` (prints the extracted vector, writes
nothing)

### Analysis
`--json` · `--verify` · `--threshold N` · `--top N` · `--full` · `--chunk N` · `--seed N` ·
`--tag NAME` (score against one register) · `--since`/`--until` (date-window the profile) ·
`--against NAME[,NAME]` · `--compare A B` · `--explain FEATURE|FAMILY`

### Background
`--build-background DIR` · `--add-background DIR` · `--background-stats`

---

## How well does it work

Validated against six public-domain authors — Austen, Dickens, Doyle, Melville, Twain,
Wilde — each **trained on one book and tested on a different one**, so topic and character
names cannot leak. `cargo run --release -p validate -- data/validation data/valbg`.

| Background | Pooled AUC | Own-author mean | Other-author mean |
|---|---|---|---|
| Shipped bootstrap | 0.756 | 76.8 | 57.7 |
| Period-matched | **0.885** | 66.7 | **9.6** |

Two things that measurement settled:

- **Background quality is a ceiling on score quality.** Identical authors, identical test,
  only the background changed: +0.13 AUC. This is why `--build-background` matters more
  than it looks.
- **A single-register profile does not recognise its own author elsewhere.** Wilde trained
  on *De Profundis* scored *Dorian Gray* at AUC 0.601 while every other author scored
  0.85–1.00. That is the case for `--tag`.

The embedded POS tagger scores **94.96%** on held-out UD English (82.4% on unseen words),
which is the realistic ceiling for an averaged perceptron on 405k training tokens of web
and academic text.

Caveat worth stating: those are 19th-century novels, chosen because they are unambiguously
distinct voices in the public domain. They are not the register this tool is built for, and
absolute numbers will differ on contemporary prose.

---

## Architecture

Rust, two crates. `core` holds all logic and never prints or exits; `cli` owns exit codes,
argument parsing and rendering.

```
crates/core/         normalize, segment, tagger, features, profile,
                     calibrate, score, idiolect, verbatim, bundle
crates/cli/          the binary
tools/train-tagger   trains the embedded POS tagger (run once)
tools/build-background  builds the reference corpus
tools/validate       the statistical validation suite
skill/               the Claude Code skill
assets/              embedded tagger and background corpus
plan.md              the full design, with every decision and why
```

**Storage** lives in `~/.voice_analyzer/`. Documents are content-addressed by SHA-256; the
raw bytes are archived before anything is transformed, and every derived artifact —
vectors, profile, calibration, idiolect, verbatim index — is reproducible from them with
`--rebuild`. That is what lets the feature set change without losing data.

**Determinism** is a requirement, not a nicety: the same input and seed must give a
byte-identical score across runs and thread counts, or an agent cannot tell a real
improvement from sampling noise.

`plan.md` documents 19 numbered design decisions and the reasoning behind each — including
two that measurement reversed, and several places where a target was retired rather than
met because the reason for it had gone away.

---

## Development

```bash
cargo test --release              # 144 tests
cargo run --release -p validate -- data/validation data/valbg
./target/release/voice_analyzer --self-test
```

Regenerating the embedded assets (rarely needed — changing them invalidates stored
profiles):

```bash
# treebanks: see the fetch commands in plan.md §14
cargo run --release -p train-tagger -- --iters 10
cargo run --release -p build-background -- data/treebanks assets
```

---

## Licensing

**MIT** (see `LICENSE`). Every one of the 128 transitive Rust dependencies is
permissive — MIT, Apache-2.0, BSD, Zlib, 0BSD, Unlicense or Unicode-3.0. No copyleft.

If you want the Apache-2.0 patent grant as well, adding `LICENSE-APACHE` and dual-licensing
`MIT OR Apache-2.0` is the Rust ecosystem convention and changes nothing else.

### Why `assets/` is not in this repository

The embedded tagger and background corpus are derived from two Universal Dependencies
treebanks:

| Source | License |
|---|---|
| UD English **EWT** | CC BY-SA 4.0 |
| UD English **GUM** | **CC BY-NC-SA 4.0** — NonCommercial |

GUM's NonCommercial clause would attach to anything derived from it, and
`background_phrases.bin` contains actual n-grams from the source text — the hardest case to
argue is not adapted material. Rather than work around that, the repository ships the code
that builds those artifacts and generates them on your machine. What you build locally is
your own use, and the encumbrance never enters the distribution.

`./install.sh` does this automatically: it downloads the treebanks, trains the tagger, and
builds the background corpus before compiling the binary. One time, a few minutes.

By hand:

```bash
./scripts/fetch-corpora.sh
cargo run --release -p train-tagger -- --iters 10
cargo run --release -p build-background -- data/treebanks assets
cargo build --release -p voice_analyzer_cli
```

The generators are staged so each builds without the asset it produces — that is what the
`default-features = false` in `tools/*/Cargo.toml` is for. Generation is deterministic: same
treebanks, same seed, same bytes.

If you redistribute assets you have generated, you inherit the treebank terms, GUM's
NonCommercial clause included. See `NOTICE`.

*This is a reading of the licenses, not legal advice.*

## Book corpora, batch updates, and evaluation

Use `--batch training.json` for per-chapter titles, tags, dates, normalization options,
and stable book groups. A batch validates every source, stages changes, saves the matrix
once, rebuilds and calibrates once, then replaces the live profile. Unchanged batches
skip parsing, rebuilding, and calibration. Parsed documents are cached by content,
feature schema, tagger version, and normalization options; caches are disposable and
excluded from exports. Nested-phrase deduplication uses an indexed lookup, avoiding
the former quadratic comparison scan. Failed validation leaves the live profile unchanged. An interrupted
commit leaves a journal and retained data for recovery; see the [batch reference](skill/reference.md#batch-corpus-updates).

```bash
voice_analyzer -p lewiscarroll --batch training.json
voice_analyzer -p lewiscarroll --default-register fiction
voice_analyzer -p lewiscarroll -a draft.txt --against janeausten,charlottebronte --json
voice_analyzer -p lewiscarroll --evaluate-groups --tag fiction --against janeausten,charlottebronte,emilybronte,annebronte
```

Register selection is explicit `--tag`, then `--auto-register`, then the stored default
(`whole` unless configured). Rivals use the same selected register; missing or uncalibrated
registers yield no numeric comparison. Auto selection is opt-in and reports its method.
`--compare` follows the same selection rules.

`--evaluate-groups` holds out each complete book group and reports a fixed cosine-distance
nearest-author baseline, book-weighted accuracy, and a confusion table. It does not validate
0–100 scores. Keep related editions/adaptations in one group. Exact test duplicates are
excluded from rivals. Targets with insufficient remaining training are explicitly skipped;
Emily Brontë's single novel cannot supply independent-book validation.

Calibration fingerprints cover profile statistics, corpus membership and normalization,
feature vectors, and reference statistics/vectors. A mismatch or legacy calibration blocks
scoring with a rebuild instruction. `--forget` rebuilds and recalibrates, and deletes the
forgotten text's parsed cache. Export/import preserves fingerprints, groups, and defaults.

The shipped modern treebank background is provisional for literary voices. Its distinct
author count is unknown; documents must not be counted as authors. Directory background
imports also report author diversity as unknown. A suitable literary reference needs
independent authors and books excluded from the target/test corpora. Proper-name phrases
are marked as content and excluded from signature advice using a POS-tagger heuristic;
this is not a complete separation of subject matter from style.
