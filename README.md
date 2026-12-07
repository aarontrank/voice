# voice_analyzer

Learns a person's writing voice from a corpus of their work, then scores new writing 0–100
on how closely it matches, and says what to change. It is built so that an AI agent can
measure its own drafts and revise until they match. Everything runs locally; the tool makes
no network requests.

A passage of *Tom Sawyer*, scored against a profile of *Huckleberry Finn* (shortened):

```
$ voice_analyzer -p twain -a tom.txt --verify

SCORE  69/100   confidence: high
       pass mark 96 for 519 words — not reached

VERIFY  5 redraws of the uncapped style score; the one that disagrees most: 70 (+1)
        HOLDS — every redraw agrees with the first score

DO THIS FIRST
  1. Rewrite passive constructions as active. Name who did the thing. (13 fewer per 1,000
     words, about 7 in a draft this long)
  2. Sentence lengths swing more than the author's. Even out the extremes: fewer very long
     sentences next to very short ones. (1.3 here; the author averages 0.82)

PASSAGE HEAT MAP
     85-252   ··········   0  The crowd filed up the aisles : the aged and needy  <- weakest
    252-382   █████████·  92  He always brought his mother to church , and was the pride
    355-494   █████████·  93  The choir always tittered and whispered all through service .
```

Same author, different narrator: the tool matches a *voice*, not an identity. It is not a
plagiarism detector, an AI-text detector, or a judge of quality.

## Install

Needs a Rust toolchain (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`).

```bash
./install.sh                    # --prefix DIR, --no-skill, --symlink (for development)
voice_analyzer --rebuild --all  # after every update
./uninstall.sh                  # leaves your archive alone; --purge deletes it
```

The installer builds the program, copies it to `~/.local/bin`, installs the Claude Code
skill and runs a self-test. Your writing is kept in `~/.voice_analyzer/`.

## Getting started

**1. Add your writing, tagged by register.**

```bash
voice_analyzer -p me -i ~/writing/essays --recursive --tag essay
voice_analyzer -p me -i ~/mail/sent      --recursive --tag email
```

Reads `.txt`, `.md`, `.html`, `.docx` and `.pdf`. Adding the same file twice does nothing.
Quoted replies and block quotes are left out, and so are headings, tables and code blocks.

Tags matter. People write differently in an email and an essay, and a profile of one does
not recognise the other. `--default-register essay` sets what drafts are compared with;
`--tag email` overrides it for one command.

**2. Check what you have:** `voice_analyzer -p me --stats`

| | For any score | Worth trusting |
|---|---|---|
| Whole profile | 10 documents and 15,000 words | 20 documents and 50,000 words |
| One register | 8 documents and 5,000 words | |

An AUC under 0.8 means the profile does not reliably tell you from other people. If near-duplicates
are listed (drafts of one piece, say), keep one of each set and `--forget` the rest.

**3. Use it.**

```bash
voice_analyzer -p me --exemplars notes.md          # your passages on the same subject
voice_analyzer -p me -a draft.md                   # score, and what to fix
voice_analyzer -p me -a draft.md --verify          # before trusting a pass
voice_analyzer -p me -a post-v2.md --revises post.md   # a piece already added
voice_analyzer -p me -a draft.md --against ben     # you, or just competent prose?
```

Or ask Claude Code to write something in your voice; the skill runs the loop.

**4. For better scores, build your own background.** Every score compares a draft with how
other people write. The shipped background is 579 documents of mostly modern web text. One
that resembles what you write is the biggest improvement left (see the table below).

```bash
voice_analyzer --build-background ~/reading/
voice_analyzer --rebuild --all
```

Use writing by many *other* people: 200+ documents, 2M+ words, 20+ authors. Each file counts
as one document, so split books into chapters. `--add-background DIR` adds new files later.

## Reading a result

**The pass mark depends on length.** It is the score that 75% of your own passages of that
length reach. `--stats` lists it for 100 to 1,600 words.

**Exit codes**

| Code | Meaning |
|---|---|
| 0 | The draft passed, or another command succeeded |
| 1 | Usage or file error |
| 2 | Below the pass mark (or your `--threshold`) |
| 3 | No score is possible. `no_score_reason` in the JSON says why |
| 4 | Stored data is out of date. The message says what to run, usually `--rebuild` |

**What to fix.** `DO THIS FIRST` lists only habits at least 2 of the author's own standard
deviations off, for a draft of that length. A short draft is judged against short passages.
Fix one or two things, then score again. Stop at the pass mark; chasing 100 makes the writing worse.

**Phrases.** A signature phrase is "missing" only if at least 3 uses were expected in a draft that
long. Words you never use are reported, including a built-in list of about 130 that machine
drafts overuse ("delve", "testament to"). That list is only compared with your own habits,
and needs a corpus of 10,000 words.

**Copying.** If too many 8-word runs also appear in the corpus, the score is capped at 60. The limit
is 2%, or more for authors who repeat themselves, but never above 20%. `style_score` is
the score before the cap.

**`--verify`** redraws the random part of the score five times: `holds`, `soft` (treat as
provisional) or `overfit` (do not trust it).

## How well does it work

Six novelists (Austen, Dickens, Doyle, Melville, Twain, Wilde). Each profile is trained on one
book and tested on another, with 1,705 passages scored through the command line.

| Words in the draft | 100 | 200 | 400 | 800 | 1600 |
|---|---|---|---|---|---|
| Ranking (AUC: 0.5 is chance, 1 is perfect) | .713 | .753 | .773 | .753 | .814 |
| Author's own unseen text passing | .49 | .54 | .46 | .35 | .40 |
| The other novelists' text passing | .23 | .18 | .12 | .06 | .03 |
| Features wrongly flagged on own text (.05 is ideal) | .055 | .050 | .056 | .063 | .075 |

- **Similar writers get confused, above all in short drafts.** At 100 words, almost a quarter
  of other novelists' passages pass. Under 200 words, a pass is weak evidence.
- **A different kind of book fails.** Wilde's novel and his prison letter never pass
  against each other. One book is not a whole voice: own text passes less than the 75% target.
- **A matching background helps.** In a smaller test (`tools/validate`), with other Victorian novels
  as the background:

| Words in the draft | 100 | 200 | 400 | 800 | 1600 |
|---|---|---|---|---|---|
| AUC, shipped background | .762 | .728 | .802 | .817 | .836 |
| AUC, period background | .842 | .797 | .863 | .876 | .909 |
| Others passing, shipped | .19 | .15 | .07 | .05 | .02 |
| Others passing, period | .06 | .04 | .01 | .01 | .00 |

These are old novels, used because they are free to share. Expect other numbers on modern
writing. A score is a model estimate, not a probability of authorship.

## How it works

Each document becomes 1,389 numbers: sentence rhythm, function words, punctuation, character
and part-of-speech patterns, syntax, stance, vocabulary and structure. Three scorers compare a
draft with the profile:

- **Burrows's Delta**: how unusual the draft's and the author's word habits are, relative to other people.
- **Deviation**: how far each habit is from the author's, measured in the author's own variation.
- **Impostors**: in 250 rounds on random subsets of the numbers, how often the draft is closer
  to the author than to each of 25 other texts.

They count equally. A fit for each length, on the author's passages and other people's, turns the
result into 0–100. The background also holds generic machine-written drafts, up to a quarter of
the texts, because such a draft is the usual alternative to the author's own.

The same input and seed always give the same score. `plan.md` records the design decisions and the
evidence behind them.

## More commands

`voice_analyzer --help` lists every flag; [skill/reference.md](skill/reference.md) explains the
JSON and batch files.

| Command | Use |
|---|---|
| `--compare A B` | Two drafts side by side |
| `--explain rhythm` (`-a draft.md`) | One feature or family in detail, next to a draft |
| `--ls-corpus`, `--forget SHA\|PATH` | List documents, remove one |
| `--rebuild --since 2020-01-01` | Use only newer writing. Kept until `--rebuild --all-dates` |
| `--batch FILE.json` | Add, replace and remove many documents in one step, with book groups |
| `--evaluate-groups --against A,B` | Hold out each book and see which profile is nearest |
| `--export F.vaprof`, `--import F.vaprof` | Move a profile. `--with-corpus` includes the writing itself |

Give chapters of one book the same `group` in a batch file. Calibration then holds out the
whole book, so a passage is not recognised by its characters.

## Development

```bash
cargo test --release
cargo run --release -p validate -- data/validation             # exits 1 outside its floors
cargo run --release -p validate -- data/validation data/valbg  # with the period background
```

`crates/core` holds the logic and never prints; `crates/cli` is the command; `tools/` trains the
tagger, builds the background and runs the validation. After changing how text is read or
measured, raise `EXTRACTOR_VERSION`, or old vectors will be mixed with new ones.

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
