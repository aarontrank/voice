# voice_analyzer — Implementation Plan

A local-first CLI that learns a person's writing voice from a corpus of their work,
archives that corpus as a recallable repository, and scores new writing 0–100 on how
likely it is to have come from that voice — with a machine-readable diagnostic report
so an AI agent can iterate adversarially until it matches.

**Implementation: Rust**, built as a single self-contained binary. Rationale and engineering
conventions in §13; the decision is settled and the rest of the plan assumes it.

**Scope: personal, non-commercial, never distributed.** This is a locked constraint, not a
default, and it simplifies real things: no redistribution obligations on training data or
reference corpora (§7.4, §13.2), no release engineering, no cross-platform matrix, and an
installer that is a build plus a symlink (§12). The plan still keeps assets swappable and
the archive authoritative (§4), so open-sourcing later would be a weekend, not a rewrite —
but nothing is designed *for* that outcome.

---

## 1. Goals

1. **Ingest** — `voice_analyzer -i draft.md -p aaron` reads a text file, normalizes it,
   archives the original, extracts a stylometric feature vector, and folds it into the
   named voice profile.
2. **Profile** — `-p/--profile` namespaces everything. Many people, many profiles, one tool.
   Profiles are portable (export/import) and versioned.
3. **Analyze** — `voice_analyzer -a candidate.md -p aaron` returns a calibrated 0–100
   certainty that `candidate.md` was written in that voice, plus *why* it scored that way.
4. **Agent-facing** — a Claude Code skill teaches an agent to ingest a body of work and
   then run a write → score → revise loop against the profile, converging on the author's voice.
5. **Installable** — `./install.sh` puts `voice_analyzer` on `$PATH` from anywhere;
   `./uninstall.sh` cleanly removes it (data preserved unless `--purge`).

## 2. Non-goals (v1)

- Not a plagiarism detector (though it *penalizes* verbatim copying — see §10.3).
- Not an AI-text detector. It answers "does this match author X," not "was this written by a machine."
- No cloud service, no telemetry, no account. Everything runs on the local machine.
- Not a forensic/legal attribution tool. Scores are calibrated estimates, and the tool
  says so in its own output.

---

## 3. CLI surface

```
voice_analyzer [GLOBAL] <action> [ARGS]

ACTIONS
  -i, --ingest PATH...       Ingest one or more files/globs/dirs into a profile
  -a, --analyze PATH         Score a file (or `-` for stdin) against a profile
  -p, --profile NAME         Profile to use (default: $VOICE_PROFILE or "default")

PROFILE MANAGEMENT
      --list                 List profiles: name, docs, words, last built
      --stats                Detailed profile stats + feature summary + calibration quality
      --create NAME          Create an empty profile
      --delete NAME          Delete a profile (requires --yes)
      --forget PATH|SHA      Remove a single document from the corpus and rebuild
      --rebuild              Recompute all features + calibration from archived corpus
      --since YYYY-MM-DD     Build the profile from documents authored on/after this date
                             (drift mitigation, D13) — persisted in profile.json
      --until YYYY-MM-DD     Upper bound, for comparing past and present voice
      --export FILE.vaprof   Export profile (corpus optional: --with-corpus)
      --import FILE.vaprof   Import a profile (--yes to overwrite an existing one)
      --ls-corpus            List archived documents in a profile

BACKGROUND CORPUS
      --build-background DIR Build the reference corpus from a directory of prose (§7.4)
      --add-background DIR   Add more documents to the existing reference corpus
      --background-stats     Author count, word count, genre spread, adequacy verdict

INGEST OPTIONS
      --tag TAG[,TAG]        Register tags: email, blog, essay, slack, technical, formal...
      --title TEXT           Human label for the archived doc
      --date YYYY-MM-DD      Authored date (default: file mtime) — enables drift analysis
      --recursive            Walk directories
      --exclude GLOB         Skip paths
      --strip-quotes         Drop block quotes / quoted replies (default: on)
      --keep-code            Keep fenced code blocks in the analyzed text (default: off)
      --dry-run              Show what would be ingested + per-doc features, write nothing

ANALYZE OPTIONS
      --report               Full human-readable diagnostic (default when TTY)
      --json                 Machine-readable result to stdout (default when piped)
      --chunk N              Window size in words for per-passage scoring (default 400)
      --tag TAG              Score against a register-conditioned sub-profile
      --threshold N          Exit 0 if score >= N, else exit 2 (for agent loops).
                             Default: the profile's own recommended_threshold (D10)
      --top N                Number of ranked deviations to report (default 12)
      --explain FEATURE      Deep dive on one feature family
      --exemplars PATH       BM25-retrieve the author's most topically similar passages,
                             for priming a draft (§6.9); --n N to set count
      --compare A B          Score two candidates head-to-head against the profile
      --against NAME[,NAME]  Also score against other profiles (discrimination check)
      --verify               Rescore with a fresh seed + different impostor draw and report
                             the gap — the overfitting check; run before trusting any draft
      --full                 Emit every per-feature delta, not just the top N (default in
                             --json; the agent loop gets full disclosure — see D9)

GLOBAL
      --data-dir DIR         Override storage root
      --seed N               RNG seed for reproducible impostor sampling (default 20260827)
      --threads N            Worker threads (default: physical cores; 1 = deterministic order)
      --quiet / --verbose
      --version / --help

EXIT CODES
  0 success (and, with --threshold, score met)
  1 usage / IO error
  2 threshold not met
  3 profile below the scoring floor — diagnostic report emitted, no score (§7.7)
  4 corrupt or schema-incompatible profile (suggests --rebuild)
```

**Examples**

```bash
voice_analyzer --create aaron
voice_analyzer -p aaron -i ~/writing/**/*.md --tag essay --recursive
voice_analyzer -p aaron -a draft.md --report
cat draft.md | voice_analyzer -p aaron -a - --json --threshold 85
voice_analyzer -p aaron --stats
voice_analyzer -p aaron -a draft.md --against ben,marketing-team
```

---

## 4. Storage layout

Local-first, human-inspectable, XDG-aware. Default root `~/.voice_analyzer/`
(override: `--data-dir` or `$VOICE_ANALYZER_HOME`).

```
~/.voice_analyzer/
├── config.toml                  # defaults: profile, chunk size, LLM pass on/off
├── background/                  # shipped reference corpus (see §7.4)
│   ├── background.json          # per-feature mean/sd across many authors  → z-scoring
│   └── impostors/               # impostor document vectors for §8.3
└── profiles/
    └── aaron/
        ├── profile.json         # aggregated voice profile (the "tone profile")
        ├── calibration.json     # score-mapping curves + quality metrics
        ├── manifest.sqlite      # doc index: sha, path, title, tags, date, words, added_at
        ├── corpus/
        │   ├── raw/<sha256>.<ext>      # byte-exact original (the archive)
        │   └── norm/<sha256>.txt       # normalized text actually analyzed
        ├── vectors.bin                 # packed f32 matrix, one row per doc
        └── versions/                   # snapshots of profile.json per rebuild
```

Design rules:

- **Content-addressed.** `sha256` of raw bytes is the document ID → re-ingesting the same
  file is idempotent; editing a file creates a new doc and the old one is kept.
- **The archive is the source of truth.** `profile.json` is always reproducible from
  `corpus/` via `--rebuild`, so the feature algorithm can evolve without data loss.
- **Schema-versioned.** `profile.json.schema_version`; a mismatch triggers exit code 4 with
  a `--rebuild` hint rather than silently comparing incomparable numbers.
- **Plain JSON where humans look, packed binary where the CPU looks.** `profile.json`,
  `calibration.json`, and analysis output stay readable JSON. Per-document feature vectors live
  in a single contiguous `f32` matrix (`vectors.bin`) — leave-one-out calibration touches every
  vector N times, and a flat matrix makes that a cache-friendly scan instead of N² JSON parses.
  **M1 revision**: the matrix is read once into memory rather than memory-mapped. A thousand
  documents at 47 features is 188 KB, which lives in cache after one read; mmap would buy
  nothing here while costing the crate its `forbid(unsafe_code)` guarantee, since `memmap2`'s
  map is unsafe (the file can be mutated under a live mapping). The format is unchanged, so
  swapping a mapping in later is a local edit.
- **The manifest owns the sha → row mapping**, so there is no separate index file to fall out
  of step with the matrix. It also stores each document's file extension and the normalization
  options it was ingested under — both needed to rebuild it faithfully, and neither reliably
  derivable after the fact.

---

## 5. Ingestion pipeline

`-i` runs this per file:

1. **Resolve & filter** — expand globs/dirs, apply `--exclude`, skip binaries and files
   under a floor (default 150 words; still archived, flagged `too_short`, excluded from
   the profile mean but usable for variance estimation).
2. **Extract text** — `.txt/.md/.rst/.org` native; `.html` via a small purpose-built pass
   (script and style bodies dropped, block elements to breaks, entities decoded — not a full
   parser, because the output goes through normalization next anyway); `.docx` by unzipping
   `word/document.xml` and reading the `w:t` runs; `.pdf` via `pdf-extract`. All built in by
   default (D13): a corpus that needs hand-converting is a corpus that never gets built.

   Unsupported types fail **by name, with the fix**: `.rtf` says to run `textutil`, legacy
   `.doc` says to re-save as `.docx`. A generic "unsupported file" tells the user nothing they
   can act on.

   **PDF paragraph structure is approximate.** A PDF carries positioned lines, not paragraphs,
   so breaks are inferred from where sentences end. Verified across the three containers:
   word counts agree within 8% and sentence segmentation is sound in all of them, but
   paragraph-level features (§6.5) are less reliable from PDF than from `.docx` or `.html`.
   Recorded as a characterization test rather than hidden.
3. **Archive raw** — copy bytes to `corpus/raw/<sha>.<ext>` before any transformation.
4. **Normalize** — this is where voice is protected from noise:
   - Strip YAML/TOML front matter, HTML comments, reference-link definitions.
   - Remove fenced/indented code blocks and inline code (unless `--keep-code`); replace
     with a `⟦CODE⟧` sentinel so *code density* is retained as a feature while the code's
     tokens don't pollute lexical stats.
   - Remove block quotes and email reply chains (`> `, `On ... wrote:`) unless `--no-strip-quotes`
     — **quoted text is someone else's voice and is the single biggest contaminant.**
   - Replace URLs, emails, and long numbers with sentinels (rates kept as features).
   - Preserve markdown structure signals (heading levels, list markers, emphasis counts) as
     structural features, then flatten to prose.
   - Unicode NFC; normalize smart quotes/dashes to canonical forms **but record the original
     glyph usage** — curly-vs-straight quotes and `—` vs `--` are strong idiolect tells.
5. **Segment** — paragraphs → sentences → tokens, then POS-tag with the embedded
   averaged-perceptron tagger (§13.2). Sentence splitting is abbreviation-aware: regex +
   abbreviation list + a tagger-informed check on the token following each period.
6. **Extract features** (§6) → a new row in `vectors.bin`.
7. **Record** in `manifest.sqlite` with tags, date, title, word count, source path.
8. **Rebuild profile** (§7) — incremental by default, full recompute on `--rebuild`.
9. **Report** — words added, corpus totals, and a *coverage verdict*: how close the profile
   is to being statistically usable, and what's missing (e.g. "only 1 register tagged;
   add email or slack samples for register-aware scoring").

---

## 6. Feature extraction — what "tone of voice" actually is

The profile is a vector of ~500–900 numeric features across nine families, plus a
qualitative "voice card." Every feature is a **rate** (per 1,000 words, per sentence, or a
proportion) so documents of different lengths are comparable. Each family is scored
separately at analysis time so the report can say *which dimension* is off.

### 6.1 Lexical richness & word choice
- Mean/median word length; syllables per word (heuristic counter); % words ≥3 syllables.
- **MTLD** and **moving-average TTR** (window 100) for vocabulary diversity — *not* raw
  type-token ratio, which is length-dependent and would make every long doc look different.
- Hapax legomena rate; Yule's K.
- Latinate vs. Germanic register proxy (suffix inventory: `-tion, -ment, -ity, -ize`).
- Contraction rate (`don't` vs `do not`); abbreviation rate.
- Profanity / intensifier / hedge / booster lexicon rates from bundled word lists.

### 6.2 Function-word signature (the backbone of authorship attribution)
Relative frequencies of a fixed list of **247 function words** (articles, prepositions,
conjunctions, pronouns, auxiliaries, determiners, particles), one column each. These are
topic-independent and largely unconscious — the reason Burrows's Delta works. Stored as raw
rates per 1,000 words; z-scored against `background.json` at comparison time.

The list is *fixed and part of the schema* rather than derived per corpus. A corpus-derived
vocabulary would make two profiles incomparable and would shift as a corpus grew, which is
precisely what a stylometric baseline must not do.

### 6.3 Character n-grams
Character 3-, 4-, and 5-grams with whitespace preserved — robust across topics and genres,
capturing morphology, punctuation habits, and spelling conventions (`-ise/-ize`,
`toward/towards`) without needing a tagger.

**M2 revision (D16)**: hashed into **768 fixed buckets** rather than kept as a top-k list.
Top-k has the same defect as a corpus-derived function-word list — the columns would mean
different things in different profiles and would drift as a corpus grew. Hashing makes a
column's meaning depend only on the schema. Collisions blur which n-gram a bucket represents,
which costs nothing here: this family feeds Delta and the impostor scorer (§8.1, §8.3), where
whole vectors are compared, and never the deviation table, where a human needs to read the
name.

### 6.4 Syntax & POS
Tagged by a built-in **averaged-perceptron POS tagger** (Honnibal-style), trained offline on
UD English EWT + GUM and embedded in the binary. **Built and measured in M0**: 94.96% token
accuracy on the held-out test split, 82.4% on words unseen in training (§13.2 has the full
numbers and the known weaknesses). The tagger version is stamped into every feature vector so
profiles built with different tagger versions are never silently mixed.

Tagger error matters less here than the raw accuracy suggests, because the same tagger runs
over both the corpus and the candidate: a systematic bias shifts both sides of the comparison
and largely cancels. What would hurt is *variance*, and aggregate rates over a document of any
length average most of it away.
- POS unigram rates for all 49 tags (named columns), plus **256 hashed POS-bigram buckets**
  — 49 tags give 2,401 possible bigrams, most of which never occur.
- Adjective, adverb (`-ly` rate), nominalization, and modal-verb density.
- Passive-voice rate; expletive constructions ("there is/are", "it is ... that").
- Mean parse depth / clauses per sentence (approximated by conjunction + comma counts in fallback mode).
- Sentence-opener distribution: % sentences starting with a subject, conjunction ("But", "And",
  "So"), subordinator, adverbial, participle, or question word.

### 6.5 Rhythm & burstiness — the most perceptible dimension
- Sentence length: mean, SD, median, IQR, and a normalized 8-bin histogram.
- **Burstiness** = SD/mean of sentence length. Humans vary hard; uncalibrated LLM prose
  clusters near the mean. This is usually the single most diagnostic feature in the
  adversarial loop.
- Run-length statistics: how often a very short sentence (<6 words) follows a long one (>25).
- Paragraph length distribution; sentences per paragraph; one-sentence-paragraph rate.
- Fragment rate (verbless sentences) — deliberate fragments are a strong stylistic fingerprint.

### 6.6 Punctuation & typography
Per-1,000-word rates for: comma, semicolon, colon, em dash, en dash, double hyphen,
parentheses, ellipsis, exclamation, question mark, quotation marks, apostrophes.
Plus: Oxford-comma rate, comma-per-sentence, semicolon-vs-em-dash preference ratio,
capitalized-word rate, ALL-CAPS emphasis, italic/bold markup rate, emoji rate,
sentence-terminal spacing, list-item rate, heading rate, and numeral-vs-word-for-numbers.

### 6.7 Discourse, stance & person
- Pronoun distribution: 1sg / 1pl / 2 / 3 — the fastest read on whether someone writes
  "I think" vs "we believe" vs impersonal.
- Hedging ("might, perhaps, arguably") vs. assertion ("clearly, must, always") ratio.
- Question rate, imperative rate, direct-address rate.
- Transition/connective inventory ("however, that said, but, and yet, look,") with rates —
  people have a small, repeated, highly personal set of these.
- Discourse-marker openers ("Look,", "Honestly,", "The thing is,").
- Concrete-vs-abstract proxy; example-introduction rate ("for example", "like when").
- Sentiment/valence arc across the doc (bundled lexicon; coarse but useful for tone).

### 6.8 Idiolect: signature phrases and anti-phrases
Word n-grams (n = 2..5) scored for **keyness** against the background corpus with a
log-likelihood ratio:

```
G² = 2 * ( a*ln(a/E1) + b*ln(b/E2) )
```

where `a` = count in profile, `b` = count in background, `E1/E2` = expected counts.

Two lists are stored:
- **Signature phrases** — high positive keyness (what the author says constantly).
- **Anti-phrases** — words/phrases common in the background but *never* used by the author.
  This is the "you used 'delve' and they have never once used 'delve' in 240k words" check,
  and it is disproportionately useful for catching LLM-flavored prose.

### 6.9 Exemplar retrieval — not a scoring family (D12)
There is no semantic/embedding family. It was specified at weight 0, would have pulled in
ONNX Runtime plus downloaded model weights (contradicting §15's zero-network posture), and —
the real objection — it measures the wrong thing. Every other family is deliberately
topic-independent: function words, character n-grams, and rhythm survive a change of subject.
Embeddings encode *what* you write about far more than *how*, so including them would reward
a draft for being on-topic and make the tool worse in a way that looks like improvement,
since same-topic test cases would appear to validate it.

What survives is the genuinely useful part, moved out of scoring entirely. §10.1 step 1
depends on priming the agent with relevant prior work, which is a **retrieval** problem:

```
voice_analyzer -p aaron --exemplars draft.md --n 3
```

A **BM25 index over the archived corpus** returns the author's passages closest in subject to
what's being drafted. No model, no download, no new dependency — it runs over data `store.rs`
already indexes, and picking three relevant passages out of a few hundred documents does not
require a neural model.

The optional tier that remains is the **LLM voice card** (opt-in, `config.toml:
llm.enabled = true`, Claude API): a prose description of the voice — 10–20 bullet rules, a
"sounds like / never sounds like" pair, and 5 exemplar sentences pulled verbatim from the
corpus. Stored in `profile.json` under `voice_card`. **Never** part of the numeric score; it
exists so an agent has human-readable guidance and so `--report` can speak in English. The
tool is fully functional with it disabled and offline.

## 7. Building the profile

### 7.1 Aggregation
For each numeric feature *f*, over documents *d* with word counts *w_d*:

- `mean_f` = word-count-weighted mean of per-doc values (long docs carry more evidence)
- `sd_f`   = weighted SD → **the author's own tolerance band on that feature**
- `p10/p50/p90_f` → robust range used in reports ("your range is 11–24 words/sentence")

Frequency vectors (function words, char n-grams, POS n-grams) are aggregated by pooling
raw counts across the corpus, then normalized — not by averaging per-doc rates, which
over-weights short documents.

### 7.2 Why per-document vectors are kept
`vectors/` is the whole basis of calibration. The question is never "how far is this doc
from the centroid" in the abstract — it's **"is it farther than the author's own documents
typically are from the centroid?"** An author with wildly varied writing needs a looser
threshold than a metronomic one. Without per-doc vectors there is no honest 0–100.

### 7.3 Registers / sub-profiles
Tags create conditioned sub-profiles whenever a tag has ≥5 documents and ≥5,000 words.
`-a --tag email` scores against that sub-profile; without a tag the analyzer picks the
nearest register by centroid and says which one it used. This prevents the classic false
negative where a Slack message is judged against essays.

**M7 gave this a measured motivation rather than an assumed one.** In validation, Wilde
trained on *De Profundis* — a confessional prison letter — scored *The Picture of Dorian Gray*
at **AUC 0.601**, barely above chance, on the same author. Every other author scored 0.85 to
1.00. A single-register profile does not recognise its own author in another register.

Reproduced directly: an informal note scored **67 against its own register and 0 against the
essay register** of the same profile. Same text, same author, 67 points apart.

Selection compares only the interpretable scalar block, each feature normalized by the
register's own spread — the wide function-word and character-gram blocks are dominated by
shared vocabulary and would make every register of one author look alike.

A register gets **its own calibration** once it has 8+ documents of its own. Below that it
borrows the profile's mapping applied to register-conditioned distances, which is approximate
and is reported as such (`register_calibrated: false`) rather than passed off as its own.

### 7.4 The background corpus
Three parts of the scorer depend on a reference sample of "how people write in general":
per-feature `mean`/`sd` for z-scoring (Delta requires it), keyness expectations for §6.8,
and the impostor pool for §8.3.

Because nothing here is distributed, this corpus is **built locally from real modern prose**
rather than constrained to what's redistributable:

```
voice_analyzer --build-background ~/reading/
```

Point it at saved articles, newsletters, exported blogs, ebooks, downloaded long-form —
whatever you actually have. This is the highest-leverage input in the whole tool. A
redistributable corpus would have meant public-domain pre-1929 prose, against which every
contemporary document looks stylistically strange, systematically inflating deviation scores
and corrupting the impostor comparison. Modern text removes that distortion entirely.

**Adequacy targets**: 200+ documents, 2M+ words, and — most importantly — **20+ distinct
authors**. Author count matters more than word count: per-feature `sd` needs cross-author
spread to be meaningful, and the impostor pool needs genuine variety or §8.3 degenerates
into "is this more like Aaron than like the same three writers." `--background-stats` reports
against these targets.

A bootstrap corpus ships in `assets/` so the tool works on day one, derived by
`tools/build-background` from the UD treebanks already present for M0: **580 documents,
389,000 words** across web text, forum posts, academic prose, fiction and how-to. That is a
genuinely multi-author, multi-genre sample and far better than public-domain pre-1929 prose —
but it is well under the word target, and reports built on it carry `background: bootstrap`
plus the specific shortfall.

What ships is the *derived* artifact — per-feature mean and sd, plus the impostor matrix —
not the source text: 3.1 MB rather than the raw corpus.

Other local profiles are automatically eligible as impostors, which sharpens discrimination
between people who write in the same context — a team, a family, coworkers.

The background corpus never leaves the machine and is never included in `--export`.

### 7.5 Calibration (built on ingest, refreshed on `--rebuild`)
*Now done once per draft length, on passages rather than whole documents (D20, D21).*

1. **Genuine distribution**: leave-one-out. For each doc *d*, rebuild the profile without
   *d*, score *d* against it → set `S_in`. (Chunk-level LOO too, so short-input scoring is
   calibrated separately from full-document scoring.)
2. **Impostor distribution**: score N background/other-profile docs against the full
   profile → set `S_out`.
3. **Fit a mapping** from raw distance to posterior probability with logistic regression
   (Platt scaling) over `S_in` vs `S_out`. Store coefficients in `calibration.json`.

   **M4 found this needs Platt's target correction, not just a ridge (D18).** A distinctive
   author separates *perfectly* from a random background writer, and that is the common case
   rather than the edge case. Under perfect separation the unpenalized likelihood drives the
   weights to infinity and every posterior collapses to exactly 0 or 1. The damage is not
   cosmetic: D10's pass mark is the 25th percentile of genuine scores, so it saturates at 100
   and **every** real draft is rejected, while the score stops carrying information about
   degree of match. Regressing toward `(N+ + 1)/(N+ + 2)` and `1/(N- + 2)` instead of hard 1
   and 0 keeps the fit finite. Measured effect on the test profile: an unusable pass mark of
   100 became 96.
4. **Derive `recommended_threshold`** (D10) — the 25th percentile of the LOO genuine
   distribution, i.e. the score reached by the author's own weaker documents. This is the
   default pass bar, stored in `calibration.json` and reported by `--stats`.
5. **Store quality metrics**: ROC-AUC, equal-error rate, and the score at 5%/1% false-accept.
   `--stats` surfaces these, so the user knows how much to trust the number. If AUC < 0.8
   the tool says so plainly instead of pretending 0–100 means something.

### 7.6 Holdout policy (D8)
Leave-one-out (§7.5) is not a fallback for corpora too small to split — it is the correct
technique when data is scarce, since every document serves as both training and test exactly
once. It is therefore the only mechanism used to *fit* the calibration curve, at every corpus
size.

A separate held-out slice does one narrower job: giving an **unbiased test of whether the
fitted curve is honest** — whether texts scoring 80 really are genuine ~80% of the time. LOO
supplies the data the curve was fit on and so cannot answer that.

Because a holdout is only interpretable once it contains enough documents to measure
anything, it is **disabled below 100 documents** — which is most real profiles. At ≥100 docs,
a fixed 15% slice (selected by a hash of the document sha, so it's stable across rebuilds) is
withheld from calibration fitting only, never from the profile centroid, and used solely to
report calibration honesty in `--stats`. Reports carry `holdout: disabled` or
`holdout: 15% (n=…)` so the provenance of the quality metrics is never ambiguous.

### 7.6b Rebuilding from the archive
`--rebuild` re-derives every vector from `corpus/raw/` — the original bytes — and re-runs
normalization under the options each document was ingested with. It deliberately does **not**
read the cleaned copy in `corpus/norm/`.

That distinction is not academic. The structure signals in §6.6 (headings, lists, code
density, link rate, and the dash and quote glyph habits) are observed *while* cleaning the
original and are not recoverable from the cleaned text. An M1 implementation that rebuilt from
`corpus/norm/` reset every Structure feature to zero — with no error and no warning, just a
profile that quietly stopped describing part of the author's voice. The integration suite now
asserts that a rebuild reproduces every feature to within 1e-6, which is the only way this
class of bug announces itself.

`corpus/norm/` is a debugging convenience and a cache. `corpus/raw/` is the source of truth.

### 7.7 Voice drift over time (D13)
A profile built from fifteen years of writing blends who someone was with who they are, and
then penalizes current-voice drafts for not sounding like 2015. The full fix — recency-weighted
aggregation — is deferred (§16), but the 90% fix is a filter, not a model:

```
voice_analyzer -p aaron --rebuild --since 2022-01-01
```

`--since`/`--until` restrict profile-building to a date window, using the `--date` metadata
captured at ingest (§5, step 7). Nothing is deleted and nothing is re-ingested — the archive is
untouched and the window is recorded in `profile.json`, so every report states which slice of
the corpus it was judged against. `--until` also makes "how has my voice changed" answerable
by building two profiles over different windows and scoring each against the other.

### 7.8 Corpus adequacy and the scoring floor (D11)
The 0–100 is a calibrated posterior, so it exists only where §7.5's Platt fit has enough
input. Impostor points are plentiful (the background corpus supplies them); **genuine points
are the binding constraint** — with 3 documents you get 3 LOO points against 4 fitted
parameters, which is not an imprecise score but an undefined one. Emitting a number there
would mean silently substituting an uncalibrated raw distance on the same 0–100 scale, which
is precisely what calibration exists to prevent.

| Corpus | Behavior |
|---|---|
| `< 10 docs` or `< 15,000 words` | **Diagnostic mode.** No score. Emits the uncalibrated deviation report (§8.2 needs only per-feature mean/sd, which a handful of documents can supply), plus what the profile still needs. **Exit 3** — never 0 — so an agent loop can't mistake it for a pass. |
| `10–20 docs` / `15–50k words` | Scored, flagged `confidence: low`. |
| **20+ docs, 50,000+ words, 2+ registers** | Target for a profile worth trusting. |

The 10-document floor is **provisional**: M4 measures where the Platt fit actually stabilizes
across the validation authors and replaces it with the observed value. It is a placeholder
chosen by reasoning, not by data, and is flagged as such so it doesn't calcify.

Diagnostic mode is also the first-run experience — ingest three documents, run `-a`, and get
"no score is possible yet, here's what's missing, and here's how this draft differs from the
three documents I have" rather than a bare error.

---

## 8. Analysis — producing the 0–100 score

Three independent scorers run, then get fused and calibrated. Using three matters: any one
of them is individually gameable, and the disagreement between them is itself a signal.

### 8.1 Scorer A — Burrows's Delta (function words + char n-grams)
For each feature *f* in the function-word and char-n-gram sets:

```
z_f(x)   = (freq_f(x)   - bg_mean_f) / bg_sd_f
z_f(A)   = (freq_f(A)   - bg_mean_f) / bg_sd_f
Delta    = (1/|F|) * Σ_f | z_f(x) - z_f(A) |
```

Also compute **cosine Delta** (cosine distance on the z-vectors), which is more stable for
short texts. Lower is more similar. Classic, well-validated, topic-robust.

### 8.2 Scorer B — Profile-normalized deviation (the interpretable one)
For every numeric feature in families 6.1–6.7, compute the author-relative z-score:

```
t_f = ( value_f(x) - mean_f(A) ) / max(sd_f(A), floor_f)
```

`sd_f(A)` is the **author's own** variability. `floor_f` is the load-bearing part, and M3 had
to fix what it floors against.

Flooring on the author's own scale alone is not enough. An author who has *never* used the
passive voice has both mean and sd of zero on that feature; dividing by their own spread
divides by epsilon, and a perfectly ordinary passive rate reported as **43 million sigmas** —
a number nobody can act on, which also crowds every genuine finding out of the deviation
table. The denominator is therefore `hypot(author_sd, 0.25 x background_sd)` (D22): when the
author's own evidence is a flat zero, the right question is how surprising the rate is *for
anyone*, and the background sd answers exactly that. Aggregate per family (robust mean of |t_f|),
then across families with configurable weights:

| Family | Weight | Columns |
|---|---|---|
| Rhythm & burstiness (6.5) | 0.18 | 12 |
| Function words (6.2) | 0.16 | 247 |
| Punctuation & typography (6.6) | 0.13 | 14 |
| Character n-grams (6.3) | 0.12 | 768 |
| Syntax, scalar (6.4) | 0.12 | 18 |
| Discourse & stance (6.7) | 0.11 | 8 |
| POS grams (6.4) | 0.08 | 305 |
| Lexical richness (6.1) | 0.08 | 10 |
| Structure (6.6) | 0.02 | 7 |

**Weights are fixed for all profiles** (D20; fitting them, D19, was tried and retired). The table above is the
M3 set, revised from the plan's original: it had to cover the families that actually exist
(structure, char-grams and POS-grams were absent from the first draft) and to drop idiolect,
which lands in M7.

This scorer produces the **per-feature deviation table** that drives the whole adversarial loop.

### 8.3 Scorer C — Impostor / rank-based verification
The most robust of the three, and inherently resistant to metric-gaming (Koppel-style):

```
wins = 0
for k in 1..K (default 250, seeded):
    F' = random 40% subset of all features
    sample 25 impostor docs from the pool
    if sim(x, A | F') > max( sim(x, I | F') for I in impostors ):
        wins += 1
score_C = wins / K            # already a natural 0..1
```

Because the feature subset is resampled every iteration, overfitting to any single metric
doesn't reliably win. It also directly answers the useful question — *"is this more like
Aaron than like 25 random other writers?"* — rather than an abstract distance.

### 8.4 Fusion and the final number
```
raw = [ delta_cos, deviation_score, score_C ]
p   = sigmoid( a * mean(scaled raw) + b )   # equal weights, one fit per length (D20, D21)
score = round(100 * p)
```

`score` is a **calibrated posterior**: "given this profile's own internal variation and a
pool of other writers, there is an ~N% probability this text came from this voice." Not a
similarity percentage — the distinction is stated in the output.

### 8.5 Chunking, length, and confidence
- The candidate is windowed into `--chunk` word windows (default 400, 50% overlap).
- Each window is scored → **per-passage heat map**. The document score is a length-weighted
  mean; the report also gives min/worst passage, because one badly off-voice paragraph is
  exactly what an agent needs to find.
- A bootstrap over windows yields a **95% confidence interval**; short inputs get wide
  intervals rather than a falsely precise number. **The window shrinks on short documents**:
  at a fixed 400 words a 500-word draft yields two passages, one short of what the bootstrap
  needs, so the interval went missing exactly where uncertainty is highest.
- `confidence: high | medium | low` derives from input length, corpus adequacy, and
  calibration AUC. Under 150 words, the tool reports a score band and says it's indicative only.

### 8.6 What counts as passing (D10)
A fixed pass mark can't work across profiles. The score is a calibrated posterior, but
calibration *quality* varies: on a profile with AUC 0.82 the scores compress toward the
middle and 85 may be unreachable by documents the author genuinely wrote, while on an AUC
0.99 profile the author's real work sits at 95+ and 85 is cleared by accident. The same
constant is punishing in one profile and meaningless in another.

So the default threshold is derived per profile: **the 25th percentile of the LOO genuine
distribution** — the score reached by the author's own weaker documents. Passing it means
"within the range of things this person actually wrote," which is both defensible and
self-calibrating. `--stats` reports it, `--threshold` overrides it, and every result carries
the value used so a score is never separable from the bar it was judged against.

Passing that bar answers *in-distribution for this author*. It does not answer *distinctive*:
generic prose can score well because it's unremarkable rather than because it's them, landing
inside the author's range and inside everyone else's simultaneously. Results therefore also
carry the impostor pool's 5% false-accept score, and a `generic_prose` flag when a passing
text also scores above it against impostors. That's surfaced as information the agent must
handle (§11), not as a second gate — the exit-code contract stays one number and one
comparison, which is what makes the loop scriptable.

### 8.7 Discrimination check
`--against ben,carol` scores the same text against other profiles and reports the margin
against the strongest rival: `clear` at 25+ points, `moderate` at 10–24, `weak` below 10.

A candidate that scores 88 for Aaron and 86 for Ben isn't a match — it's prose unremarkable
enough to fit several people at once, and reporting only the first number would present that
as a strong result. Measured on a real pair of profiles: the author's own held-out writing
gave a margin of **59 (clear)**, while flat committee prose gave **−1 (weak)** and said so.

The output states the caveat rather than hiding it: each score is calibrated against its own
profile's populations, so the comparison is meaningful but not exact.

### 8.8 Comparing drafts and inspecting a feature
`--compare A B` scores two candidates against one profile and prints the per-family
difference sorted by magnitude — more useful than which one wins, because it says what to
carry across from the better draft. `--explain rhythm` (a family) or `--explain burstiness`
(one feature) shows the author's distribution, and with `-a` adds the candidate's value and
whether it falls inside the author's 10th–90th range.

---

## 9. Output: the voice report

**JSON** (`--json`) is the contract agents build against. Stable, versioned:

```json
{
  "schema": "voice_analyzer.analysis/1",
  "profile": "aaron",
  "register_used": "essay",
  "score": 73,
  "threshold": { "value": 79, "source": "recommended", "passed": false },
  "far5_score": 62,
  "confidence": "high",
  "ci95": [68, 78],
  "verdict": "probable_match",
  "components": { "delta": 0.71, "deviation": 1.42, "impostor": 0.68 },
  "family_scores": {
    "rhythm": 41, "function_words": 88, "punctuation": 62,
    "syntax": 79, "discourse": 70, "lexical": 81, "idiolect": 55
  },
  "top_deviations": [
    { "feature": "sentence_length_sd", "yours": 4.9, "author_mean": 11.8,
      "author_range": [8.4, 15.1], "z": -3.1, "family": "rhythm",
      "direction": "too_uniform",
      "fix": "Break up the 20-28 word sentences. The author lands a 3-6 word sentence roughly every 5th sentence; you never do." },
    { "feature": "em_dash_per_1k", "yours": 14.2, "author_mean": 3.1,
      "author_range": [1.2, 5.0], "z": 5.8, "family": "punctuation",
      "direction": "overused",
      "fix": "Cut ~10 em dashes per 1000 words. The author reaches for a period or a semicolon here." },
    { "feature": "anti_phrase", "term": "delve into", "yours": 3, "author_total": 0,
      "family": "idiolect", "direction": "never_used",
      "fix": "The author has never used 'delve' in 243k words. Remove it." }
  ],
  "missing_signatures": [
    { "phrase": "the thing is", "author_per_10k": 4.2, "yours": 0 },
    { "phrase": "look,", "author_per_10k": 2.8, "yours": 0 }
  ],
  "passages": [
    { "start_word": 0,   "end_word": 400, "score": 84, "excerpt": "..." },
    { "start_word": 400, "end_word": 800, "score": 41, "excerpt": "...",
      "note": "worst passage: uniform rhythm, heavy nominalization" }
  ],
  "verify": { "ran": true, "seed": 918273, "score": 71, "gap": -21,
              "tolerance": 9, "verdict": "overfit" },
  "flags": ["verbatim_overlap_ok", "length_ok", "generic_prose"],
  "next_actions": [ "…3–5 prioritized, concrete edits…" ]
}
```

**Human report** renders the same data as a terminal view: a score header with a confidence
band, a family bar chart, the ranked deviation table with author ranges, the passage heat map,
and the prioritized fix list.

The design principle: **the score is the least useful part of the output.** The ranked,
directional, author-anchored deviations are what let anyone — human or agent — close the gap.

**M5 built the part that makes this true.** A deviation on its own is a measurement:
"burstiness is 1.9 sigmas low". A fix is an instruction: *"Sentence lengths are too uniform.
This is the single most audible difference in voice: vary hard, and let short sentences land
next to long ones. (0.31 versus the author's 0.78)"* — with the magnitude expressed as a count
for this document where the unit allows it ("70 too many in a document this length"). ~39
features carry hand-written directives; anything else falls back to a generic but still
directional and quantified instruction, so a new feature is never silently un-actionable.

`next_actions` picks **one deviation per family**, ranked by deviation weighted by family
importance. Five instructions about punctuation would crowd out the rhythm problem that
actually makes a draft sound wrong.

---

## 10. The adversarial loop (the actual point of the tool)

### 10.1 The loop
```
1. Agent drafts in the target voice, primed with profile.json.voice_card + signature phrases
2. voice_analyzer -p aaron -a draft.md --json --threshold 85
3. exit 2 → feed deviations + worst passage back to the agent
4. Agent revises ONLY the flagged dimensions
5. Repeat, max ~6 iterations
6. exit 0 → voice_analyzer -p aaron -a draft.md --verify     ← REQUIRED before trusting it
7. verify gap within tolerance → done.  Large gap → the loop overfit; revise, don't ship.
```

Every field the agent needs to act on — direction, magnitude, target range, concrete fix —
is in the deviation list, and under D9 the agent gets **all** of it, not a top-N summary.
`--threshold` plus exit codes make the loop scriptable with no parsing.

**Step 6 is not optional.** A score produced by the same seed the loop optimized against is
the loop grading its own homework; §10.3 explains why that's the failure mode this design
actually has to defend against.

### 10.2 Convergence safeguards
`.voice_analyzer_loop.json` (written next to the draft) tracks score history so the agent
can detect (a) plateau, (b) oscillation between two deviations that trade off, (c)
regression. The report emits `loop_advice` when the remaining gap is inside the author's own
LOO variance — i.e. **"you are now as close as the author's own documents are to each
other; stop editing."** Chasing 100 is the failure mode; the tool actively discourages it.
*Changed since: `loop_advice` says to stop only once the pass mark is met. A draft can be that close and
still score far below it, on function words and phrasing the deviations do not list.*

`--verify` (D9) is the other half, and it is implemented: it rescores with a **fresh RNG seed
and a different impostor draw**, then reports `verify.gap`. A match that survives resampling is real; one
that collapses from 92 to 71 was fitted to one particular sampling of the metric. Tolerance
is derived from the profile's own LOO variance rather than a fixed constant, since noisy
profiles legitimately move more between draws. Verdicts: `holds`, `soft` (gap within 2× LOO
sd — treat as provisional), `overfit`.

*Changed since: that tolerance was so wide it could not fail. `--verify` now redraws five times
and asks whether the draft stays on the same side of the pass mark, give or take 3 points.*

### 10.3 Anti-gaming (Goodhart defenses)
Optimizing against a metric corrupts the metric. Mitigations, all on by default:

1. **Randomized feature subsets** (§8.3) — the impostor scorer resamples 40% of features
   every round, so there is no fixed target to overfit. This is the primary defense; the
   others are supporting.
2. **Verbatim-overlap penalty** — any 8+ word n-gram shared with the corpus is flagged;
   overlap above 2% (more for authors who repeat themselves, never above 20%: D24) caps the score at 60. Reproducing the
   author's sentences is not matching their voice.
3. **Degenerate-text guards** — keyword stuffing of signature phrases, unnatural sentence-length
   sawtoothing, and punctuation spamming are detected as *over*-shoots (`direction: overused`)
   and penalized symmetrically. Being 3σ *above* the author's em-dash rate is as wrong as 3σ below.
4. **Post-hoc overfitting detection** (`--verify`, §10.2) — the defense that replaced
   secrecy. Everything above raises the cost of gaming; this one *detects* it after the fact,
   which is the only thing that helps when the agent is working on your behalf and the real
   risk is self-deception rather than attack.
5. **No topical signal in the score at all** (D12) — there is no embedding family, so
   "write about the same subjects they do" cannot move the number.

**Explicitly not a defense**: withholding the weights or the feature deltas (D9). An agent
holding the binary can probe it — 50 variants at 15 ms each recovers the gradient empirically
— so non-disclosure buys a speed bump at the cost of every honest iteration. The tool
discloses everything and detects overfitting instead.

**Not a defense, despite appearances**: the held-out slice (D8). Withholding documents from
the centroid doesn't create a second hidden target for an agent to fail against — it just
makes the centroid noisier. It was listed here in an earlier draft; it isn't a Goodhart
defense and claiming it as one would be the kind of overstated assurance that leads to
trusting a gamed score. Its actual (narrower) job is calibration honesty — see §7.6.

### 10.4 Honest framing
The report footer states what a score means and what it doesn't: it is a calibrated estimate
of stylistic match, useful for drafting in a voice with consent, not evidence of authorship
and not a tool for passing off writing as someone else's without their knowledge.

---

## 11. The Claude Code skill

Installed to `~/.claude/skills/voice-analyzer/` by `install.sh` (skippable with `--no-skill`).

```
voice-analyzer/
├── SKILL.md            # name, description, and the workflow
├── reference.md        # full CLI + JSON schema reference
└── examples/
    ├── ingest-corpus.md
    └── match-voice-loop.md
```

`SKILL.md` frontmatter description drives auto-invocation — it triggers on "write this
in my voice", "match X's tone", "ingest my writing", "how close is this to my voice".

Its contents:

1. **When to use** — writing/editing something that must sound like a specific person, or
   building/updating a corpus.
2. **Ingest workflow** — locating a body of work, tagging by register, verifying with
   `--stats`, and the adequacy thresholds to warn the user about.
3. **Match workflow** — the loop in §10.1, verbatim, with exact commands.
4. **How to read the JSON** — which fields to act on, in what priority order
   (worst passage first → top deviations by |z| → missing signatures last).
5. **Rules of engagement** —
   - Prime from `voice_card` + `signature_phrases` *before* drafting, don't draft blind and iterate.
   - Fix rhythm before vocabulary; rhythm dominates perceived voice.
   - Stop at threshold or at plateau; do not chase 100 (§10.2).
   - Never hard-code a threshold. Use the profile's `recommended_threshold` unless the user
     specifies otherwise, and report which was used.
   - If `generic_prose` is flagged, a passing score is not a success: the draft is
     unremarkable rather than characteristic. Fix that before shipping it.
   - **Always run `--verify` before reporting a draft as done**, and report the verify
     verdict to the user alongside the score. A threshold pass that doesn't survive
     reseeding is not a pass, and presenting it as one is the failure this tool exists
     to prevent (D9).
   - Never insert signature phrases mechanically — the guard in §10.3 will catch it and
     the writing will read as a pastiche.
   - Confirm the user has the right to write in the target voice before ingesting someone else's work.

---

## 12. Installer / uninstaller

Personal-use scope makes this nearly trivial: no release archives, no checksum manifests, no
cross-compilation matrix, no interpreter to bootstrap. Build from source, symlink, done.

### `install.sh`
```
./install.sh [--prefix DIR] [--no-skill] [--debug]
```
1. Check for a Rust toolchain; if absent, print the one-line `rustup` command and stop
   rather than installing a toolchain behind the user's back.
2. `cargo build --release`.
3. Symlink (not copy) `target/release/voice_analyzer` into `<prefix>/bin/`, default prefix
   `~/.local`. A symlink means `cargo build --release` after a code change takes effect
   immediately with no reinstall — the right ergonomics when you're the only developer.
   `--copy` is available for a frozen install.
4. **PATH**: if `<prefix>/bin` isn't on `$PATH`, print the exact `~/.zshrc` line and ask
   before appending. Never edit a dotfile silently.
5. Create `~/.voice_analyzer/` with a default `config.toml`.
6. Install the Claude Code skill to `~/.claude/skills/voice-analyzer/` (unless `--no-skill`).
7. Run `voice_analyzer --self-test`. It asserts **behaviour**, not merely that things ran,
   because a broken build rarely fails loudly here — it produces plausible numbers that are
   quietly wrong, which is the worst failure this tool has. The 14 checks: the embedded tagger
   loads and still separates VBN from VBD; the background corpus is present; a 14-document
   sample corpus ingests; the profile has the expected column count; calibration is usable and
   its pass mark is reachable (the D18 saturation guard); held-out text in the learned voice
   scores >= 60 while a stranger scores <= 30, separating by >= 40; `--verify` holds;
   deviations carry instructions; two identical runs agree exactly; and the profile deletes
   cleanly. It builds in a temp directory and removes it, so it never touches the archive.
8. Print what was installed and where.

Idempotent. `voice_analyzer --uninstall` is also built into the binary, so the tool can
remove itself without the repo present.

### `uninstall.sh`
```
./uninstall.sh [--purge] [--yes] [--prefix DIR]
```
Removes the symlink and the skill directory — the entire installed footprint outside the
repo. **Leaves `~/.voice_analyzer/` intact by default**: that's the archived writing and the
background corpus, both of which are expensive to rebuild. `--purge` deletes it, but only
after printing the profile list and corpus size and requiring explicit confirmation (or
`--yes`), and after offering to export profiles first. Also removes the PATH line it added,
if present.

**Platform**: macOS (arm64) is the target and the only tested platform. The code has no
platform-specific logic beyond path handling, so Linux should work incidentally; Windows is
explicitly out of scope.

## 13. Tech stack — Rust

### 13.1 Why Rust

Locked in. The workload is exactly what a compiled language is for: streaming megabytes of
text through tokenizers and n-gram counters, then hammering a dense `f32` matrix in tight
loops. Four properties of the design depend on it:

| Requirement | What Rust gives it |
|---|---|
| **Char n-gram counting** dominates ingest cost — tens of millions of n-grams per corpus | Byte-level slicing with no per-token allocation, and `regex`'s linear-time, SIMD-accelerated matching. Target ≥10 MB/s/core (§13.5). |
| **Impostor scorer** (§8.3): 250 rounds × 25 impostors × random feature subsets | Embarrassingly parallel; `rayon` gives near-linear scaling from a one-line change. |
| **LOO calibration** (§7.5): N profile rebuilds per ingest | An mmap'd contiguous `f32` matrix turns each rebuild into a cache-friendly column sum. **This is the decisive one** — see §13.4. |
| **Agent-loop iteration cost** (§10.1): the binary is invoked 6+ times per draft | ~2 ms cold start, so the loop's cost is the model's, not the tool's. |
| **Distribution** (§12) | One self-contained binary; install is a build and a symlink. Weakest of the five arguments under personal-use scope, but it's why §12 fits on one screen. |

Go was the alternative considered: faster compiles, simpler code, GC irrelevant at these
allocation rates — but roughly 60–75% of the throughput on the numeric inner loops, and
weaker control over allocation while streaming large corpora. Rust's margin is what makes
§13.4 possible, and §13.4 is the difference between calibration being a batch chore and
calibration being invisible. Settled; not revisited below.

**Toolchain**: Rust 2021 edition, MSRV pinned in `rust-toolchain.toml` and enforced in CI so
a contributor's newer compiler can't silently raise the floor for everyone else.

### 13.2 NLP without an ecosystem

The usual objection to a compiled implementation is that the mature NLP libraries are
elsewhere. Three capabilities are genuinely needed, and each has a self-contained answer that
ships inside the binary — none requires a downloaded model:

- **POS tagging** — a built-in averaged-perceptron tagger (Honnibal-style) trained offline
  on **UD English EWT + GUM concatenated** (EWT for size, GUM for genre diversity, which
  matters when tagging Slack messages and emails alongside essays), with the weight table
  embedded via `include_bytes!`. No model download, no runtime dependency, and — importantly
  — **no degraded mode**: there is exactly one tagger, so profiles are always mutually
  comparable. Licensing imposes no constraint under D2. Training script in `tools/`, run once.

  **M0 measured results** (405k training tokens, 10 epochs, held-out test split of 53k tokens):

  | Metric | Value |
  |---|---|
  | Token accuracy | **94.96%** |
  | Unknown-word accuracy | 82.39% |
  | Model size | 2.89 MB (uncompressed, used in place) |
  | Throughput | ~460k tokens/sec, single-threaded |
  | Tag inventory | 49 PTB tags |

  Tags §6.4 depends on: MD 99.2%, IN 97.6%, VBG 96.5%, VBD 95.7%, JJS 94.7%, RB 92.8%,
  **VBN 91.3%** (passive voice), JJR 82.1%, RBR 73.9%.

  The ~97% figure quoted before M0 was the WSJ-news number and did not survive contact with
  the data: EWT and GUM are web text, forum posts, and academic prose, which are genuinely
  harder. 95% is the realistic ceiling for this architecture on 405k tokens, and no other
  English treebank can extend it — LinES and ParTUT were tried and rejected because they use
  non-PTB XPOS inventories that would corrupt the tag set.

  Known weakness, recorded as a characterization test: comparatives ending in `-ter`
  ("shorter") are pulled toward NN, because `-ter` is overwhelmingly a noun ending in the
  training data. This is most of the JJR loss.
- **Logistic regression / Platt scaling** (§7.5) — ~80 lines of Newton–Raphson IRLS on a
  three-column design matrix. Not a dependency-worthy problem.
- **Topical retrieval for priming** (§6.9) — BM25 over the archived corpus. A scoring
  function and an inverted index, not a model. No ONNX, no downloads, no new dependency.

Document extraction (`.docx`, `.pdf`) uses `zip` + `quick-xml` and `pdf-extract`, both behind
a `docs` feature flag so the default binary stays lean.

### 13.3 Dependencies

Deliberately small — each is a compile-time cost the user never sees, but also a
supply-chain surface:

```
clap                CLI parsing, help, shell completions
regex               linear-time, SIMD-accelerated matching
serde / serde_json  profile.json, calibration.json, analysis output
rayon               data parallelism (ingest, impostor loop, LOO)
memmap2             mmap the vector matrix
rusqlite            manifest index; "bundled" feature compiles SQLite in, no system dep
unicode-normalization / unicode-segmentation    NFC, grapheme + word boundaries
rand + rand_chacha  seeded, reproducible impostor sampling across platforms
zstd                embedded corpus + tagger weights
ureq (+ rustls)     feature-gated, LLM voice card only
```

No BLAS, no `ndarray`. Vectors are a flat `Vec<f32>` with hand-written loops the compiler
auto-vectorizes; these matrices are small enough that BLAS's setup cost would exceed its
benefit.

### 13.4 The architectural payoff: always-fresh calibration

Leave-one-out calibration over a 200-document corpus is 200 profile rebuilds and 200
rescores. In an interpreted implementation that's minutes of work, which forces calibration
into a rare, explicit batch step — and scores then drift quietly out of date as the corpus
grows, since the profile they're calibrated against no longer exists.

Here, per-doc vectors are cached in a contiguous `f32` matrix, so "rebuild without document
*d*" is a rank-1 update to precomputed column sums — microseconds, and verified against a
full recomputation to 1e-6 in the test suite. Calibration therefore runs automatically on
every ingest: the 0–100 is never stale, and §7.5's quality metrics are always current.

**M4 measurement corrected one assumption.** LOO is indeed nearly free — but it was never the
cost. **Scorer C** is, at roughly `(genuine + impostor points) x 250 rounds x 25 impostors x
555 features`, about 1.1 billion float operations even for a small profile. Parallelizing both
calibration populations with `rayon` (every point is independent and seeded from its index, so
scheduling cannot change the result) brought ingest-plus-recalibrate on an 81-document profile
to **0.66 s**. Under a second in practice, but because of parallelism rather than because the
work was small.

This is why §4 keeps the archive as the source of truth and §7.2 keeps every per-document
vector: those choices are only affordable because recomputation is cheap. Treat the
sub-second calibration budget as a design constraint, not a happy accident — any feature
that makes rebuilds expensive breaks the property the whole scoring story rests on.

### 13.5 Performance targets (enforced by `criterion` benchmarks in CI)

| Operation | Target |
|---|---|
| Ingest + full feature extraction | ~3 MB/s/core — **revised down from 10 MB/s after M0**: POS tagging measured at ~460k tokens/sec is the floor, not char n-grams as assumed. The wall-clock targets below still hold, because ingest parallelizes across documents |
| Ingest 500 docs / 1M words on 8 cores | < 3 s wall, including profile rebuild |
| Analyze a 1,000-word doc (all three scorers, 250 impostor rounds) | < 15 ms |
| Full LOO calibration | **measured 0.66 s** on an 81-doc profile, ingest included; dominated by Scorer C, parallelized across cores |
| Cold start to first output | < 5 ms |
| Peak RSS on a 1M-word corpus | < 250 MB (streaming; never holds the corpus in memory) |
| Stripped binary | ~~< 12 MB~~ — **measured 12.6 MB** with document extraction built in, and the target retired. It was written for a world with downloads in it; under D2 the binary is built once on one machine and never transferred, so 1.2 MB for reading Word and PDF files is a trade with nothing on the other side. `--no-default-features --features embedded-model,embedded-background` still drops it if that ever changes. |

A `--batch FILE_LIST` mode amortizes profile loading when scoring many candidates; at a 5 ms
cold start there's no need for a daemon or server mode.

### 13.6 Workspace layout

Two crates from the start: a `core` library holding everything interesting, and a thin CLI
over it. Splitting later is a refactor; splitting now costs nothing and keeps the scorer
embeddable (§13.7) and unit-testable without shelling out to a binary.

```
voice_analyzer/
├── Cargo.toml                     workspace
├── rust-toolchain.toml            pinned MSRV
├── crates/
│   ├── core/                      lib: all logic, no I/O policy, no printing
│   │   ├── ingest.rs              resolve → archive → normalize → vectorize → index
│   │   ├── normalize.rs           quote/code stripping, sentinels, NFC
│   │   ├── segment.rs             tokens, sentences, paragraphs
│   │   ├── tagger/                averaged-perceptron POS tagger + embedded weights
│   │   ├── features/              lexical, funcwords, chargrams, syntax, rhythm,
│   │   │                          punctuation, discourse, idiolect
│   │   ├── retrieve.rs            BM25 index for exemplar priming (§6.9)
│   │   ├── profile.rs             aggregation, registers, holdout, versioning
│   │   ├── background.rs          embedded reference stats + impostor pool
│   │   ├── calibrate.rs           LOO, IRLS logistic fit, AUC/EER
│   │   ├── score.rs               Delta, deviation, impostor, fusion
│   │   └── store.rs               paths, sqlite manifest, mmap vector matrix
│   └── cli/                       bin: clap surface, exit codes, rendering
│       ├── main.rs
│       └── report.rs              JSON + terminal rendering
├── assets/                        tagger weights, background corpus, word lists (zstd)
├── skill/                         SKILL.md and friends, installed by install.sh
├── tools/                         offline: tagger training, background-corpus builder
├── benches/                       criterion benchmarks for §13.5
└── tests/                         integration + statistical validation (§14)
```

Feature flags live on `core` and are re-exported by `cli`:
`default` (everything in §6.1–6.8 plus BM25 retrieval), `docs` (docx/pdf), `llm` (voice card).
CI builds the full power set of flags to catch combinations that don't compile.

### 13.7 Build and versioning

No release engineering: `cargo build --release` on the one machine that runs it. Debug builds
are unusably slow for corpus work (roughly 10–30× on this kind of numeric code), so
`install.sh` defaults to release and `--debug` is opt-in for development.

`--version` reports the binary version, the **feature-schema version** (§4), and the
**tagger version** — all three determine whether two scores are comparable, and a mismatch
against a stored profile is what triggers exit 4 and a `--rebuild` prompt.

Because `core` is its own crate, a C ABI (`cbindgen`) or Python bindings (`PyO3`) remain
possible later without restructuring. Not built now.

### 13.8 Engineering conventions

Decisions worth settling before the first commit, so they don't get relitigated per module:

- **Errors** — `thiserror` enums in `core` (typed, matchable, no strings-as-errors);
  `anyhow` only at the CLI boundary in `main.rs`, where errors become exit codes (§3) and
  human messages. `core` never prints and never calls `std::process::exit`.
- **No panics on user input** — the normalizer and tokenizer eat arbitrary files, so
  `unwrap`/`expect`/indexing panics are forbidden there and enforced by clippy lints
  (`indexing_slicing`, `unwrap_used`) plus the fuzz target in §14. A malformed `.docx`
  produces exit 1 and a clear message, never a backtrace.
- **`#![forbid(unsafe_code)]`** everywhere except `store.rs`, which needs it for the mmap.
  That module is small, isolated, documented with its safety invariants, and is the only
  place a reviewer has to think about aliasing.
- **Floats** — `f32` for stored vectors (half the memory, half the cache pressure, and
  feature rates don't need more); `f64` for accumulators and all statistics. Summation over
  many documents uses pairwise/Kahan accumulation so the determinism requirement in §14
  holds regardless of chunking.
- **Concurrency** — `rayon` only, no async runtime anywhere. Nothing here is I/O-bound
  enough to justify `tokio`, and adding it would double the dependency tree for no gain.
  The one network call (`llm` feature) uses blocking `ureq`.
- **I/O ownership** — all path resolution and all writes go through `store.rs`. No other
  module touches the filesystem, which keeps `--data-dir` honest and makes tests hermetic
  by pointing the store at a temp dir.
- **Serialization** — `serde` derives with `#[serde(deny_unknown_fields)]` on profile
  structs, so a profile written by a newer version fails loudly with exit 4 instead of
  being silently misread.

## 14. Testing & validation

- **Unit** (in `core`, no binary invocation): normalization (quote/code stripping is where
  bugs hide), tokenizer edge cases,
  every feature extractor against hand-computed fixtures, sqlite/idempotency.
- **Golden files**: fixed sample docs → frozen feature vectors, so refactors can't silently
  change scores. Bump `schema_version` deliberately when they must change.
- **Statistical validation** — the real test. Build profiles from public-domain authors
  (Gutenberg: distinct, well-known voices) plus a modern blog set, then measure:
  - ROC-AUC and EER for same-author vs different-author (target: **AUC ≥ 0.95** for
    50k-word profiles and 1,000-word candidates).
  - Score stability across topics by the same author (topic-leak check).
  - Score by candidate length: 100 / 250 / 500 / 1,000 / 5,000 words, to set the honest
    minimum and validate the confidence bands.
  - Calibration check: of texts scored 80, ~80% should genuinely be same-author.
  - **Fixed vs. per-profile weights** (D7, D19; both retired): same ROC harness, run with default weights and
    with per-profile fitted weights, fitted on training data only and measured on held-out
    books.

*The README has the current figures. These are kept for the decisions they led to.*

**M7 measured results** (`tools/validate`, six authors — Austen, Dickens, Doyle, Melville,
Twain, Wilde — each trained on one book and tested on a different one, so topic and character
names cannot leak):

| Background | Pooled AUC | Own-author mean | Other-author mean |
|---|---|---|---|
| Shipped bootstrap (modern web text) | 0.756 | 76.8 | 57.7 |
| Period-matched | **0.885** | 66.7 | **9.6** |

Two findings, both of which changed the design:

1. **D4 is confirmed, and the effect is large.** Identical authors, identical test, only the
   background changed: **+0.13 AUC**. "Background quality is a ceiling on score quality" was an
   argument in §7.4; it is now a measurement, and it is the strongest single reason to run
   `--build-background` against real prose.
2. **D7 reversed.** With four authors and the mismatched background, fitting was worth +0.0015
   AUC — noise, which is what closed the question the first time. With six authors and a
   period-matched background it is **+0.037 mean**, reaching +0.095 for Melville and +0.079 for
   Twain. That is a real effect, and it was invisible until the background stopped distorting
   every distance. Fitting was implemented (D19), and later retired (D20).

The pooled 0.885 sits under §14's 0.95 target. Part of that is the register finding below;
part is that these are 19th-century novels scored against a background this tool was not built
for. The number to watch is the comparison, not the absolute.
- **Adversarial test**: an LLM writes in a target voice, runs the loop, and we confirm
  (a) scores actually rise across iterations, and (b) the anti-gaming guards fire on
  deliberately degenerate inputs (phrase-stuffed, sawtoothed, verbatim-copied).
- **Benchmarks**: `criterion` suites for each §13.5 target, run in CI with a regression
  threshold so a performance cliff fails the build like a broken test.
- **Determinism**: identical input must produce a byte-identical score across runs and
  thread counts — `-a foo.md` twice, or with `--threads 1` vs `--threads 8`, must agree
  exactly. Seeded `ChaCha` RNG rather than the platform generator; parallel reductions
  ordered deterministically (accumulate per chunk, combine in index order) so `rayon`'s
  scheduling can't perturb float summation. Without this, an agent loop can't tell a real
  improvement from scheduler noise.
- **Safety**: `cargo clippy -D warnings` and a `cargo-fuzz` target on the normalizer and
  tokenizer — they eat arbitrary user files and are the most likely source of a panic on
  real-world input. (`cargo deny` dropped: no distribution, no supply-chain surface worth
  the CI time.)
- **Install test**: install/uninstall/reinstall on macOS, including the `--purge` path and
  the "no PATH entry" path. `--self-test` (§12.7) is the standing smoke test and runs on
  every install.

---

## 15. Privacy, security, consent

- **Zero network paths in the default build.** The `llm` feature (voice card) is the only
  one that would add one, and it's deferred (§16). Until then the binary makes no outbound
  connections at all, which is the right posture for a tool whose data is a person's
  complete personal writing.
- The corpus is personal writing: `~/.voice_analyzer/` is created `0700`, files `0600`.
- `--export` warns when `--with-corpus` is used (that's someone's full body of work).
- No telemetry. Ever.
- The skill instructs agents to confirm authorization before ingesting a third party's
  writing, and the README states the intended use: writing in a voice **with consent** —
  ghostwriting, personal-assistant drafting, brand-voice consistency, style coaching.

---

## 16. Milestones

| Phase | Deliverable |
|---|---|
| **M0 — Tagger** | ✅ **Done.** 94.96% test accuracy, 2.89 MB embedded model, 18 tests green. Workspace, shared feature extractor, zero-copy model format, trainer, and evaluation harness all built. |
| **M1 — Skeleton** | ✅ **Done.** Two-crate workspace, full CLI surface, storage layout, sqlite manifest, `vectors.bin`, normalization, PTB-style segmentation, 47-feature registry with schema versioning, ingest/archive/rebuild/forget, `--list/--stats/--ls-corpus`, `--since/--until`. 62 tests green. Scoring is a stub that names its milestone. |
| **M2 — Features** | ✅ **Done.** Families 6.1–6.7 complete: **1,389 columns** — 69 interpretable scalar features across 6 families, plus 247 function words, 49 POS unigrams, 256 POS-bigram buckets and 768 char-gram buckets. `--dry-run` prints the extracted vector. Document extraction (D13) covers `.docx`, `.pdf` and `.html` alongside plain text. |
| **M3 — Scoring** | ✅ **Done.** Bootstrap background (580 docs), Burrows's Delta + cosine delta + weighted deviation, ranked deviation table, `--build-background`/`--add-background`/`--background-stats`, `-a` with stdin support. Measured separation: own writing 0.39–0.48 weighted deviation, foreign 2.66–2.82. 83 tests green. No 0–100 yet, by design. |
| **M4 — Calibration** | ✅ **Done.** Leave-one-out (rank-1 updates, verified against full recomputation), impostor pool + Scorer C with resampled feature subsets, IRLS/Platt fusion with target correction → the real 0–100, bootstrap confidence intervals over passages, per-passage scores, `--threshold` with exit 2, AUC/EER/false-accept rates in `--stats`, auto-recalibration on every ingest. 98 tests green. |
| **M5 — Report** | ✅ **Done.** JSON schema v1, every deviation carrying a concrete `fix`, `next_actions` ranked one-per-family, `loop_advice`, passage heat map, `--verify` with holds/soft/overfit verdicts, `--full`, adaptive chunking, plus `--against` (discrimination), `--compare` (two drafts head to head) and `--explain` (one feature or family in depth). |
| **M6 — Skill + install** | ✅ **Done.** `install.sh` (toolchain check, release build, symlink, PATH prompt, config, skill, self-test) and `uninstall.sh` with a guarded `--purge`; `--self-test` running 14 behavioural checks; `--uninstall` built into the binary; and the Claude Code skill — `SKILL.md` plus a reference and two worked examples. 111 tests green. |
| **M7 — Hardening** | ✅ **Done.** Idiolect keyness (signature phrases + anti-phrases, nested n-grams collapsed, function words excluded), verbatim-overlap guard with an author-relative cap, phrase-stuffing detection, **register sub-profiles with automatic selection and per-register calibration**, **profile export/import**, the statistical validation suite against six public-domain authors, and the D7 experiment — run, and it reversed the decision. 128 tests green. |
| **M8 — Deferred** | LLM voice card, recency-weighted drift model, `--segment` for multi-author documents. Revisit only if the core proves out — and the voice card may never be needed (D13). |

BM25 exemplar retrieval (§6.9) lands in M5 with the rest of the agent-facing surface — it's
an index over data M1 already stores.

M1–M6 is a genuinely useful tool. M7 is what makes the number trustworthy.

Nothing is blocked. M0 was previously gated on treebank licensing; personal-use scope
removes that constraint, so training can start immediately on EWT + GUM.

One sequencing note: **build the background corpus (§7.4) before M3**, not during it. It's
the highest-leverage input in the tool and it's gathering work rather than coding work, so
it can proceed in parallel with M1–M2 and be ready when the scorer needs it.

---

## 17. Decisions

### Settled

| # | Decision | Consequence |
|---|---|---|
| D1 | **Rust**, 2021 edition, pinned MSRV | §13 |
| D2 | **Personal, non-commercial, never distributed** | No redistribution constraints, no release engineering, no cross-platform matrix |
| D3 | **Tagger trained on UD EWT + GUM** | Best available English tagger; licensing is not a constraint under D2. Unblocks M0 |
| D4 | **Background corpus built locally from modern prose** (§7.4) | Removes the pre-1929 distortion a redistributable corpus would have forced. Highest-leverage input in the tool |
| D5 | **Data in `~/.voice_analyzer/`**, respecting `$XDG_DATA_HOME` if set | Visible and easy to back up — it holds irreplaceable personal writing |
| D6 | **macOS arm64 is the target platform**; Linux incidental, Windows out of scope | §12 |
| D7 | ~~Fixed family weights in v1~~ — **retired.** D19 replaced it with fitted weights and was itself retired by D20. Weights are fixed again, as part of D20 | See D20 |
| D8 | **No holdout below 100 docs**; above it, a 15% slice tests calibration honesty only — never withheld from the centroid | LOO is the right technique for small corpora; the holdout is a quality-reporting tool, not a Goodhart defense (§7.6, §10.3) |
| D9 | **Full disclosure to the agent** (`--full` by default in JSON); overfitting handled by `--verify` rescoring with a fresh seed, not by secrecy | The adversary is your own agent, so the risk is self-deception, not attack. Detect gaming instead of trying to prevent it (§10.2, §10.3) |
| D10 | **Default threshold derived per profile** — the 25th percentile of the LOO genuine distribution, not a constant. Taken per draft length since D21 | A fixed bar is punishing on weak profiles and trivial on strong ones; "as good a match as the author's weaker work" is defensible and self-calibrating (§8.6) |
| D11 | **No score below ~10 docs** — diagnostic-only mode, exit 3, never a fabricated number | Below the floor the calibration fit is undefined, not merely noisy; the deviation table needs no calibration and stays useful (§7.8) |
| D20 | **The three scorers count equally**, each scaled by its spread within the two populations, followed by a two-parameter logistic with a positive slope | The three are strongly correlated, so a free fit gave some of them the wrong sign and a draft could score higher by moving away from the author. A property test now holds that closer never scores lower |
| D21 | **Calibration is matched to length.** The author's and other people's passages of 100, 200, 400, 800 and 1,600 words each get a fit, a pass mark and feature ranges; a draft interpolates between them. A whole work is held out: a book group, or a set of near-duplicates | Short text is noisier, and judging it by whole documents read noise as deviation. Public set, 100 to 1,600 words: the author's own unseen text passed .005–.30 of the time before and .35–.54 after; features wrongly flagged on it fell from .37–.12 to .05–.08 |
| D22 | **A column's background sd has a floor** (the 10th percentile of its family) **and z is clipped at 3.** Deviations divide by the author's sd combined with a quarter of the background's | One "thence" moved a foreign draft from 0 to 67 in a test. Spread measured inside one book misses how an author shifts between books: adding the quarter took wrongly flagged features at 1,600 words from .105 to .077 |
| D23 | **Generic machine drafts are in every background**: 48 in the repository, each counted up to four times, making up to a quarter of the comparison texts. They stay out of the phrase table | The usual alternative to an author's own draft is a machine one, and the treebanks hold nothing like it. It costs some ranking among people: on the period background AUC is .842 .797 .863 .876 .909 with drafts and .869 .818 .880 .890 .919 without. It is not an AI detector |
| D24 | **The copying limit never exceeds 20%**, and near-duplicate documents do not raise it. `--revises` leaves a named document out of the check | Nine near-duplicates could raise the author-relative limit to 95%, which switched the check off |
| D25 | **Only deviations of at least 2 sigma become instructions**, at most five, never a feature that is only a measurement. A missing phrase needs 3 expected uses at the draft's length | Nearly every draft, the author's own included, used to get a full list of things to fix. On unseen own text it is now about two |
| D12 | **No semantic/embedding family**; topical relevance serves priming only, via BM25 retrieval | Embeddings measure subject, not voice — including them would reward on-topic drafts and look like validation. Also removes the ONNX dependency and the last non-`llm` network path (§6.9) |
| D19 | ~~Per-profile family weights are fitted at 20+ documents~~ — **retired by D20** | The logistic was fitted on distances under the default weights while scoring used the fitted ones, so the two measured different things. With that fixed and length matched, fitting gave no consistent gain |
| D18 | **Platt target correction, not just a ridge penalty** | Perfect separation is the common case for a distinctive author; without it posteriors saturate at 0/1 and D10's pass mark becomes 100, rejecting every genuine draft (§7.5) |
| D17 | **Author-relative deviations are floored against the background sd**, not just the author's own scale. D22 adds a quarter of the background sd to the author's instead of using it as a minimum | An author with zero variance on a feature otherwise divides by epsilon and reports millions of sigmas, burying every real finding (§8.2) |
| D16 | **Wide blocks are hashed into fixed buckets**, not derived per corpus (768 char-gram, 256 POS-bigram) | A corpus-derived vocabulary makes profiles incomparable and drifts as the corpus grows. Collisions are harmless in the families that feed Delta rather than the deviation table (§6.3) |
| D15 | **`vectors.bin` is read, not mmap'd**; the manifest owns the sha → row mapping | At this corpus size mmap buys nothing and costs `forbid(unsafe_code)`; the format is unchanged so it can be revisited (§4) |
| D14 | **Tagger accuracy is ~95%, not ~97%** — accepted rather than chased | 405k tokens is all the PTB-tagged English available; other treebanks use incompatible tag sets. Systematic tagger bias cancels between corpus and candidate, so the shortfall costs less than the number suggests (§6.4, §13.2) |
| D13 | **v2 deferrals confirmed**, with two amendments: `--since`/`--until` date filtering and docx/pdf extraction both land in M2 | Drift is a real v1 accuracy problem with a cheap filter-shaped fix; and a corpus you can't build is worse than a dependency you don't need (D4) |

### Still open

None. Every question raised during planning is resolved in the table above.

The decision most worth revisiting once real data exists is the **D11 scoring floor**, which is
reasoned rather than measured. The biggest known lever on accuracy is a background built from
writing that resembles the author's (D4).

One finding is recorded but unaddressed: **a profile built from one register does not
transfer to another.** In validation, Wilde trained on *De Profundis* (a confessional prison
letter) scored *The Picture of Dorian Gray* at AUC 0.601 — barely above chance, on the same
author. Every other author scored 0.85–1.00. This is the empirical case for §7.3's registers,
and it is why `--tag` matters more than it looks: a profile of someone's essays will not
recognise their email.

One performance lever is identified but unspent: the tagger does 17 binary searches per token
over a 106k-key table, which is cache-hostile. Replacing the sorted-array lookup with an
open-addressed hash table in the model format would likely be worth 3–5x, and is the first
thing to try if tagging throughput becomes a constraint. It is not one today.

One deferral is a genuine judgment call rather than a clear win: the **LLM voice card** (D13).
It's deferred partly on cost and partly on the argument that the agent consuming this tool can
read the archived corpus itself and form a better, task-specific qualitative read than a stored
card would give it. If priming turns out to be the weak link in the loop, that argument is the
first thing to re-examine.

### Known consequences to live with

- **Feature-vector schema churn** — `vectors.bin` is a packed matrix with fixed column order,
  so adding a feature family invalidates every stored vector. Mitigated by `--rebuild` from
  the archive (§4); re-extracting a 1M-word corpus takes seconds. This is exactly why the
  archive is the source of truth and why calibration has to stay cheap (§13.4).
- **Background corpus quality is a ceiling on score quality.** A thin or single-genre
  background makes every score worse in ways the tool cannot detect or report. §7.4's
  adequacy targets exist because this failure mode is silent.
- **Leave-one-out understates variation on a homogeneous corpus.** Each held-out document is
  scored against a profile built from documents very like it, so the genuine distribution comes
  out tight and D10's pass mark comes out high. On the M4 test corpus — deliberately templated
  — a held-out document in the same voice scored 92 against a pass mark of 96. Real corpora
  vary far more, but it is a reason to watch the `own-score spread` line in `--stats`: a spread
  near zero means the pass mark is stricter than the author's real range justifies.
- **A stored format needs a version or a fallback, and calibration.json had neither.** §4's
  schema guard covers `vectors.bin`; when registers wrapped the stored calibration in a set,
  every existing `calibration.json` began failing with `missing field 'main'` — a JSON error
  naming an internal field, for a user who changed nothing. `load` now tries the old shape and
  wraps it. The general point: the guard was built for the file whose format was expected to
  change, and the breakage came from the one that wasn't.
- **A format change turns every ad-hoc read path into a bug.** Three separate places
  reconstructed a document's text from the archive with their own `from_utf8_lossy` — ingest's
  rebuild, the idiolect builder, and the verbatim indexer. Harmless while the archive only held
  UTF-8; the moment it could hold a `.docx`, each of them would have fed zip container bytes to
  the tokenizer and built a profile of binary noise, with no error anywhere. They now share one
  `store.read_text()`. The lesson is not about extraction: it is that duplicated read paths
  stay correct only until the thing they read changes.
- **Copying a live SQLite file is not a backup.** Export produced bundles that imported
  "successfully" into a profile with zero documents, twice over and for two separate reasons.
  First, the manifest runs in WAL mode, so recent commits live in `manifest.sqlite-wal` and a
  bundle copying only `manifest.sqlite` gets a database that opens cleanly and is empty.
  Second, after fixing that, import still lost everything: creating the profile opens a
  connection to a fresh empty manifest, and SQLite flushed that empty database over the
  imported one when the handle dropped. Both failures are silent — the export reports success
  and the import reports success.
- **A guard threshold has to be measured, not assumed.** The verbatim cap started as a flat
  2% of shared 8-word runs. That assumes every writer reuses their own phrasing equally, and
  they do not — someone with stock formulations would be flagged for copying themselves
  forever. The cap is now `max(2%, author's own 95th-percentile self-overlap x 1.5)`, computed
  from how often the corpus's own long runs recur across its own documents, up to 20% (D24).
- **`set -euo pipefail` turns a missing directory into a silent exit.** `uninstall.sh --purge`
  quietly did nothing on an archive holding a config file but no profiles yet: `find` on the
  absent directory returned non-zero, `pipefail` propagated it, and `-e` ended the script
  before it printed anything. Shell strictness makes scripts fail early, which only helps if
  they also fail *loudly*.
- **Advice must reason from the number the user sees.** `loop_advice` originally derived its
  guidance from deviation ratios and told a draft sitting four points under the pass mark that
  it was "still far out" — true in distance terms, nonsense next to the score on screen. It now
  reasons from score-versus-threshold when a score exists, falling back to distances only when
  there is none.
- **Redundant features double-count a habit.** `apostrophe_per_1k` was numerically identical
  to `contraction_rate` — the same clitics counted twice — which under fixed family
  weights silently doubles that dimension's influence. It now measures possessives, via the
  POS tag rather than by counting apostrophes. Worth watching for as §6.8 adds more features:
  two features that correlate at 1.0 are one feature with twice the weight.
