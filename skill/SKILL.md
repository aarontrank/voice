---
name: voice-analyzer
description: Measure writing against a specific person's voice, and revise until it matches. Use when asked to write or edit something that must sound like a particular author ("in my voice", "match how X writes", "does this sound like me"), or when building or updating a corpus of someone's writing. Requires the voice_analyzer CLI.
---

# voice_analyzer

A local CLI that learns a writing voice from a corpus and scores new writing 0–100
against it, with a ranked list of what to change. Everything runs on this machine;
the tool makes no network requests.

## When to use this

- Drafting or editing something that has to sound like a specific person.
- Checking whether a draft already sounds like them.
- Building or extending the corpus a profile learns from.

Do **not** use it as an AI-text detector or to judge writing quality. It answers one
question: does this match *this person's* writing.

## First, check what exists

```bash
voice_analyzer --list                  # profiles, document counts, word counts
voice_analyzer -p NAME --stats         # the profile's own habits and calibration
```

`--stats` is worth reading before drafting. The `VOICE PROFILE` section is a
description of how the person writes — sentence length and its spread, punctuation
rates, hedging versus assertion, pronoun use. Prime yourself on it.

If `--list` is empty, or the profile you need does not exist, you need a corpus first.

## Building a corpus

```bash
voice_analyzer -p NAME -i ~/writing --recursive --tag essay
voice_analyzer -p NAME -i ~/mail/sent --recursive --tag email
voice_analyzer -p NAME --stats
```

- **Tag by register.** People write differently in email than in essays. Tags let
  those be scored separately, and prevent the false negative where a Slack message is
  judged against long-form prose.
- **Re-ingesting is safe.** Documents are content-addressed; the same file twice is a
  no-op.
- **Watch the adequacy line.** Below 10 documents / 15,000 words no score is possible
  at all — the tool will say so and emit diagnostics only. Below 20 documents /
  50,000 words scores carry `confidence: low`.
- **Honor corpus authorization.** An explicit request to train on identified public-domain
  works authorizes their ingestion; do not ask for the same authorization again.


For book corpora or metadata updates, prefer `--batch training.json`; it rebuilds once
and unchanged batches are computational no-ops. Each chapter stays a document; assign
all chapters/related editions of a work the same `group`. Preserve fictional dialogue
with per-document `strip_quotes: false`. Read [reference.md](reference.md#batch-corpus-updates)
for the manifest schema and interrupted-batch recovery.

Set `--default-register fiction` for literary profiles. Analysis uses explicit `--tag`,
then explicit `--auto-register`, then the profile default (`whole` if unset). Automatic
nearest-register selection is opt-in. `--against` compares uncapped scores under the same
register, and reports no score for missing/uncalibrated rival registers.

Use `--evaluate-groups --tag fiction --against AUTHOR1,AUTHOR2` to check independent
books and similar authors. It evaluates a fixed distance baseline, not calibrated
probabilities. A single-book author is skipped as a test target. Treat bootstrap-based
literary scores as provisional; a high training score or stable reseed is not validation.
Phrases marked `content_marker` are name/content clues, not style instructions.
Stale calibration errors require `--rebuild`; never bypass them by deleting the fingerprint.

## Matching a voice

This is the loop. Follow it in order.

```bash
# 1. Prime: read the profile's habits and its most relevant existing passages.
voice_analyzer -p NAME --stats

# 2. Draft, then score.
voice_analyzer -p NAME -a draft.md --json

# 3. exit 2 means the pass mark was not reached. Revise and repeat.
# 4. exit 0 means it was. Then, and only then:
voice_analyzer -p NAME -a draft.md --verify --json
```

Exit codes: `0` pass, `2` below the pass mark, `3` profile too small to score,
`4` stored data predates a change to the tool (run `--rebuild`).

### Reading the JSON

Act on these fields, in this order:

1. **`next_actions`** — three to five instructions, already ranked and limited to one
   per feature family. Start here. If you do nothing else, do these.
2. **`passages`** — per-passage scores. Find the lowest one and rewrite that
   paragraph; a single off-voice passage drags the whole document.
3. **`top_deviations`** — every feature that differs, each with a `fix` written as an
   instruction, plus `yours`, `author_mean`, `author_range` and `z` (deviation in the
   author's own standard deviations). Work these in order of `|z|`.
4. **`loop_advice`** — says whether to keep going or stop.
5. **`style_score`**, **`score`**, **`copy_penalty`**, **`confidence`** — distinguish
   uncapped style from copying penalties. `passage_mean_ci95` is an interval for the
   mean of overlapping passage scores, not uncertainty about the whole document.
   The legacy `ci95` is null. Optimize concrete deviations rather than a number.

### Rules

- **Fix rhythm before vocabulary.** Sentence-length variation is the most audible
  dimension of voice and the one uncalibrated prose gets wrong first. A draft with
  the right words and metronomic sentences still sounds wrong.
- **Change one or two dimensions per pass.** Change five and they trade off
  invisibly — the score moves and you cannot tell which edit did it.
- **Always run `--verify` before calling a draft done**, and report the verdict.
  It rescores uncapped style with a different random draw. `holds` means sampling stability;
  `overfit` means the draft was fitted to one sampling of the metric and the score is
  not trustworthy. Check `threshold_holds` and copying diagnostics separately; stability is not proof of authorship.
- **Never insert signature phrases mechanically.** Repeating an author's stock
  phrases to move a number produces pastiche, and the overshoot penalty catches it —
  being far *above* the author's rate is penalized exactly like being far below.
- **Stop at the pass mark, or when `loop_advice` says to.** Chasing 100 is the
  failure mode. When the remaining gap is inside the author's own variation, further
  editing is fitting noise.
- **Cap at about six iterations.** If the score is not moving, the problem is the
  approach, not the number of passes — say so rather than grinding.
- **Check discrimination when it matters.** `--against other-profile` says whether the
  draft matches *this* person or merely reads like competent prose. A margin under 10
  points means it would fit someone else nearly as well.
- **If `generic_prose` is true, a passing score is not a success.** The draft is
  scoring well by being unremarkable rather than characteristic. Make it more
  distinctive.
- **Report honestly.** If `confidence` is `low`, if the profile is below the floor,
  or if the background corpus is still the bootstrap, say so alongside the number.

## Diagnostics without a score

If the profile is below the scoring floor the tool exits 3 and still prints the
deviation table — those need only per-feature means. The guidance is usable; the
0–100 is not, and the tool refuses to invent one.

## More

- `reference.md` — full flag list and JSON schema.
- `examples/ingest-corpus.md` — building a profile from scratch.
- `examples/match-voice-loop.md` — a worked revision loop.
