# Building a profile from scratch

## 1. Find the writing

Look for prose the person actually wrote, not things they received or quoted.
Good sources: blog exports, essay drafts, sent mail, newsletters, long Slack or
forum posts. Bad sources: anything quoting someone else at length, meeting notes
transcribed from others, and — importantly — text they only edited.

Formats: plain text, markdown, HTML, `.docx` and `.pdf` are all read directly —
no conversion step. `.doc` and `.rtf` are not; the error names the command to fix
each one.

## 2. Ingest by register

```bash
voice_analyzer -p aaron -i ~/writing/essays   --recursive --tag essay
voice_analyzer -p aaron -i ~/writing/posts    --recursive --tag blog
voice_analyzer -p aaron -i ~/mail/sent        --recursive --tag email
```

Tag as you go. Retagging later means re-ingesting, and registers are what stop an
email being judged against essays.

Quoted replies and block quotes are stripped by default. Leave that alone unless
you have a specific reason — a mail archive that keeps reply chains trains the
profile on everyone the person has ever corresponded with.

## 3. Check what you have

```bash
voice_analyzer -p aaron --stats
```

Read three things:

- **`adequacy`** — "diagnostic-only" means no score is possible yet. It will tell
  you exactly how many more documents or words are needed.
- **`REGISTERS`** — a register needs 5 documents and 5,000 words to be usable on
  its own.
- **`CALIBRATION`** — `ROC-AUC` under 0.8 means the profile does not separate this
  person's writing from other people's reliably, and scores should be treated as
  indicative. `own-score spread` near zero means the corpus is unusually
  homogeneous and the pass mark will be stricter than the person's real range.

Targets: **20+ documents, 50,000+ words, 2+ registers.**

## 4. Improve the background corpus

Every score is z-scored against a reference sample of how people write in general.
The shipped one is a bootstrap — genuinely multi-author, but small.

```bash
voice_analyzer --build-background ~/reading/
voice_analyzer --background-stats
```

Point it at saved articles, newsletters, downloaded books — modern prose you have
on disk. This is the highest-leverage single improvement available, because a thin
background degrades every score in a way the tool cannot detect on its own.

## Curation notes

- A document under 150 words is archived but excluded from the profile: its rates
  are too noisy to average in.
- To drop something: `voice_analyzer -p aaron --forget <sha-prefix>`.
- Voice drifts. To profile only recent writing:
  `voice_analyzer -p aaron --rebuild --since 2022-01-01`.
