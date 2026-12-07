# voice_analyzer reference

`voice_analyzer --help` lists every flag. This page covers what it does not explain.

- [Choosing what to compare with](#choosing-what-to-compare-with)
- [Analysis JSON](#analysis-json)
- [Other commands](#other-commands)
- [Background](#background)
- [Batch corpus updates](#batch-corpus-updates)
- [Book corpora and grouped evaluation](#book-corpora-and-grouped-evaluation)

## Choosing what to compare with

A draft is compared with one register or the whole profile, chosen in this order: `--tag NAME`
(`--tag whole` for everything), `--auto-register` (the nearest one), the stored
`--default-register`, the whole profile. A register with 5 to 7 documents gives
deviations but no score (exit 3).

`--since` and `--until` work with `--rebuild`, which keeps the window until
`--rebuild --all-dates`, and with `--ls-corpus`. Anywhere else they are an error.

Drafts and corpus files can be `.txt`, `.md`, `.html`, `.docx` or `.pdf`; `-a -` reads
standard input. For `.doc`, `.rtf` and scanned PDFs the error says how to convert them.

## Analysis JSON

`voice_analyzer -p NAME -a FILE --json`, schema `voice_analyzer.analysis/2`:

| Field | Meaning |
|---|---|
| `score` | 0–100, after the copying cap. Null when there is no score |
| `no_score_reason` | Why `score` is null |
| `style_score`, `copy_penalty` | The score before the cap, and the points it cost |
| `pass_mark` | The score that 75% of the author's own passages of this length reach |
| `threshold`, `passed` | The bar used (`pass_mark` unless `--threshold` was given), and the result |
| `confidence` | `high`, `medium` or `low`, from the draft's length and the calibration |
| `generic_prose` | True when it passes, but 5% of other people's writing scores as high |
| `words`, `register_used` | Null `register_used` means the whole profile |
| `next_actions` | Up to five instructions, only for habits 2 or more sigmas off. May be empty |
| `passages` | Scores of overlapping passages. They are short, so compare them with each other, not with the pass mark |
| `top_deviations` | Every feature: `yours`, `author_mean`, `author_range`, `z` (in the author's own sigmas, for this length), `fix` |
| `phrases` | `unlike_author`: words the author never uses. `missing_signatures`, `overused`: the author's stock phrases, absent or overdone |
| `verbatim` | `share` of 8-word runs found in the corpus, the `limit`, and `capped` |
| `revises` | The documents `--revises` left out of that check |
| `verify` | With `--verify`: `verdict`, `threshold_holds` (the pass mark was met on every draw), and the `score` that disagrees most |
| `loop_advice` | A rough hint. It can say to stop while `score` is far below `pass_mark`; go by the score |
| `calibration`, `background` | `auc` under 0.8 means a weak profile; `is_bootstrap` means the shipped background |
| `passage_mean_ci95` | An interval for the mean passage score, not for `score` |

A score is a model estimate, not a probability of authorship.

`--stats --json` has `calibration.pass_marks` by length, `profile.tags` with `register_ready`, and
`profile.near_duplicate_sets`. Add `--full` for the thousands of comparison columns.

## Other commands

- `--compare A B`: two drafts side by side. Compare drafts of similar length.
- `--against NAME,NAME`: also scores the draft against other profiles. `discrimination.verdict` is
  `weak` when it fits someone else nearly as well.
- `--explain rhythm -a FILE`: one family or feature next to the author's range at that length. Its
  exit 0 is not a pass, and `author_p50` is null.
- `--export F.vaprof`, `--import F.vaprof -p NAME`: move a profile. Without `--with-corpus` the
  copy cannot be rebuilt or use `--revises`. With it, the file holds the person's writing.

## Background

`--build-background DIR` replaces the comparison texts with your own: writing by many other
people, one document per file. `--add-background DIR` adds files it does not have yet.
Run `--rebuild --all` after either. `--background-stats` shows what is in use.

## Batch corpus updates

Adds, replaces and removes many documents in one step, and rebuilds once.

```json
{
  "documents": [
    {
      "path": "chapters/chapter-01.txt",
      "title": "Book title, chapter 1",
      "date": "2021-05-01",
      "tags": ["fiction"],
      "group": "stable-work-id",
      "strip_quotes": false,
      "keep_code": false
    }
  ],
  "remove": ["SHA or stored path"],
  "default_register": "fiction"
}
```

`voice_analyzer -p NAME --batch FILE.json`; add `--dry-run` to check it first. Only `path` is
required, and it is relative to the JSON file. Give full metadata every time: an omitted `title`, `tags`
or `group` is reset. Changed content at a known path replaces the old document. Any error
leaves the live profile as it was.

One command writes to a profile at a time. A lock left by a dead process is taken over
automatically. An interrupted batch leaves `NAME.batch-journal.json` in the storage folder, which
blocks writing. Show it to the person before touching anything. Once no process is
writing, use its `live`, `backup` and `prepared` paths:

- `live` is missing and `backup` exists: move `backup` to `live`.
- `live` exists: keep it. `backup` is the older profile, `prepared` the unfinished one.
- Neither exists (a new profile): move `prepared` to `live`, or drop it.

Then remove the journal and check `--stats`.

## Book corpora and grouped evaluation

Make each chapter a document, and give all chapters and editions of one work the same `group`:
calibration then holds out the whole work. Use `"strip_quotes": false` to keep dialogue.

`--evaluate-groups --tag fiction --against AUTHOR1,AUTHOR2` holds out each book and reports which
profile is nearest. Every document needs a `group`, and each author needs 10 documents and 15,000
words left after the hold-out, so an author with one book is skipped. It tests a plain distance, not
the 0–100 score. Include similar writers: they are the ones that get confused.
