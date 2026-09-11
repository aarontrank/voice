# voice_analyzer reference

## Actions

| Flag | Meaning |
|---|---|
| `-i, --ingest PATH...` | Ingest files or directories into a profile |
| `-a, --analyze PATH` | Score a file against a profile (`-` reads stdin) |
| `-p, --profile NAME` | Profile to use (env: `VOICE_PROFILE`, default `default`) |
| `--list` | List profiles |
| `--stats` | Profile habits, registers, and calibration quality |
| `--ls-corpus` | List archived documents |
| `--create NAME` / `--delete NAME --yes` | Create or delete a profile |
| `--forget PATH\|SHA` | Remove one archived document and rebuild |
| `--rebuild` | Recompute every vector from the archive, then recalibrate |
| `--self-test` | Verify the build end to end |
| `--uninstall` | Remove the binary and skill (leaves the archive) |

## Supported input formats

`.txt` `.md` `.markdown` `.rst` `.org` — native.
`.html` `.htm` — script/style stripped, entities decoded.
`.docx` — Word documents.
`.pdf` — text-layer PDFs; paragraph breaks are inferred, so paragraph-level
features are less reliable than from other formats.

Not supported, with the fix named in the error: `.doc` (re-save as `.docx`),
`.rtf` (`textutil -convert txt`), and scanned PDFs with no text layer.

## Ingest options

`--tag TAG[,TAG]` register tags · `--title TEXT` · `--date YYYY-MM-DD` ·
`--recursive` · `--exclude GLOB` · `--no-strip-quotes` (quoted replies are stripped
by default — they are someone else's voice) · `--keep-code` · `--dry-run` (prints the
extracted feature vector and writes nothing)

## Analysis options

`--json` · `--verify` · `--threshold N` · `--top N` · `--full` · `--chunk N` ·
`--seed N` · `--since / --until YYYY-MM-DD` (restrict the profile to a date window) ·
`--tag NAME` (score against one register)

`--against NAME[,NAME]` — also score against other profiles. If the margin against
the best rival is under 10 points the text is generic rather than characteristic,
and the report says `discrimination: weak`.

`--compare A B` — two drafts against one profile, with the per-family difference.

`--explain rhythm` or `--explain burstiness` — one family or feature in depth;
add `-a FILE` to see a candidate's values against the author's range.

## Background corpus

`--build-background DIR` · `--add-background DIR` · `--background-stats`

The reference distribution everything is z-scored against. The shipped one is a
bootstrap and is not a validated literary reference. Use independent reference authors;
directory imports do not establish distinct author identities and report that count as unknown.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success, or threshold met |
| 1 | Usage or I/O error |
| 2 | Score below the threshold |
| 3 | Profile below the scoring floor — diagnostics only, no score |
| 4 | Stored data predates a change to the tool; run `--rebuild` |

## Analysis JSON (`schema: "voice_analyzer.analysis/2"`)

```jsonc
{
  "schema": "voice_analyzer.analysis/2",
  "profile": "aaron",
  "score": 92,                  // null when no score is defined
  "style_score": 92,            // uncapped style metric used for comparisons
  "copy_penalty": 0,            // style_score minus score
  "ci95": null,                 // legacy field
  "passage_mean_ci95": [89,91],  // mean of overlapping passage scores, not document uncertainty
  "register_selection": "profile default: fiction",
  "register_used": "fiction",
  "confidence": "high",         // high | medium | low
  "threshold": 96,              // the profile's own pass mark unless overridden
  "passed": false,
  "generic_prose": false,       // true = scoring well by being unremarkable
  "below_scoring_floor": false,
  "words": 514,

  "components": {               // raw scorer outputs, before fusion
    "delta": 0.855,             // Burrows's Delta
    "delta_cosine": 0.176,
    "deviation": 1.358,         // weighted, in the author's own sigmas
    "impostor": 1.0             // win rate against 25 random other writers
  },

  "families": [                 // where the difference concentrates
    { "family": "rhythm", "deviation": 0.83, "weight": 0.18, "features": 12 }
  ],

  "next_actions": [ "…3–5 ranked instructions, one per family…" ],
  "loop_advice": "…whether to keep going…",

  "top_deviations": [
    {
      "feature": "burstiness",
      "family": "rhythm",
      "yours": 0.31,
      "author_mean": 0.78,
      "author_range": [0.72, 0.83],
      "z": -4.1,                // in the author's own standard deviations
      "direction": "below",
      "fix": "Sentence lengths are too uniform. …"
    }
  ],

  "passages": [
    { "start_word": 0, "end_word": 171, "words": 171, "score": 92, "excerpt": "…" }
  ],

  "verify": {                   // present only with --verify
    "measure": "uncapped_style_score",
    "threshold_holds": true,
    "seed": 6840227782653933878,
    "score": 92,
    "gap": 0,
    "tolerance": 3,
    "verdict": "holds"          // holds | soft | overfit
  },

  "calibration": { "usable": true, "auc": 1.0, "quality": "strong",
                   "recommended_threshold": 96, "score_at_far5": 1 },
  "background":  { "is_bootstrap": true, "docs": 580 }
}
```

## What the score means

A model score fitted against the profile's genuine/reference distributions, not a validated
probability of authorship. `style_score` has no copying penalty; `score` retains the
copying cap and controls ordinary threshold acceptance. Comparisons use uncapped scores
under the same register. `verify.threshold_holds` checks the style threshold under both
seeds; it does not waive copying diagnostics.

## Batch corpus updates

```json
{
  "documents": [
    {
      "path": "chapters/chapter-01.txt",
      "title": "Book title — Chapter I",
      "tags": ["fiction"],
      "group": "stable-work-id",
      "strip_quotes": false,
      "keep_code": false
    }
  ],
  "remove": [],
  "default_register": "fiction"
}
```

Run `voice_analyzer -p NAME --batch training.json`; add `--dry-run` for a preflight
plan. Paths resolve relative to the JSON file. Optional `date` is `YYYY-MM-DD`;
omission preserves an existing date or uses source mtime on first ingest. Omitted title
uses the file stem, tags use an empty list, group uses an empty string, `strip_quotes`
defaults to true, and `keep_code` to false. Supply complete metadata to preserve it.
Each content hash has one record: duplicate content entries are rejected. Changed content
at an existing source path replaces the old document. `remove` accepts unique SHA prefixes
or exact stored source paths. Unknown fields, unreadable inputs, invalid dates, ambiguous
removals, and unavailable default registers fail. Dry-run estimates document changes;
register readiness is validated against the staged rebuilt corpus at commit time.

A batch stages changes outside the live profile, holds one vector matrix for additions,
and rebuilds/calibrates once. Unchanged batches skip those steps. Progress goes to stderr;
the JSON summary goes to stdout. Parsed caches can be deleted to reclaim space and are
not included in portable bundles. `--forget` deletes the corresponding parsed cache.
Only one CLI writer is admitted per profile. Wait for writers to finish before scoring.

An interrupted process can leave `NAME.writer-lock` and `NAME.batch-journal.json` in the
storage root. Do not remove a live writer's lock: its file contains the PID. After confirming
the process has ended, inspect the journal's `live`, `backup`, and `prepared` paths:

- If `live` is absent and `backup` exists, restore `backup` to `live` to roll back.
- If `live` exists, retain it; a remaining `backup` is the previous profile and `prepared`
  is uncommitted data. Keep a copy until the recovered profile passes `--stats`.
- For a newly created profile with no `live` or `backup`, the complete `prepared` directory
  can be moved to `live`, or discarded to abandon creation.

Remove the journal and stale lock after recovery, then inspect `--stats`. The CLI refuses
new writes while a journal remains. This is recoverable staged replacement, not a database
transaction spanning filesystem operations or a guarantee against hardware failure.

## Register selection and grouped evaluation

`--default-register NAME` stores a default; `whole` and `auto` are accepted. Precedence:
explicit `--tag NAME`, explicit `--auto-register`, stored default, then `whole`.
`--against` uses the same selected register for every rival and uncapped scores for
margins; missing or uncalibrated rivals have null scores. `--compare` follows the same
selection rules. A named register without its own usable calibration is diagnostic-only.

`--evaluate-groups --tag fiction --against AUTHOR1,AUTHOR2` reports JSON for every held-out
book. Set `group` with a batch first. It excludes the entire test book from its author's
training, removes exact test duplicates from rivals, and requires at least 10 remaining
training documents and 15,000 words per candidate author. Missing book metadata fails;
insufficient training skips the fold with a reason. Related editions/adaptations must
share a group identifier. Macro accuracy weights books equally; training centroids are
word-weighted. The measure is fixed standardized cosine distance, not the 0–100 fit.
A single-book author cannot be evaluated as a target. Include similar writers to expose
confusion hidden by broad modern-background comparisons.

Calibration contains `input_fingerprint`; legacy or mismatching inputs block scoring
until `--rebuild`. This includes vector contents and background changes. Export/import
preserves group/default metadata and fingerprints, but importing with a different
reference corpus requires rebuilding from a bundle that includes the corpus.
