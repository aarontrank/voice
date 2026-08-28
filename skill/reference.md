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
bootstrap; building one from real modern prose measurably improves every score.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success, or threshold met |
| 1 | Usage or I/O error |
| 2 | Score below the threshold |
| 3 | Profile below the scoring floor — diagnostics only, no score |
| 4 | Stored data predates a change to the tool; run `--rebuild` |

## Analysis JSON (`schema: "voice_analyzer.analysis/1"`)

```jsonc
{
  "schema": "voice_analyzer.analysis/1",
  "profile": "aaron",
  "score": 92,                  // null when no score is defined
  "ci95": [89, 91],             // bootstrap interval across passages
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

A calibrated posterior probability, not a similarity percentage. 80 means roughly an
80% chance the text came from that voice, given how much the author's own documents
vary and how other writers score against the same profile. It is an estimate of
stylistic match — not evidence of authorship.
