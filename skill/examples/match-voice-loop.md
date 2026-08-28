# A worked revision loop

Goal: a draft that scores at or above the profile's pass mark, and survives
`--verify`.

## Prime first, draft second

```bash
voice_analyzer -p aaron --stats
```

Read the `VOICE PROFILE` block before writing anything. Drafting blind and
iterating wastes passes — most of the gap is closable up front by knowing that
this author runs ~9-word sentences with heavy variation, uses dashes, opens
sentences with "Look" and "So", and never writes in the passive.

## Iterate

```bash
voice_analyzer -p aaron -a draft.md --json
```

```jsonc
{
  "score": 71, "threshold": 96, "passed": false, "confidence": "high",
  "next_actions": [
    "Sentence lengths are too uniform. This is the single most audible difference in voice: vary hard, and let short sentences land next to long ones. (0.31 versus the author's 0.78)",
    "Too many nouns built from verbs (-tion, -ment, -ity). Turn them back into verbs: 'the implementation of X' becomes 'implementing X'. (18 too many in a document this length)"
  ],
  "passages": [
    { "start_word": 0,   "end_word": 171, "score": 84, "excerpt": "…" },
    { "start_word": 174, "end_word": 349, "score": 31, "excerpt": "It is important to note that…" }
  ],
  "loop_advice": "25 points under the pass mark. Work the top two or three deviations, then rescore."
}
```

Work it in this order:

1. **The worst passage.** Here, words 174–349 at 31 against 84 elsewhere. One bad
   paragraph drags the whole document; rewriting it is usually the largest single
   gain available.
2. **`next_actions`, one or two at a time.** Rhythm before vocabulary.
3. **Rescore.** Then repeat.

Do not change five things at once. If the score moves you will not know which edit
did it, and two edits can trade off against each other invisibly.

## Finish

```bash
voice_analyzer -p aaron -a draft.md --verify --json
```

```jsonc
{ "score": 97, "passed": true,
  "verify": { "score": 96, "gap": -1, "tolerance": 3, "verdict": "holds" } }
```

`holds` — the match survived a different random draw, so it is a property of the
writing rather than of one sampling of the metric. Report the score, the verdict,
and the confidence level to the user.

If the verdict is `overfit`, the score collapsed on reseeding. The draft was
fitted to the metric rather than to the voice; go back to the deviations and
revise the writing itself.

## When to stop

- `passed: true` and `verify.verdict == "holds"`.
- `loop_advice` says the remaining gap is inside the author's own variation.
  Further editing is fitting noise.
- Six iterations with no movement. Say so rather than grinding — the problem is
  the approach, not the iteration count.

## Scripting it

```bash
for i in $(seq 1 6); do
  if voice_analyzer -p aaron -a draft.md --threshold 90 --json > result.json; then
    voice_analyzer -p aaron -a draft.md --verify --json > verified.json
    break
  fi
  # revise draft.md using result.json
done
```

`--threshold` plus the exit code makes the loop scriptable with no JSON parsing:
`0` passed, `2` did not.
