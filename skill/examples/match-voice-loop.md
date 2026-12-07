# A worked revision

Sam asks for a post about moving house. `--stats` shows an `essay` register that is ready.

```bash
voice_analyzer -p sam --tag essay --stats
voice_analyzer -p sam --tag essay --exemplars notes.md
voice_analyzer -p sam --tag essay -a draft.md --json      # exit 2
```

```jsonc
{
  "words": 412, "score": 58, "pass_mark": 83, "passed": false,
  "next_actions": [
    "Sentence lengths are too even. … (0.31 here; the author averages 0.78, usually 0.6 to 0.95)"
  ],
  "passages": [
    { "start_word": 0,   "end_word": 110, "score": 84, "excerpt": "…" },
    { "start_word": 104, "end_word": 209, "score": 12, "excerpt": "It is important to note that…" }
  ],
  "phrases": { "unlike_author": [ { "phrase": "crucial", "yours": 2 } ] }
}
```

1. Words 104–209 score far below the rest, so rewrite that passage first. Score again: 74.
2. Vary the sentence lengths, and replace "crucial". Score again: 88. The draft is now 520 words and
   `pass_mark` is 85, so it passes.
3. Verify:

```bash
voice_analyzer -p sam --tag essay -a draft.md --verify --json   # exit 0
```

```jsonc
{ "score": 88, "pass_mark": 85, "passed": true, "confidence": "medium",
  "verify": { "verdict": "holds", "threshold_holds": true, "score": 87 } }
```

Report: "It scores 88 against a pass mark of 85 for this length, and five redraws agree. Scores are
provisional, because the tool is still using its built-in background."

If `verdict` is `overfit`, the draft was fitted to one draw of the metric: revise the writing,
not the number. If it is `soft`, report it as provisional.
