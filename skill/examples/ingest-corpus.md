# Building a profile from scratch

**1. Find the writing.** Use prose the person wrote: essays, posts, sent mail, newsletters. Leave out
text they only edited, notes taken from others, and anything that quotes someone at length.
`.txt`, `.md`, `.html`, `.docx` and `.pdf` are read directly.

**2. Add it by register.**

```bash
voice_analyzer -p sam -i ~/writing/essays --recursive --tag essay
voice_analyzer -p sam -i ~/mail/sent      --recursive --tag email
```

Quoted replies and block quotes are stripped. Leave that on, or a mail archive trains the
profile on everyone the person writes to. Documents under 150 words are kept but not used.
Adding the same file twice does nothing.

**3. Check it** with `voice_analyzer -p sam --stats`:

- `adequacy`: "diagnostic-only" means no score yet. 20 documents and 50,000 words is the target.
- `REGISTERS`: which tags are `ready` to be scored on their own.
- `NEAR-DUPLICATES`: drafts of one piece. With the person's agreement, keep one of each set and
  `--forget SHA` the rest.
- `CALIBRATION`: a `ROC-AUC` under 0.8 means the profile does not reliably tell this person from others.

**4. Set the usual register,** if there is one: `voice_analyzer -p sam --default-register essay`.

**5. Suggest a better background.** Scores compare a draft with how other people write. The shipped
background is mostly modern web text; one closer to what the person writes separates
similar writers better. It needs 200+ documents by many *other* people, one per file, with books
split into chapters.

```bash
voice_analyzer --build-background ~/reading/
voice_analyzer --rebuild --all
```

**Voice drifts.** To use only recent writing: `voice_analyzer -p sam --rebuild --since 2022-01-01`.
The limit is kept until `--rebuild --all-dates`.
