---
name: voice-analyzer
description: Measure writing against a specific person's voice, and revise until it matches. Use when asked to write or edit something that must sound like a particular author ("in my voice", "match how X writes", "does this sound like me"), or when building or updating a corpus of someone's writing. Requires the voice_analyzer CLI.
---

# voice_analyzer

A local command that learns a writing voice from a corpus and scores new writing 0–100
against it, with a list of what to change. It answers one question: does this match *this
person's* writing? It does not detect AI text, prove who wrote something, or judge quality.

## Match a voice

To check a piece without changing it, skip steps 2 and 4.

**1. Choose the profile and the register.**

```bash
voice_analyzer --list
voice_analyzer -p NAME --stats
```

If it is not clear which profile is the person's, ask. If `REGISTERS` lists one like the piece
(email, essay) and it is `ready`, use it as `TAG` below and read `--stats --tag TAG` too.
Otherwise leave out `--tag TAG`.

**2. Read before you draft.** In `--stats`, read how the person writes: `VOICE PROFILE`,
`SIGNATURE PHRASES`, `NEVER USED`. Then read their own passages on the subject:

```bash
voice_analyzer -p NAME --tag TAG --exemplars notes.md    # a file with your notes, request or draft
```

Take the voice from them, never the sentences or the facts. Add no events or facts the person did
not give you. If you are short of them, ask, or write less.

**3. Draft, then score.** The JSON is long, so save it and read the fields you need.

```bash
voice_analyzer -p NAME --tag TAG -a draft.md --json > result.json; echo "exit $?"
```

| Exit | Meaning | Do |
|---|---|---|
| 0 | Passed | Step 5 |
| 2 | Below the pass mark | Step 4. But if the person wrote the piece and it is 20 or more points under, do [Is it the profile?](#is-it-the-profile) first |
| 3 | No score is possible | Tell the person why (`no_score_reason`). Never give a number, not even a guess. `top_deviations` is still usable |
| 4 | Stored data is out of date | Run what the message says. `--rebuild` is safe: it recomputes from the archive |
| 1 | Usage or file error | Read the message |

**The pass mark depends on the draft's length.** Read `pass_mark` in every result, because it
moves when the length does. Never reuse one from another draft, and do not set `--threshold`.

**4. Revise.** Make one or two changes and score again. Keep going until it passes, two rounds in a row
do not beat your best score, or you have done six. Keep the best version that still says the right
thing. Ignore `loop_advice`, which can say to stop while the score is still far off.

**If the person wrote the piece, change only what they asked you to change.** Their own sentences and
paragraphs stay as they are, even where they score low. If the score is still under the mark, say so.

1. If `verbatim.capped` is true, deal with that first (see Copying).
2. Rewrite the passage with the lowest score in `passages`, if one is far below the rest.
3. Follow `next_actions`, rhythm before vocabulary. If it is empty, compare the draft with the
   exemplars and rewrite what sounds least like them.
4. Replace words in `phrases.unlike_author`, which the person never uses.

Do not insert phrases from `missing_signatures` to raise the score: that is pastiche. A better score is
never a reason to change what the piece says.

**5. Verify, then stop.**

```bash
voice_analyzer -p NAME --tag TAG -a draft.md --verify --json > result.json; echo "exit $?"
```

The draft is done when `passed` is true and `verify.verdict` is `holds`. Verify a failing draft too if
you are stopping there: for it, `holds` means it reliably fails. Do not chase 100.

**6. Report** the score with its pass mark, the verdict, and every one of these that applies:

- it did not pass, or the rounds ran out;
- it passed at under 200 words: that is weak evidence, because other people's short texts often pass too;
- `confidence` is `low`, or `generic_prose` is true (it would suit many writers);
- `background.is_bootstrap` is true: scores are provisional;
- every detail or opinion you added that the person did not give you.

## Is it the profile?

A low score can mean that the profile does not cover this kind of writing. Check that **before you tell
anyone their writing does not sound like them**, and when your own draft stays far below its pass mark.

Score two or three pieces the person really wrote, of the same kind and about the same length, that are
not in the corpus. Ask for them if you have none. One of their own pieces in four fails anyway.

- **Most fail too:** the score says nothing about this piece. Say that, leave the piece as it is, and
  suggest adding writing of this kind to the corpus. Never try another person's profile instead.
- **Most pass:** the low score is about this piece. Tell the person plainly that it does not match their
  usual writing, and which habits differ. That says nothing about who wrote it.
- **There are none to score:** say that you cannot tell which it is.

## Copying

A draft that shares too many 8-word runs with the corpus is capped at 60 (`verbatim.capped`).

- **Editing a piece that is already in the corpus:** those are the person's own sentences, so do not
  rewrite them. Find every archived version with `--ls-corpus` and name each one:
  `-a draft.md --revises SHA --revises SHA`.
- **Anything else:** rewrite the copied sentences. Never use `--revises` to get past the cap.

## Build or update a corpus

```bash
voice_analyzer -p NAME -i ~/writing/essays --recursive --tag essay    # creates NAME if it is new
voice_analyzer -p NAME --stats
```

- Add only writing the person asked you to add and wrote themselves. Never add your own drafts.
- Tag by kind of writing. A score needs 10 documents and 15,000 words; a register needs 8
  documents and 5,000 words. Aim for 20 and 50,000.
- `--stats` lists near-duplicates. Suggest keeping one of each set.
- `--forget` and `--delete` destroy archived writing: ask first. To stop using old writing without
  losing it, use `--rebuild --since YYYY-MM-DD` (undone by `--rebuild --all-dates`). Then check
  `--stats`: a register can drop below what a score needs.

More: [building a profile](examples/ingest-corpus.md), [a worked revision](examples/match-voice-loop.md),
[all flags, the JSON, batch files and book corpora](reference.md).
