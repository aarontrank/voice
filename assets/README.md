# Generated assets

This directory is populated by `./install.sh`, or by hand:

```bash
./scripts/fetch-corpora.sh
cargo run --release -p train-tagger -- --iters 10
cargo run --release -p build-background -- data/treebanks assets
```

It produces:

| File | What it is |
|---|---|
| `tagger.bin` | Averaged-perceptron POS tagger weights (~2.8 MB) |
| `background_stats.json` | Per-feature reference mean and standard deviation |
| `background_impostors.bin` | Impostor pool vectors for the §8.3 scorer (~3.1 MB) |
| `background_phrases.bin` | Phrase counts for §6.8 keyness (~0.5 MB) |
| `background_windows.bin`, `.json` | Passages of 100 to 1,600 words cut from the same documents, for pass marks by length (~4.5 MB) |

`./install.sh` trains the tagger only when `tagger.bin` is missing. It rebuilds
the background files every time the treebanks are present, which takes seconds,
so an update to how text is measured never runs against old numbers.

**These are not committed, and that is a licensing decision rather than a size
one.** They are derived from UD English EWT (CC BY-SA 4.0) and GUM
(CC BY-NC-SA 4.0). GUM's NonCommercial clause would attach to anything derived
from it, so the repository ships the code that builds them instead of the
results. What you generate locally is your own use.

They are also reproducible: same treebanks, same seed, same bytes, apart from
the build date in `background_stats.json`.
