//! M0: trains the embedded POS tagger.
//!
//! Run once (or after changing feature templates):
//!
//! ```text
//! cargo run --release -p train-tagger -- --iters 8
//! ```
//!
//! Reports a size/accuracy curve across pruning thresholds and writes the chosen
//! model to assets/tagger.bin.

mod conllu;

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;
use voice_analyzer_core::tagger::features::normalize;
use voice_analyzer_core::tagger::train::{TaggedSentence, Trainer};
use voice_analyzer_core::tagger::Tagger;

/// Tags whose accuracy matters disproportionately for §6.4's feature families.
const CRITICAL_TAGS: &[(&str, &str)] = &[
    ("VBN", "passive voice detection"),
    ("VBD", "past tense (vs VBN)"),
    ("MD", "modal density"),
    ("JJR", "comparatives"),
    ("JJS", "superlatives"),
    ("RB", "adverb rate"),
    ("RBR", "comparative adverbs"),
    ("IN", "preposition/subordinator"),
    ("VBG", "gerunds/participles"),
];

struct Args {
    data: PathBuf,
    out: PathBuf,
    iters: usize,
    seed: u64,
    prune: Option<f32>,
}

fn parse_args() -> Args {
    let mut a = Args {
        data: PathBuf::from("data/treebanks"),
        out: PathBuf::from("assets/tagger.bin"),
        iters: 8,
        seed: 20_260_827,
        prune: None,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let next = argv.get(i + 1).cloned().unwrap_or_default();
        match argv[i].as_str() {
            "--data" => {
                a.data = PathBuf::from(&next);
                i += 1;
            }
            "--out" => {
                a.out = PathBuf::from(&next);
                i += 1;
            }
            "--iters" => {
                a.iters = next.parse().unwrap_or(a.iters);
                i += 1;
            }
            "--seed" => {
                a.seed = next.parse().unwrap_or(a.seed);
                i += 1;
            }
            "--prune" => {
                a.prune = next.parse().ok();
                i += 1;
            }
            other => eprintln!("warning: ignoring unknown argument {other}"),
        }
        i += 1;
    }
    a
}

fn split_paths(root: &Path, split: &str) -> Vec<PathBuf> {
    vec![
        root.join("ewt").join(format!("en_ewt-ud-{split}.conllu")),
        root.join("gum").join(format!("en_gum-ud-{split}.conllu")),
    ]
}

struct Eval {
    correct: u64,
    total: u64,
    oov_correct: u64,
    oov_total: u64,
    per_tag: HashMap<String, (u64, u64)>,
    tokens_per_sec: f64,
}

impl Eval {
    fn accuracy(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.correct as f64 / self.total as f64 * 100.0
        }
    }
    fn oov_accuracy(&self) -> f64 {
        if self.oov_total == 0 {
            0.0
        } else {
            self.oov_correct as f64 / self.oov_total as f64 * 100.0
        }
    }
}

fn evaluate(tagger: &Tagger, sents: &[conllu::RawSentence], vocab: &HashSet<String>) -> Eval {
    let mut scratch = tagger.scratch();
    let mut out = Vec::new();
    let mut ev = Eval {
        correct: 0,
        total: 0,
        oov_correct: 0,
        oov_total: 0,
        per_tag: HashMap::new(),
        tokens_per_sec: 0.0,
    };
    let start = Instant::now();
    for s in sents {
        let words: Vec<&str> = s.words.iter().map(String::as_str).collect();
        tagger.tag_with(&words, &mut scratch, &mut out);
        for (k, gold) in s.tags.iter().enumerate() {
            let predicted = tagger.tag_name(out[k]);
            let ok = predicted == gold.as_str();
            ev.correct += ok as u64;
            ev.total += 1;
            let e = ev.per_tag.entry(gold.clone()).or_insert((0, 0));
            e.0 += ok as u64;
            e.1 += 1;
            if !vocab.contains(normalize(&s.words[k]).as_ref()) {
                ev.oov_correct += ok as u64;
                ev.oov_total += 1;
            }
        }
    }
    let secs = start.elapsed().as_secs_f64();
    ev.tokens_per_sec = if secs > 0.0 { ev.total as f64 / secs } else { 0.0 };
    ev
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args();

    eprintln!("reading treebanks from {}", args.data.display());
    let train_raw = conllu::read_many(&split_paths(&args.data, "train"))?;
    let dev_raw = conllu::read_many(&split_paths(&args.data, "dev"))?;
    let test_raw = conllu::read_many(&split_paths(&args.data, "test"))?;
    if train_raw.is_empty() {
        return Err("no training sentences found — check --data".into());
    }

    let ntok = |s: &[conllu::RawSentence]| s.iter().map(|x| x.words.len()).sum::<usize>();
    eprintln!(
        "  train {} sents / {} tokens\n  dev   {} sents / {} tokens\n  test  {} sents / {} tokens",
        train_raw.len(),
        ntok(&train_raw),
        dev_raw.len(),
        ntok(&dev_raw),
        test_raw.len(),
        ntok(&test_raw)
    );

    // Intern tags in sorted order so tag ids are a stable function of the corpus.
    let mut tagset: Vec<String> = train_raw
        .iter()
        .flat_map(|s| s.tags.iter().cloned())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    tagset.sort();
    let mut trainer = Trainer::new();
    for t in &tagset {
        trainer.intern_tag(t);
    }
    eprintln!("  {} distinct PTB tags", tagset.len());

    let tag_id: HashMap<&str, u16> = tagset
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i as u16))
        .collect();
    let train: Vec<TaggedSentence> = train_raw
        .iter()
        .map(|s| TaggedSentence {
            words: s.words.clone(),
            tags: s.tags.iter().map(|t| tag_id[t.as_str()]).collect(),
        })
        .collect();

    let vocab: HashSet<String> = train_raw
        .iter()
        .flat_map(|s| s.words.iter())
        .map(|w| normalize(w).into_owned())
        .collect();

    trainer.build_tagdict(&train, 20, 0.97);
    eprintln!("  tagdict: {} unambiguous words", trainer.tagdict_len());

    let mut order: Vec<usize> = (0..train.len()).collect();
    for epoch in 0..args.iters {
        let mut rng = ChaCha8Rng::seed_from_u64(args.seed ^ epoch as u64);
        order.shuffle(&mut rng);
        let t0 = Instant::now();
        let (c, n) = trainer.train_epoch(&train, &order);
        eprintln!(
            "  epoch {}/{}: train acc {:.2}%  ({} features, {:.1}s)",
            epoch + 1,
            args.iters,
            c as f64 / n as f64 * 100.0,
            trainer.n_features(),
            t0.elapsed().as_secs_f64()
        );
    }

    trainer.average();

    // Size/accuracy curve. Most averaged weights are near zero; the question is
    // how many can be dropped before dev accuracy moves.
    let thresholds: Vec<f32> = match args.prune {
        Some(p) => vec![p],
        None => vec![0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
    };
    println!("\nprune   size(MB)  features   dev acc   dev OOV acc");
    let mut results = Vec::new();
    for &p in &thresholds {
        let bytes = trainer.export(p);
        let tagger = Tagger::load(&bytes)?;
        let ev = evaluate(&tagger, &dev_raw, &vocab);
        println!(
            "{:<7} {:>8.2} {:>9} {:>8.2}% {:>10.2}%",
            p,
            bytes.len() as f64 / 1e6,
            tagger.n_features(),
            ev.accuracy(),
            ev.oov_accuracy()
        );
        results.push((p, bytes.len(), ev.accuracy()));
    }

    // Pick the smallest model within 0.1 points of the best dev accuracy: below
    // that margin the difference is noise, and size is a real constraint (§13.5).
    let best_acc = results.iter().fold(0.0f64, |a, r| a.max(r.2));
    let chosen = results
        .iter()
        .filter(|r| r.2 >= best_acc - 0.1)
        .min_by_key(|r| r.1)
        .copied()
        .unwrap_or(results[0]);
    eprintln!(
        "\nchosen prune={} ({:.2} MB, dev {:.2}%, best dev {:.2}%)",
        chosen.0,
        chosen.1 as f64 / 1e6,
        chosen.2,
        best_acc
    );

    let bytes = trainer.export(chosen.0);
    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.out, &bytes)?;
    eprintln!("wrote {} ({} bytes)", args.out.display(), bytes.len());

    let tagger = Tagger::load(&bytes)?;
    let ev = evaluate(&tagger, &test_raw, &vocab);
    println!("\n=== held-out test set ===");
    println!("overall accuracy : {:.2}%", ev.accuracy());
    println!(
        "unknown-word acc : {:.2}%  ({} of {} tokens were OOV)",
        ev.oov_accuracy(),
        ev.oov_total,
        ev.total
    );
    println!("throughput       : {:.0} tokens/sec", ev.tokens_per_sec);

    println!("\n=== tags §6.4 depends on ===");
    for (tag, why) in CRITICAL_TAGS {
        if let Some((c, n)) = ev.per_tag.get(*tag) {
            println!(
                "{:<5} {:>7.2}%  n={:<6}  {}",
                tag,
                *c as f64 / *n as f64 * 100.0,
                n,
                why
            );
        }
    }

    let mut worst: Vec<(&String, &(u64, u64))> =
        ev.per_tag.iter().filter(|(_, (_, n))| *n >= 50).collect();
    worst.sort_by(|a, b| {
        let fa = a.1 .0 as f64 / a.1 .1 as f64;
        let fb = b.1 .0 as f64 / b.1 .1 as f64;
        fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal)
    });
    println!("\n=== weakest tags (n >= 50) ===");
    for (tag, (c, n)) in worst.iter().take(8) {
        println!("{:<5} {:>7.2}%  n={}", tag, *c as f64 / *n as f64 * 100.0, n);
    }

    Ok(())
}
