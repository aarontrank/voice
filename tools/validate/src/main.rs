//! §14's statistical validation, and the D7 weight-fitting experiment.
//!
//! Everything until now has been tested against synthetic corpora, which can
//! only show that the machinery runs. This measures whether it *works*: can the
//! tool tell six genuinely distinct authors apart?
//!
//! Each author is trained on one book and tested on a different one. Training
//! and testing on the same book would leak topic, character names and setting,
//! and would measure subject-matter recognition rather than voice.
//!
//! Caveat worth stating: these are pre-1929 novels, chosen because they are
//! unambiguously distinct voices in the public domain. They are not the register
//! this tool is built for, and the absolute numbers will differ on contemporary
//! prose. What transfers is the comparison — fixed weights against fitted ones.
//!
//!   cargo run --release -p validate -- data/validation

use std::collections::BTreeMap;
use std::path::PathBuf;
use voice_analyzer_core::calibrate::{self, CalibrationInput};
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::store::vectors::Vectors;
use voice_analyzer_core::{background, features, ingest, normalize, profile, score, store, tagger};

const DOC_WORDS: usize = 2000;

/// Gutenberg wraps each text in a licence header and footer that would
/// otherwise be ingested as the author's prose.
fn strip_boilerplate(t: &str) -> String {
    let start = t
        .find("*** START OF")
        .and_then(|i| t[i..].find('\n').map(|j| i + j + 1))
        .unwrap_or(0);
    let end = t.find("*** END OF").unwrap_or(t.len());
    t[start.min(end)..end].to_string()
}

fn chunk(text: &str, words_per: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    words
        .chunks(words_per)
        .filter(|c| c.len() > words_per / 2)
        .map(|c| c.join(" "))
        .collect()
}

fn auc(pos: &[f64], neg: &[f64]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for p in pos {
        for n in neg {
            wins += if p > n {
                1.0
            } else if (p - n).abs() < f64::EPSILON {
                0.5
            } else {
                0.0
            };
        }
    }
    wins / (pos.len() * neg.len()) as f64
}

const FAMILIES: [&str; 9] = [
    "rhythm", "function_words", "punctuation", "char_grams", "syntax", "discourse",
    "pos_grams", "lexical", "structure",
];

fn default_weights() -> [f64; 9] {
    [0.18, 0.16, 0.13, 0.12, 0.12, 0.11, 0.08, 0.08, 0.02]
}

/// Recombines per-family deviations under a given weighting.
fn weighted(fams: &BTreeMap<String, f64>, w: &[f64; 9]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, name) in FAMILIES.iter().enumerate() {
        if let Some(d) = fams.get(*name) {
            num += d * w[i];
            den += w[i];
        }
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// Coordinate ascent on the family weights, maximizing separation on the
/// *training* set only. Fitting on the test set would answer a different and
/// much easier question.
fn fit_weights(pos: &[BTreeMap<String, f64>], neg: &[BTreeMap<String, f64>]) -> [f64; 9] {
    let mut w = default_weights();
    let score_of = |w: &[f64; 9]| {
        let p: Vec<f64> = pos.iter().map(|f| -weighted(f, w)).collect();
        let n: Vec<f64> = neg.iter().map(|f| -weighted(f, w)).collect();
        auc(&p, &n)
    };
    let mut best = score_of(&w);
    for _ in 0..6 {
        let mut improved = false;
        for i in 0..9 {
            for mult in [0.5f64, 0.75, 1.5, 2.0] {
                let mut cand = w;
                cand[i] = (w[i] * mult).clamp(0.005, 0.6);
                let total: f64 = cand.iter().sum();
                for x in cand.iter_mut() {
                    *x /= total;
                }
                let s = score_of(&cand);
                if s > best + 1e-6 {
                    best = s;
                    w = cand;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    w
}

struct Trained {
    profile: profile::Profile,
    cal: calibrate::Calibration,
    _dir: PathBuf,
}

fn train(root: &PathBuf, author: &str, docs: &[String], bg: &background::Background) -> Option<Trained> {
    let dir = root.join(format!("train-{author}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("corpus")).ok()?;
    for (i, d) in docs.iter().enumerate() {
        std::fs::write(dir.join("corpus").join(format!("d{i:03}.txt")), d).ok()?;
    }
    let st = store::Store::open(Some(dir.join("store"))).ok()?;
    let ps = st.create_profile("a").ok()?;
    let tg = tagger::embedded();
    ingest::ingest(&ps, &tg, &[dir.join("corpus")], &ingest::IngestOptions {
        recursive: true,
        ..Default::default()
    })
    .ok()?;
    let p = profile::rebuild(&ps, &Filter::default()).ok()?;
    let manifest = ps.manifest.list(&Filter::default()).ok()?;
    let vectors =
        Vectors::load(&ps.vectors_path(), features::schema_version(), features::N_FEATURES).ok()?;
    let cal = calibrate::calibrate(&CalibrationInput {
        docs: &manifest,
        vectors: &vectors,
        background: bg,
        seed: calibrate::DEFAULT_SEED,
    });
    Some(Trained {
        profile: p,
        cal,
        _dir: dir,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = PathBuf::from(args.first().cloned().unwrap_or("data/validation".into()));
    let root = std::env::temp_dir().join("voice_analyzer-validate");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("temp dir");

    // author -> [work -> documents]
    let mut works: BTreeMap<String, Vec<(String, Vec<String>)>> = BTreeMap::new();
    let entries = std::fs::read_dir(&data).expect("validation corpus directory");
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some((author, rest)) = name.split_once("__") else {
            continue;
        };
        let title = rest.trim_end_matches(".txt").to_string();
        let Ok(raw) = std::fs::read_to_string(e.path()) else {
            continue;
        };
        let docs = chunk(&strip_boilerplate(&raw), DOC_WORDS);
        works.entry(author.to_string()).or_default().push((title, docs));
    }
    works.retain(|_, w| w.len() >= 2);
    println!("{} authors with 2+ works\n", works.len());

    // Optional second argument: a directory of texts to build a period-matched
    // background from. This tests D4 directly — the claim that background
    // quality is a ceiling on score quality. The shipped bootstrap is modern web
    // text; measuring 19th-century novels against it is exactly the mismatch D4
    // warns about, so the same experiment run both ways puts a number on it.
    let bg = match args.get(1) {
        Some(dir) => {
            print!("building a period-matched background from {dir}... ");
            let texts: Vec<String> = std::fs::read_dir(dir)
                .expect("background dir")
                .flatten()
                .filter_map(|e| std::fs::read_to_string(e.path()).ok())
                .flat_map(|t| chunk(&strip_boilerplate(&t), DOC_WORDS))
                .collect();
            let tg0 = tagger::embedded();
            let built = background::vectors_from_texts(texts, &tg0);
            let mut stats = background::build(
                "period-matched validation background",
                built.vectors.rows(),
                built.words,
                &built.vectors,
            );
            let mut common: Vec<(String, u32)> = built
                .phrases
                .iter()
                .filter(|(p, c)| **c >= 20 && p.split(' ').count() <= 2)
                .map(|(p, c)| (p.clone(), *c))
                .collect();
            common.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            common.truncate(1500);
            stats.common = common;
            let phrases = voice_analyzer_core::phrases::PhraseTable::build(
                &built.phrases, built.phrase_total, built.docs, 3, 60_000,
            );
            println!("{} documents, {} words", stats.docs, stats.words);
            background::Background { stats, impostors: built.vectors, phrases, is_bootstrap: false }
        }
        None => background::Background::bootstrap().expect("background"),
    };
    println!(
        "background: {} ({} docs)\n",
        if bg.is_bootstrap { "shipped bootstrap (modern web text)" } else { "period-matched" },
        bg.stats.docs
    );
    let tg = tagger::embedded();
    let opts = normalize::Options::default();

    // Train each author on their first work; hold the second back entirely.
    let mut trained: BTreeMap<String, Trained> = BTreeMap::new();
    for (author, w) in &works {
        let train_docs: Vec<String> = w[0].1.iter().take(30).cloned().collect();
        print!("training {author:<10} on {:<14} ({} docs)... ", w[0].0, train_docs.len());
        match train(&root, author, &train_docs, &bg) {
            Some(t) => {
                println!("AUC(cal) {:.3}, pass mark {}", t.cal.auc, t.cal.recommended_threshold);
                trained.insert(author.clone(), t);
            }
            None => println!("FAILED"),
        }
    }

    // Test set: every author's *second* work.
    let mut test: Vec<(String, String)> = Vec::new();
    for (author, w) in &works {
        for d in w[1].1.iter().take(20) {
            test.push((author.clone(), d.clone()));
        }
    }
    println!("\n{} held-out test documents from unseen works\n", test.len());

    println!("{:<10} {:>8} {:>10} {:>10} {:>12}", "AUTHOR", "AUC", "own mean", "other mean", "separation");
    let mut pooled_pos = Vec::new();
    let mut pooled_neg = Vec::new();
    let mut fit_rows: Vec<(String, f64, f64)> = Vec::new();

    for (author, t) in &trained {
        let stats = t.profile.stats();
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        let mut pos_f = Vec::new();
        let mut neg_f = Vec::new();

        for (owner, text) in &test {
            let r = score::score_document(
                text, &opts, &stats, &bg, Some(&t.cal), &tg, 0,
                score::DEFAULT_CHUNK_WORDS, None, calibrate::DEFAULT_SEED, None,
            );
            let s = r.score.unwrap_or(0) as f64;
            let fams: BTreeMap<String, f64> = r
                .distances
                .families
                .iter()
                .map(|f| (f.family.clone(), f.deviation))
                .collect();
            if owner == author {
                pos.push(s);
                pos_f.push(fams);
            } else {
                neg.push(s);
                neg_f.push(fams);
            }
        }

        let a = auc(&pos, &neg);
        let pm = pos.iter().sum::<f64>() / pos.len().max(1) as f64;
        let nm = neg.iter().sum::<f64>() / neg.len().max(1) as f64;
        println!("{author:<10} {a:>8.3} {pm:>10.1} {nm:>10.1} {:>12.1}", pm - nm);
        pooled_pos.extend(pos.iter().copied());
        pooled_neg.extend(neg.iter().copied());

        // D7: does fitting family weights to this author help on held-out data?
        let fixed = default_weights();
        let auc_fixed = {
            let p: Vec<f64> = pos_f.iter().map(|f| -weighted(f, &fixed)).collect();
            let n: Vec<f64> = neg_f.iter().map(|f| -weighted(f, &fixed)).collect();
            auc(&p, &n)
        };
        // Fit on the training corpus only: each training document against the
        // background impostors, never on the held-out books.
        let mut tr_pos = Vec::new();
        let mut tr_neg = Vec::new();
        for d in works[author][0].1.iter().take(30) {
            let r = score::score_document(
                d, &opts, &stats, &bg, Some(&t.cal), &tg, 0,
                score::DEFAULT_CHUNK_WORDS, None, calibrate::DEFAULT_SEED, None,
            );
            tr_pos.push(
                r.distances.families.iter()
                    .map(|f| (f.family.clone(), f.deviation)).collect::<BTreeMap<_, _>>(),
            );
        }
        for r in 0..bg.impostors.rows().min(120) {
            if let Some(v) = bg.impostors.row(r) {
                let d = score::distances(v, &stats, &bg, 0, 0);
                tr_neg.push(
                    d.families.iter()
                        .map(|f| (f.family.clone(), f.deviation)).collect::<BTreeMap<_, _>>(),
                );
            }
        }
        let fitted = fit_weights(&tr_pos, &tr_neg);
        let auc_fitted = {
            let p: Vec<f64> = pos_f.iter().map(|f| -weighted(f, &fitted)).collect();
            let n: Vec<f64> = neg_f.iter().map(|f| -weighted(f, &fitted)).collect();
            auc(&p, &n)
        };
        fit_rows.push((author.clone(), auc_fixed, auc_fitted));
    }

    println!("\npooled AUC over all authors: {:.4}", auc(&pooled_pos, &pooled_neg));
    println!(
        "  own-author mean score {:.1}, other-author mean {:.1}",
        pooled_pos.iter().sum::<f64>() / pooled_pos.len().max(1) as f64,
        pooled_neg.iter().sum::<f64>() / pooled_neg.len().max(1) as f64
    );

    println!("\n=== D7: fixed family weights vs per-profile fitted ===");
    println!("{:<10} {:>12} {:>12} {:>10}", "AUTHOR", "fixed", "fitted", "delta");
    let (mut sf, mut st_) = (0.0, 0.0);
    for (a, f, ft) in &fit_rows {
        println!("{a:<10} {f:>12.4} {ft:>12.4} {:>+10.4}", ft - f);
        sf += f;
        st_ += ft;
    }
    let n = fit_rows.len().max(1) as f64;
    println!("{:<10} {:>12.4} {:>12.4} {:>+10.4}", "MEAN", sf / n, st_ / n, (st_ - sf) / n);
    println!(
        "\nD7 verdict: fitting is worth {:+.4} AUC on held-out work.",
        (st_ - sf) / n
    );

    let _ = std::fs::remove_dir_all(&root);
}
