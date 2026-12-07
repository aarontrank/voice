//! §14's statistical validation: can the tool tell six distinct authors apart,
//! at every draft length, on books it has not seen?
//!
//! Each author is trained on one book and tested on a different one. Training
//! and testing on the same book would leak topic, character names and setting,
//! and would measure subject-matter recognition rather than voice.
//!
//! Caveat worth stating: these are pre-1929 novels, chosen because they are
//! unambiguously distinct voices in the public domain. They are not the register
//! this tool is built for, and the absolute numbers will differ on contemporary
//! prose. Exits 1 when a figure is outside its floor.
//!
//!   cargo run --release -p validate -- data/validation [background-texts]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use voice_analyzer_core::background::{self, Background};
use voice_analyzer_core::calibrate::windows::{spread, LENGTHS};
use voice_analyzer_core::calibrate::{self, Calibration};
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::{ingest, normalize, profile, score, store, tagger};

const DOC_WORDS: usize = 2000;
const TRAINING_DOCS: usize = 30;
const TESTS_PER_LENGTH: usize = 12;

/// Per length: lowest acceptable AUC, lowest share of the author's own text that
/// passes, highest share of other people's that does. Set a little outside the
/// figures measured with the shipped background, and checked only with it.
const FLOORS: [(f64, f64, f64); 5] = [
    (0.72, 0.42, 0.28),
    (0.70, 0.33, 0.24),
    (0.76, 0.36, 0.12),
    (0.78, 0.26, 0.10),
    (0.80, 0.33, 0.08),
];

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

/// Cuts a text on paragraph boundaries into pieces of at least `words` words.
fn pieces(text: &str, words: usize) -> Vec<String> {
    let mut out = Vec::new();
    let (mut piece, mut n) = (String::new(), 0);
    for para in text.replace("\r\n", "\n").split("\n\n") {
        n += para.split_whitespace().count();
        piece.push_str(para);
        piece.push_str("\n\n");
        if n >= words {
            out.push(std::mem::take(&mut piece));
            n = 0;
        }
    }
    out
}

/// `want` of `xs`, evenly spaced.
fn sample(xs: Vec<String>, want: usize) -> Vec<String> {
    let take = spread(&vec![1; xs.len()], want);
    let picked = xs.into_iter().zip(take).filter(|(_, t)| *t > 0);
    picked.map(|(x, _)| x).collect()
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

fn train(root: &Path, author: &str, docs: &[String], bg: &Background) -> (profile::Profile, Calibration) {
    let dir = root.join(author);
    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).expect("temp dir");
    for (i, d) in docs.iter().enumerate() {
        std::fs::write(corpus.join(format!("d{i:03}.txt")), d).expect("write document");
    }
    let st = store::Store::open(Some(dir.join("store"))).expect("store");
    let ps = st.create_profile("a").expect("profile");
    let opts = ingest::IngestOptions {
        recursive: true,
        ..Default::default()
    };
    ingest::ingest(&ps, &tagger::embedded(), &[corpus], &opts).expect("ingest");
    let p = profile::rebuild(&ps, &Filter::default()).expect("profile statistics");
    let cal = calibrate::recalibrate(&ps, &Filter::default(), bg, calibrate::DEFAULT_SEED);
    (p, cal.expect("calibration").main)
}

/// A background from a directory of texts, to measure how much the choice of
/// reference writing matters (D4): the shipped one is modern web text.
fn background_from(dir: &str) -> Background {
    let texts: Vec<String> = std::fs::read_dir(dir)
        .expect("background dir")
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .flat_map(|t| pieces(&strip_boilerplate(&t), DOC_WORDS))
        .collect();
    let tg = tagger::embedded();
    let windows = background::windows_from_texts(&texts, &tg);
    let built = background::vectors_from_texts(texts, &tg);
    let stats = background::build(dir, 0, built.words, &built.vectors);
    Background::new(stats, built.vectors, windows, Default::default(), false)
}

/// One author's figures at one length: AUC, own pass rate, others' pass rate.
fn measure(
    p: &profile::Profile,
    cal: &Calibration,
    bg: &Background,
    own: &[String],
    others: &[&String],
) -> [f64; 3] {
    let tg = tagger::embedded();
    let run = |text: &String| {
        let r = score::score_document(
            text, &normalize::Options::default(), &p.stats(), bg, Some(cal), &tg, 0,
            score::DEFAULT_CHUNK_WORDS, None, calibrate::DEFAULT_SEED, None,
        );
        (r.score.expect("a score") as f64, r.passed == Some(true))
    };
    let own: Vec<_> = own.iter().map(run).collect();
    let others: Vec<_> = others.iter().map(|t| run(t)).collect();
    let scores = |xs: &[(f64, bool)]| xs.iter().map(|x| x.0).collect::<Vec<_>>();
    let passing = |xs: &[(f64, bool)]| xs.iter().filter(|x| x.1).count() as f64 / xs.len() as f64;
    [auc(&scores(&own), &scores(&others)), passing(&own), passing(&others)]
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = PathBuf::from(args.first().cloned().unwrap_or("data/validation".into()));
    let bg = match args.get(1) {
        Some(dir) => background_from(dir),
        None => Background::bootstrap().expect("background"),
    };
    println!("background: {} ({} documents)", bg.stats.source, bg.stats.docs);

    let mut works: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&data)
        .expect("validation corpus directory")
        .flatten()
        .map(|e| e.path())
        .collect();
    files.sort();
    for f in files {
        let name = f.file_name().unwrap_or_default().to_string_lossy().to_string();
        if let (Some((author, _)), Ok(raw)) = (name.split_once("__"), std::fs::read_to_string(&f)) {
            works.entry(author.into()).or_default().push(strip_boilerplate(&raw));
        }
    }
    works.retain(|_, w| w.len() >= 2);
    for w in works.values_mut() {
        w.sort_by_key(|text| std::cmp::Reverse(text.len()));
    }

    let root = std::env::temp_dir().join(format!("voice_analyzer-validate-{}", std::process::id()));
    // Trained on the longer work; tested on passages of everyone's next one.
    let tests: Vec<BTreeMap<&String, Vec<String>>> = LENGTHS
        .iter()
        .map(|length| {
            let cut = |w: &Vec<String>| sample(pieces(&w[1], *length), TESTS_PER_LENGTH);
            works.iter().map(|(author, w)| (author, cut(w))).collect()
        })
        .collect();
    let rows: Vec<(&String, Vec<[f64; 3]>)> = std::thread::scope(|scope| {
        let running: Vec<_> = works
            .iter()
            .map(|(author, w)| {
                let (root, bg, tests) = (&root, &bg, &tests);
                scope.spawn(move || {
                    let docs = sample(pieces(&w[0], DOC_WORDS), TRAINING_DOCS);
                    let (p, cal) = train(root, author, &docs, bg);
                    let at_length = |t: &BTreeMap<&String, Vec<String>>| {
                        let others = t.iter().filter(|(a, _)| **a != author);
                        let others: Vec<&String> = others.flat_map(|(_, xs)| xs).collect();
                        measure(&p, &cal, bg, &t[author], &others)
                    };
                    (author, tests.iter().map(at_length).collect())
                })
            })
            .collect();
        running.into_iter().map(|t| t.join().expect("author")).collect()
    });
    let _ = std::fs::remove_dir_all(&root);

    println!("\nAUC / own text passing / others' text passing, on unseen books");
    print!("{:<10}", "words");
    LENGTHS.iter().for_each(|l| print!("{l:>18}"));
    println!();
    let line = |name: &str, figures: &[[f64; 3]]| {
        print!("{name:<10}");
        figures.iter().for_each(|f| print!("   {:.3}/{:.2}/{:.2}", f[0], f[1], f[2]));
        println!();
    };
    rows.iter().for_each(|(author, figures)| line(author, figures));
    let mean: Vec<[f64; 3]> = (0..LENGTHS.len())
        .map(|l| {
            std::array::from_fn(|k| {
                rows.iter().map(|(_, f)| f[l][k]).sum::<f64>() / rows.len().max(1) as f64
            })
        })
        .collect();
    line("MEAN", &mean);

    let mut ok = !rows.is_empty();
    for ((length, f), (auc, own, others)) in LENGTHS.iter().zip(&mean).zip(FLOORS) {
        let inside = f[0] >= auc && f[1] >= own && f[2] <= others;
        if bg.is_bootstrap && !inside {
            println!("{length} words is outside its floor: AUC {auc}, own {own}, others {others}");
            ok = false;
        }
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
