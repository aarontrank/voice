//! What a score, a pass mark and a deviation have to mean at any draft length.
#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]

use std::path::PathBuf;
use voice_analyzer_core::background::{Background, Windows};
use voice_analyzer_core::calibrate::{self, Calibration, CalibrationSet};
use voice_analyzer_core::rng::SplitMix64;
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::{ingest, normalize, profile, score, store, tagger};

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A made-up writer: slot fillers plus how many clauses a sentence runs to.
struct Writer {
    subject: &'static [&'static str],
    verb: &'static [&'static str],
    object: &'static [&'static str],
    link: &'static [&'static str],
    max_clauses: usize,
    sentences_per_paragraph: usize,
}

const PLAIN: Writer = Writer {
    subject: &[
        "I", "we", "my brother", "the dog", "she", "nobody", "the old man", "you", "they",
        "the kid next door", "it", "somebody",
    ],
    verb: &[
        "took", "wanted", "didn't like", "lost", "fixed", "never saw", "kept", "hated",
        "couldn't find", "broke", "got", "left",
    ],
    object: &[
        "the boat", "a cup of tea", "my good hat", "that whole mess", "the back door",
        "what was left of it", "two dollars", "the long way home", "his knife", "the radio",
        "all of our bread", "a bad cold",
    ],
    link: &[", and", ", but", " because", ", so", " when", " and then"],
    max_clauses: 3,
    sentences_per_paragraph: 5,
};

const OFFICIAL: Writer = Writer {
    subject: &[
        "the committee", "this assessment", "the relevant department", "an independent review",
        "the implementation of these standards", "the organisation", "each participating agency",
        "the allocation of responsibility",
    ],
    verb: &[
        "requires", "has demonstrated", "necessitates", "will facilitate", "was informed by",
        "is considered to represent", "provides", "has been established through",
    ],
    object: &[
        "appropriate consideration of the documentation",
        "a measurable improvement in the quality of subsequent deliverables",
        "the standardisation of operational procedures",
        "consultation with external stakeholders",
        "the application of the approved methodology",
        "comprehensive instruction in administrative requirements",
    ],
    link: &[
        ", which", "; moreover,", " in accordance with the principle that", ", particularly where",
    ],
    max_clauses: 4,
    sentences_per_paragraph: 4,
};

fn write(w: &Writer, seed: u64, words: usize) -> String {
    let mut r = SplitMix64::new(seed);
    let mut pick = |xs: &'static [&'static str]| xs[r.below(xs.len())];
    let mut out = String::new();
    let (mut n, mut sentences) = (0, 0);
    let mut turn = SplitMix64::new(seed ^ 0xA5A5);
    while n < words {
        let mut s = String::new();
        for c in 0..1 + turn.below(w.max_clauses) {
            if c > 0 {
                s.push_str(pick(w.link));
                s.push(' ');
            }
            s.push_str(&format!("{} {} {}", pick(w.subject), pick(w.verb), pick(w.object)));
        }
        let mut chars = s.chars();
        let first = chars.next().unwrap().to_uppercase().to_string();
        s = first + chars.as_str() + ".";
        n += s.split_whitespace().count();
        sentences += 1;
        out.push_str(&s);
        out.push_str(if sentences % w.sentences_per_paragraph == 0 {
            "\n\n"
        } else {
            " "
        });
    }
    out
}

fn no_heading(_: usize) -> String {
    String::new()
}

struct Subject {
    dir: Temp,
    bg: Background,
    profile: profile::Profile,
    cal: CalibrationSet,
}

fn subject(label: &str, docs: usize, words: usize, head: fn(usize) -> String) -> Subject {
    let dir = std::env::temp_dir().join(format!("va1-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    for i in 0..docs {
        let text = head(i) + &write(&PLAIN, i as u64, words);
        std::fs::write(corpus.join(format!("d{i:03}.md")), text).unwrap();
    }
    let st = store::Store::open(Some(dir.join("store"))).unwrap();
    let ps = st.create_profile("subject").unwrap();
    let opts = ingest::IngestOptions {
        tags: vec!["letters".into()],
        recursive: true,
        ..Default::default()
    };
    ingest::ingest(&ps, &tagger::embedded(), &[corpus], &opts).unwrap();
    let bg = Background::bootstrap().unwrap();
    let profile = profile::rebuild(&ps, &Filter::default()).unwrap();
    let cal =
        calibrate::recalibrate(&ps, &Filter::default(), &bg, calibrate::DEFAULT_SEED).unwrap();
    Subject {
        dir: Temp(dir),
        bg,
        profile,
        cal,
    }
}

impl Subject {
    fn store(&self) -> store::ProfileStore {
        let st = store::Store::open(Some(self.dir.0.join("store"))).unwrap();
        st.open_profile("subject").unwrap()
    }
    fn score_with(&self, text: &str, cal: &Calibration) -> score::Scored {
        score::score_document(
            text,
            &normalize::Options::default(),
            &self.profile.stats(),
            &self.bg,
            Some(cal),
            &tagger::embedded(),
            usize::MAX,
            score::DEFAULT_CHUNK_WORDS,
            None,
            calibrate::DEFAULT_SEED,
            None,
        )
    }
    fn score(&self, text: &str) -> score::Scored {
        self.score_with(text, &self.cal.main)
    }
}

#[test]
fn markup_or_one_rare_word_does_not_move_a_foreign_draft() {
    let s = subject("rare", 14, 1500, |i| {
        format!("# Letter {i}\n\nThence we went. ")
    });
    let draft = write(&OFFICIAL, 900, 300);
    let plain = s.score(&draft).style_score.unwrap() as i32;
    for (what, text) in [
        ("a heading", format!("# Title\n\n{draft}")),
        ("one 'thence'", format!("{draft}\n\nThence it was reported.")),
    ] {
        let moved = s.score(&text).style_score.unwrap() as i32;
        assert!(
            (moved - plain).abs() <= 5,
            "{what} moved a foreign draft from {plain} to {moved}"
        );
    }
}

/// The corpus is long documents and the drafts are not, which is the ordinary case.
#[test]
fn unseen_own_writing_passes_and_foreign_writing_fails_at_every_length() {
    let s = subject("lengths", 14, 4000, no_heading);
    for words in [100, 200, 400, 800, 1600] {
        let passing = |w: &Writer| {
            (0..20)
                .filter(|i| s.score(&write(w, 5000 + i, words)).passed.unwrap())
                .count()
        };
        let (own, foreign) = (passing(&PLAIN), passing(&OFFICIAL));
        assert!(own >= 11, "{own} of 20 unseen own drafts passed at {words} words");
        assert_eq!(foreign, 0, "foreign drafts passed at {words} words");
    }
}

#[test]
fn own_writing_is_not_reported_as_full_of_deviations() {
    let s = subject("noise", 14, 4000, no_heading);
    for words in [100, 400] {
        let (mut flagged, mut all) = (0, 0);
        for i in 0..20 {
            let d = s.score(&write(&PLAIN, 7000 + i, words)).distances.top_deviations;
            flagged += d.iter().filter(|x| x.z.abs() > 2.0).count();
            all += d.len();
        }
        let share = flagged as f64 / all as f64;
        assert!(share <= 0.10, "{share:.3} of features flagged at {words} words");
    }
}

#[test]
fn passage_positions_are_exact() {
    let s = subject("positions", 14, 1500, no_heading);
    let text = write(&PLAIN, 8000, 1500);
    let d = voice_analyzer_core::doc::Doc::from_raw(
        &text,
        &normalize::Options::default(),
        &tagger::embedded(),
    );
    let before = |i: usize| d.sentences[..i].iter().map(|x| x.words as u64).sum::<u64>();
    let expected: Vec<(u64, u64)> = d
        .windows(score::DEFAULT_CHUNK_WORDS)
        .into_iter()
        .map(|(a, b)| (before(a), before(b)))
        .collect();
    let got: Vec<(u64, u64)> = s
        .score(&text)
        .chunks
        .iter()
        .map(|c| (c.start_word, c.end_word))
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn a_corpus_under_the_floor_gets_no_score() {
    // 9 documents of 2,000 words, then 12 documents of 1,000: each misses one floor.
    for (label, docs, words) in [("few-docs", 9, 2000), ("few-words", 12, 1000)] {
        let s = subject(label, docs, words, no_heading);
        assert!(!s.cal.main.usable, "{label} was usable");
        assert!(
            s.cal.main.notes.iter().any(|n| n.contains("10 documents")),
            "{:?}",
            s.cal.main.notes
        );
        let r = s.score(&write(&PLAIN, 1, 300));
        assert_eq!((r.score, r.passed), (None, None));
        assert!(s.cal.registers["letters"].usable, "{label}: 8 documents and 5,000 words suffice");
    }
    let small = subject("small-register", 12, 350, no_heading);
    let register = &small.cal.registers["letters"];
    assert!(!register.usable);
    assert!(register.notes.iter().any(|n| n.contains("8 documents")));
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let s = subject("threads", 12, 1500, no_heading);
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            calibrate::recalibrate(&s.store(), &Filter::default(), &s.bg, calibrate::DEFAULT_SEED).unwrap()
        })
    };
    let json = |c: &CalibrationSet| serde_json::to_string(c).unwrap();
    assert_eq!(json(&run(1)), json(&run(7)));
}

#[test]
fn every_profile_is_scored_with_the_same_family_weights() {
    let s = subject("weights", 22, 800, no_heading);
    for f in s.score(&write(&PLAIN, 1, 300)).distances.families {
        let family = voice_analyzer_core::features::Family::INTERPRETABLE
            .iter()
            .find(|x| x.as_str() == f.family);
        if let Some(family) = family {
            assert_eq!(f.weight, score::family_weight(*family), "{}", f.family);
        }
    }
}

#[test]
fn a_length_with_too_little_other_writing_borrows_the_nearest_fit() {
    let mut s = subject("borrow", 12, 1500, no_heading);
    for m in s.bg.windows.meta.iter_mut().filter(|m| m.length == 100) {
        m.length = 99;
    }
    let cal =
        calibrate::recalibrate(&s.store(), &Filter::default(), &s.bg, calibrate::DEFAULT_SEED)
            .unwrap()
            .main;
    assert_eq!((cal.by_length[0].words, cal.by_length[0].fitted_at), (100, 200));
    assert_eq!((cal.by_length[1].words, cal.by_length[1].fitted_at), (200, 200));
    assert_ne!(cal.by_length[0].pass, cal.by_length[1].pass, "the pass mark is its own");
}

#[test]
fn a_background_without_passages_is_used_whole_and_says_so() {
    let mut s = subject("whole", 12, 1500, no_heading);
    s.bg.windows = Windows::empty();
    s.cal = calibrate::recalibrate(
        &s.store(),
        &Filter::default(),
        &s.bg,
        calibrate::DEFAULT_SEED,
    )
    .unwrap();
    assert_eq!(s.cal.main.n_impostor, 200);
    assert!(!s.score(&write(&OFFICIAL, 3, 400)).passed.unwrap());
    assert!(s.bg.adequacy().iter().any(|n| n.contains("cut to length")));
}

#[test]
fn a_calibration_from_before_lengths_is_readable_but_not_used() {
    let s = subject("old-file", 12, 1500, no_heading);
    let path = calibrate::path(&s.store());
    let mut json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let main = json["main"].as_object_mut().unwrap();
    main.remove("by_length");
    main.insert("weights".into(), serde_json::json!([-3.0, 1.0, 5.0]));
    main.insert("family_weights".into(), vec![0.1; 9].into());
    json["input_fingerprint"] = "from an earlier version".into();
    std::fs::write(&path, json.to_string()).unwrap();

    let old = calibrate::load(&s.store()).unwrap().unwrap();
    assert!(old.main.usable);
    assert_eq!(s.score_with("Nobody saw it.", &old.main).score, None);
    let err = calibrate::load_fresh(&s.store(), &s.bg).unwrap_err();
    assert!(err.to_string().contains("--rebuild"), "{err}");
}

#[test]
fn a_calibration_goes_stale_with_its_works_but_not_with_a_reinstall() {
    let mut s = subject("regroup", 10, 300, no_heading);
    let ps = s.store();
    // The installer regenerates the same background under a new date.
    s.bg.stats.built_at = "2031-01-01".into();
    assert!(calibrate::load_fresh(&ps, &s.bg).is_ok());
    let sha = ps.manifest.list(&Filter::default()).unwrap()[0].sha.clone();
    ps.manifest.set_meta(&format!("group:{sha}"), "a novel").unwrap();
    assert!(calibrate::load_fresh(&ps, &s.bg).is_err());
}
