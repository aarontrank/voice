//! M4: the calibrated 0-100.
#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]

use std::path::PathBuf;
use voice_analyzer_core::calibrate::{self, CalibrationInput, LeaveOneOut};
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::store::vectors::Vectors;
use voice_analyzer_core::{background, features, ingest, normalize, profile, score, store, tagger};

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const VOICE: &str = "Look. The plan was fine — it was also beside the point, because nobody \
    asked the question that would have killed it. I don't think we were wrong. We were early, \
    which is the same thing with worse timing. Most of the work is deciding what not to build. \
    The rest is typing. Why does that keep happening? Because the incentive points the other \
    way, and everyone knows it. We shipped it. It broke. We fixed it, and then it broke \
    differently, which is progress of a kind. Nobody wants the honest version.";

const FOREIGN: &str = "The implementation of comprehensive documentation standards necessitates \
    careful consideration of the organisational requirements which have been established through \
    consultation with the relevant stakeholders. It is important to note that standardisation \
    of these procedures has been demonstrated to produce measurable improvements in the quality \
    of subsequent deliverables, particularly where the participants have received appropriate \
    instruction in the application of the methodology.";

fn build(label: &str, docs: usize) -> (Temp, store::ProfileStore, profile::Profile) {
    let dir = std::env::temp_dir().join(format!("va-cal-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t = Temp(dir.clone());
    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    for i in 0..docs {
        let body: String = (0..4).map(|k| format!("Entry {i}.{k}. {VOICE}\n\n")).collect();
        std::fs::write(corpus.join(format!("d{i:03}.md")), body).unwrap();
    }
    let st = store::Store::open(Some(dir.join("store"))).unwrap();
    let ps = st.create_profile("subject").unwrap();
    let tg = tagger::embedded();
    ingest::ingest(&ps, &tg, &[corpus], &ingest::IngestOptions {
        recursive: true,
        ..Default::default()
    })
    .unwrap();
    let p = profile::rebuild(&ps, &Filter::default()).unwrap();
    (t, ps, p)
}

fn calibrate_for(ps: &store::ProfileStore) -> calibrate::Calibration {
    let bg = background::Background::bootstrap().unwrap();
    let docs = ps.manifest.list(&Filter::default()).unwrap();
    let vectors = Vectors::load(
        &ps.vectors_path(),
        features::schema_version(),
        features::N_FEATURES,
    )
    .unwrap();
    calibrate::calibrate(&CalibrationInput {
        docs: &docs,
        vectors: &vectors,
        background: &bg,
        seed: calibrate::DEFAULT_SEED,
    })
}

fn score_of(text: &str, p: &profile::Profile, cal: &calibrate::Calibration) -> Option<u8> {
    let bg = background::Background::bootstrap().unwrap();
    let tg = tagger::embedded();
    score::score_document(
        text,
        &normalize::Options::default(),
        &p.stats(),
        &bg,
        Some(cal),
        &tg,
        8,
        score::DEFAULT_CHUNK_WORDS,
        None,
        calibrate::DEFAULT_SEED,
        None,
    )
    .score
}

/// The shortcut that makes §13.4 possible: excluding one document must give
/// exactly what a from-scratch aggregation would, or every genuine calibration
/// point is computed against a subtly different profile than it claims.
#[test]
fn leave_one_out_matches_a_full_recomputation() {
    let (_t, ps, _p) = build("loo", 12);
    let docs = ps.manifest.list(&Filter::default()).unwrap();
    let vectors = Vectors::load(
        &ps.vectors_path(),
        features::schema_version(),
        features::N_FEATURES,
    )
    .unwrap();
    let loo = LeaveOneOut::new(&docs, &vectors);

    for skip in [0usize, 3, 11] {
        let fast = loo.stats_excluding(Some(skip));
        // Recompute the hard way from the surviving documents.
        let kept: Vec<_> = docs
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != skip)
            .map(|(_, d)| d.clone())
            .collect();
        let slow = profile::Profile::build("x", &kept, &vectors, vec![], &Filter::default());

        for c in 0..features::N_FEATURES {
            let a = fast.mean[c];
            let b = slow.features[c].mean;
            assert!(
                (a - b).abs() < 1e-6 * (1.0 + b.abs()),
                "mean of column {c} diverged: fast {a} vs full {b}"
            );
            let sa = fast.sd[c];
            let sb = slow.features[c].sd;
            assert!(
                (sa - sb).abs() < 1e-5 * (1.0 + sb.abs()),
                "sd of column {c} diverged: fast {sa} vs full {sb}"
            );
        }
    }
}

#[test]
fn calibration_produces_a_usable_fit() {
    let (_t, ps, _p) = build("fit", 14);
    let cal = calibrate_for(&ps);
    assert!(cal.usable, "notes: {:?}", cal.notes);
    assert_eq!(cal.n_genuine, 14);
    assert!(cal.n_impostor >= 100);
    assert!(cal.auc >= 0.9, "AUC {} on clearly distinct populations", cal.auc);
    assert!(cal.weights.iter().all(|w| w.is_finite()) && cal.bias.is_finite());
}

/// Regression guard for the separable-data failure. Without Platt's target
/// correction the posteriors saturate at exactly 1.0, the pass mark becomes 100,
/// and every genuine draft is rejected.
#[test]
fn perfect_separation_does_not_saturate_the_pass_mark() {
    let (_t, ps, _p) = build("saturate", 14);
    let cal = calibrate_for(&ps);
    assert!(
        cal.recommended_threshold < 100,
        "pass mark saturated at {} — no draft could ever clear it",
        cal.recommended_threshold
    );
    assert!(
        cal.genuine_scores.iter().all(|s| *s < 1.0),
        "a posterior of exactly 1.0 is a confident lie"
    );
}

#[test]
fn scores_separate_the_author_from_a_stranger() {
    let (_t, ps, p) = build("sep", 14);
    let cal = calibrate_for(&ps);
    let own = score_of(&format!("Entry 99. {VOICE}\n\n{VOICE}"), &p, &cal).unwrap();
    let foreign = score_of(&format!("{FOREIGN}\n\n{FOREIGN}"), &p, &cal).unwrap();
    assert!(own > foreign, "own {own} vs foreign {foreign}");
    assert!(own >= 60, "the author's own voice scored only {own}");
    assert!(foreign <= 25, "a stranger scored {foreign}");
}

#[test]
fn scoring_is_deterministic() {
    let (_t, ps, p) = build("determinism", 12);
    let cal = calibrate_for(&ps);
    let a = score_of(VOICE, &p, &cal);
    let b = score_of(VOICE, &p, &cal);
    assert_eq!(a, b, "same input and seed must give the same score");
}

#[test]
fn a_profile_below_the_floor_yields_no_score() {
    // D11: with too few genuine points the logistic fit is not defined, and the
    // tool must refuse rather than emit a number people will quote.
    let (_t, ps, p) = build("floor", 4);
    let cal = calibrate_for(&ps);
    assert!(!cal.usable);
    assert!(!cal.notes.is_empty(), "refusal must be explained");
    let bg = background::Background::bootstrap().unwrap();
    let tg = tagger::embedded();
    let r = score::score_document(
        VOICE,
        &normalize::Options::default(),
        &p.stats(),
        &bg,
        Some(&cal),
        &tg,
        8,
        score::DEFAULT_CHUNK_WORDS,
        None,
        calibrate::DEFAULT_SEED,
        None,
    );
    assert!(r.score.is_none(), "a score appeared below the floor");
    assert!(!r.distances.top_deviations.is_empty(), "diagnostics still apply");
}

#[test]
fn impostor_scorer_prefers_the_author() {
    let (_t, ps, p) = build("impostor", 12);
    let _ = calibrate_for(&ps);
    let bg = background::Background::bootstrap().unwrap();
    let tg = tagger::embedded();
    let cols = features::N_FEATURES;
    let mut pool = Vec::new();
    for r in 0..bg.impostors.rows() {
        if let Some(v) = bg.impostors.row(r) {
            pool.extend(score::z_vector(v, &bg));
        }
    }
    let author_z = score::z_vector(
        &p.stats().mean.iter().map(|m| *m as f32).collect::<Vec<f32>>(),
        &bg,
    );
    let mk = |text: &str| {
        let d = voice_analyzer_core::doc::Doc::from_raw(text, &normalize::Options::default(), &tg);
        score::z_vector(&features::extract(&d, &tg), &bg)
    };
    let own = score::impostor_score(&mk(VOICE), &author_z, &pool, bg.impostors.rows(), cols, 1);
    let other = score::impostor_score(&mk(FOREIGN), &author_z, &pool, bg.impostors.rows(), cols, 1);
    assert!(own > other, "impostor wins: own {own} vs foreign {other}");
}
