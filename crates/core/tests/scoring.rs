//! M3: the scorers must separate an author's own writing from other people's,
//! and must not produce nonsense on the degenerate cases real corpora contain.
#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]

use std::path::PathBuf;
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::{background, ingest, normalize, profile, score, store, tagger};

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const OWN: &str = "Look, the plan was fine. It was also beside the point — nobody asked the \
    one question that would have killed it. I don't think we were wrong. We were early, which \
    is the same thing with worse timing. Most of the work is deciding what not to build. The \
    rest is typing. It broke. We fixed it, and then it broke differently, which is progress.";

const FOREIGN: &str = "The implementation of comprehensive documentation standards necessitates \
    consideration of the organisational requirements established through consultation with the \
    relevant stakeholders. It is important to note that standardisation of these procedures has \
    been demonstrated to produce measurable improvements in the quality of subsequent \
    deliverables, particularly where participants have received appropriate instruction.";

/// `label` must be unique per test: these run in parallel, and two tests sharing
/// a store directory collide on the sqlite file.
fn fixture(label: &str, n: usize) -> (Temp, store::ProfileStore, profile::Profile) {
    let dir = std::env::temp_dir().join(format!("va-score-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t = Temp(dir.clone());

    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    for i in 0..n {
        std::fs::write(
            corpus.join(format!("d{i:02}.md")),
            format!("{OWN}\n\n{OWN}\n\nDocument {i} again. {OWN}\n"),
        )
        .unwrap();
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

fn dist(text: &str, p: &profile::Profile) -> score::Distances {
    let bg = background::Background::bootstrap().unwrap();
    let tg = tagger::embedded();
    score::analyze(text, &normalize::Options::default(), &p.stats(), &bg, &tg, 12)
}

#[test]
fn own_writing_scores_closer_than_foreign_writing() {
    let (_t, _ps, p) = fixture("separation", 8);
    let own = dist(OWN, &p);
    let foreign = dist(FOREIGN, &p);

    assert!(
        own.delta < foreign.delta,
        "delta failed to separate: own {} vs foreign {}",
        own.delta,
        foreign.delta
    );
    assert!(
        own.delta_cosine < foreign.delta_cosine,
        "cosine delta failed to separate"
    );
    assert!(
        own.deviation < foreign.deviation,
        "weighted deviation failed to separate: own {} vs foreign {}",
        own.deviation,
        foreign.deviation
    );
    // The separation should be decisive, not marginal.
    assert!(
        foreign.deviation > own.deviation * 2.0,
        "separation too weak: {} vs {}",
        own.deviation,
        foreign.deviation
    );
}

#[test]
fn deviations_stay_on_a_readable_scale() {
    // Regression guard. When an author never uses a feature at all, their own sd
    // is zero; dividing by it reported tens of millions of sigmas and crowded
    // every real finding out of the table.
    let (_t, _ps, p) = fixture("scale", 6);
    let d = dist(FOREIGN, &p);
    assert!(!d.top_deviations.is_empty());
    for t in &d.top_deviations {
        assert!(t.z.is_finite(), "{} was not finite", t.feature);
        assert!(
            t.z.abs() < 1000.0,
            "{} reported {} sigmas, which is not a number anyone can act on",
            t.feature,
            t.z
        );
    }
}

#[test]
fn identical_text_is_near_zero_distance() {
    let (_t, _ps, p) = fixture("identical", 6);
    let d = dist(&format!("{OWN}\n\n{OWN}\n\nDocument 0 again. {OWN}\n"), &p);
    assert!(d.delta < 0.5, "delta {} on the author's own document", d.delta);
    assert!(d.deviation < 1.5, "deviation {} on own document", d.deviation);
}

#[test]
fn family_scores_are_complete_and_finite() {
    let (_t, _ps, p) = fixture("families", 6);
    let d = dist(FOREIGN, &p);
    assert_eq!(d.families.len(), 9, "every family should report");
    let total: f64 = d.families.iter().map(|f| f.weight).sum();
    assert!((total - 1.0).abs() < 1e-9);
    for f in &d.families {
        assert!(f.deviation.is_finite() && f.deviation >= 0.0);
        assert!(f.features > 0, "{} had no features", f.family);
    }
    assert!(d.delta.is_finite() && d.deviation.is_finite());
}

#[test]
fn degenerate_candidates_do_not_panic() {
    let (_t, _ps, p) = fixture("degenerate", 6);
    for text in ["", " ", "a", "?!", "\u{1F600}", "one two three four five"] {
        let d = dist(text, &p);
        assert!(d.delta.is_finite(), "delta not finite for {text:?}");
        assert!(d.deviation.is_finite(), "deviation not finite for {text:?}");
    }
}

#[test]
fn background_is_present_and_usable() {
    let bg = background::Background::bootstrap().unwrap();
    assert!(bg.is_bootstrap);
    assert!(bg.stats.docs > 100, "bootstrap should be substantial");
    assert_eq!(bg.stats.mean.len(), voice_analyzer_core::features::N_FEATURES);
    assert_eq!(bg.stats.sd.len(), voice_analyzer_core::features::N_FEATURES);
    assert!(bg.impostors.rows() > 100, "impostor pool for M4's §8.3");
    // Adequacy must be reported honestly rather than assumed.
    assert!(!bg.adequacy().is_empty(), "a bootstrap should declare itself");
}
