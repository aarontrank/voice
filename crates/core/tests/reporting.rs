//! M5: the report is the deliverable. §9's claim is that the score is the least
//! useful part of the output, so these test the parts that actually drive a
//! revision.
#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]

use std::path::PathBuf;
use voice_analyzer_core::calibrate;
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::{background, ingest, normalize, profile, score, store, tagger};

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
    way. We shipped it. It broke. We fixed it, and then it broke differently.";

const FOREIGN: &str = "The implementation of comprehensive documentation standards necessitates \
    careful consideration of the organisational requirements which have been established through \
    extensive consultation with all of the relevant stakeholders, and it is important to note \
    that the standardisation of these procedures has been demonstrated to produce measurable \
    improvements in the quality of the subsequent deliverables.";

fn fixture(label: &str) -> (Temp, profile::Profile, calibrate::Calibration) {
    let dir = std::env::temp_dir().join(format!("va-rep-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t = Temp(dir.clone());
    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    for i in 0..14 {
        let body: String = (0..14)
            .map(|k| format!("Entry {i}.{k}. {VOICE}\n\n"))
            .collect();
        std::fs::write(corpus.join(format!("d{i:03}.md")), body).unwrap();
    }
    let st = store::Store::open(Some(dir.join("store"))).unwrap();
    let ps = st.create_profile("subject").unwrap();
    let tg = tagger::embedded();
    ingest::ingest(
        &ps,
        &tg,
        &[corpus],
        &ingest::IngestOptions {
            recursive: true,
            ..Default::default()
        },
    )
    .unwrap();
    let p = profile::rebuild(&ps, &Filter::default()).unwrap();
    let bg = background::Background::bootstrap().unwrap();
    let cal = calibrate::recalibrate(&ps, &Filter::default(), &bg, calibrate::DEFAULT_SEED)
        .unwrap()
        .main;
    assert!(cal.usable, "{:?}", cal.notes);
    (t, p, cal)
}

fn run(
    text: &str,
    p: &profile::Profile,
    cal: &calibrate::Calibration,
    verify: bool,
) -> score::Scored {
    let bg = background::Background::bootstrap().unwrap();
    let tg = tagger::embedded();
    let (opts, stats) = (normalize::Options::default(), p.stats());
    if verify {
        score::score_and_verify(
            text,
            &opts,
            &stats,
            &bg,
            Some(cal),
            &tg,
            20,
            score::DEFAULT_CHUNK_WORDS,
            None,
            calibrate::DEFAULT_SEED,
            None,
        )
    } else {
        score::score_document(
            text,
            &opts,
            &stats,
            &bg,
            Some(cal),
            &tg,
            20,
            score::DEFAULT_CHUNK_WORDS,
            None,
            calibrate::DEFAULT_SEED,
            None,
        )
    }
}

#[test]
fn every_deviation_carries_an_instruction() {
    let (_t, p, cal) = fixture("fixes");
    let r = run(&format!("{FOREIGN}\n\n{FOREIGN}"), &p, &cal, false);
    assert!(!r.distances.top_deviations.is_empty());
    for d in &r.distances.top_deviations {
        let fix = d
            .fix
            .as_ref()
            .unwrap_or_else(|| panic!("{} had no fix", d.feature));
        assert!(fix.len() > 20, "{} got a stub fix: {fix}", d.feature);
        // A directive has to say which way to move, or it is just a restatement.
        let directional = [
            "Cut", "Reduce", "Increase", "Too", "more", "fewer", "shorter", "longer", "Vary",
            "Break", "Split", "Rewrite", "Use", "author",
        ]
        .iter()
        .any(|w| fix.contains(w));
        assert!(directional, "{} fix is not directional: {fix}", d.feature);
    }
}

#[test]
fn next_actions_are_present_and_bounded() {
    let (_t, p, cal) = fixture("actions");
    let r = run(&format!("{FOREIGN}\n\n{FOREIGN}"), &p, &cal, false);
    assert!(
        !r.next_actions.is_empty(),
        "a badly off-voice draft got no actions"
    );
    assert!(r.next_actions.len() <= 5);
    let mut sorted = r.next_actions.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), r.next_actions.len(), "duplicate instructions");
}

#[test]
fn the_heat_map_finds_an_off_voice_passage() {
    // The capability §9 is built around: one bad paragraph inside good writing
    // has to be locatable, because that is what a reviser needs to know.
    let (_t, p, cal) = fixture("heat");
    let own_words = VOICE.split_whitespace().filter(|w| *w != "—").count() as u64;
    for copies in [1, 2] {
        let foreign = format!("{FOREIGN}\n\n").repeat(copies);
        let mixed = format!("{VOICE}\n\n{VOICE}\n\n{foreign}{VOICE}\n\n{VOICE}");
        let r = run(&mixed, &p, &cal, false);
        assert!(r.chunks.len() >= 3, "got {} passages", r.chunks.len());
        let worst = r.chunks.iter().min_by_key(|c| c.score).unwrap();
        let best = r.chunks.iter().map(|c| c.score).max().unwrap();
        assert!(
            worst.start_word < own_words * 5 / 2 && worst.end_word > own_words * 2,
            "pointed at words {}-{}",
            worst.start_word,
            worst.end_word
        );
        assert!(worst.score < cal.pass_mark(worst.words).unwrap());
        // One copy is half a passage, so its score is a blend.
        assert!(
            copies == 1 || best - worst.score > 30,
            "heat map failed to separate the foreign passage: {}..{best}",
            worst.score
        );
    }
}

#[test]
fn short_documents_label_passage_interval_separately() {
    // Regression guard: at a fixed 400-word window a 500-word draft yielded two
    // passages, and the bootstrap needs three — so the interval went missing
    // exactly where uncertainty is highest.
    let (_t, p, cal) = fixture("ci");
    let r = run(&format!("{VOICE}\n\n{VOICE}"), &p, &cal, false);
    assert!(r.distances.words < 250, "fixture should be short");
    assert!(
        r.ci95.is_none(),
        "passage CI must not masquerade as document uncertainty"
    );
    let ci = r
        .passage_mean_ci95
        .expect("no passage interval on a short document");
    assert!(ci[0] <= ci[1]);
}

#[test]
fn verify_reports_a_verdict_and_holds_for_genuine_text() {
    let (_t, p, cal) = fixture("verify");
    let r = run(&format!("Entry 99. {VOICE}\n\n{VOICE}"), &p, &cal, true);
    let v = r.verify.expect("verify should run");
    assert_eq!(v.measure, "uncapped_style_score");
    assert_eq!(v.gap, v.score as i32 - r.style_score.unwrap() as i32);
    assert_ne!(v.seed, calibrate::DEFAULT_SEED, "must use a different draw");
    assert!(
        matches!(v.verdict, "holds" | "soft" | "overfit"),
        "unexpected verdict {}",
        v.verdict
    );
    assert_eq!(
        v.verdict, "holds",
        "genuine text should survive resampling (gap {})",
        v.gap
    );
}

#[test]
fn loop_advice_tracks_the_score_not_just_the_distance() {
    // Regression guard: advice derived from deviation ratios alone said "still
    // far out" about a draft four points under the pass mark.
    let (_t, p, cal) = fixture("advice");
    let close = run(&format!("Entry 99. {VOICE}\n\n{VOICE}"), &p, &cal, false);
    let far = run(&format!("{FOREIGN}\n\n{FOREIGN}"), &p, &cal, false);
    assert!(!close.loop_advice.is_empty() && !far.loop_advice.is_empty());
    if let (Some(cs), Some(t)) = (close.score, close.threshold) {
        if cs >= t.saturating_sub(5) && cs < t {
            assert!(
                // Number-agnostic: the message says "point" at a gap of one.
                close.loop_advice.contains("of the pass mark"),
                "near-miss advice was: {}",
                close.loop_advice
            );
        }
    }
    assert_ne!(close.loop_advice, far.loop_advice);
}

/// M5's discrimination check (§8.7), end to end: a profile must beat a rival
/// decisively on its own author's writing, and not on prose that belongs to
/// nobody in particular.
#[test]
fn discrimination_separates_characteristic_from_generic_prose() {
    let (_t, own, own_cal) = fixture("disc-own");
    let (_t2, rival, rival_cal) = fixture_foreign("disc-rival");

    let score_pair = |text: &str| {
        let a = run(text, &own, &own_cal, false).score;
        let b = run(text, &rival, &rival_cal, false).score;
        (a, vec![("rival".to_string(), b)])
    };

    // The author's own voice should win decisively.
    let (a, rivals) = score_pair(&format!("Entry 42. {VOICE}\n\n{VOICE}"));
    let (margin, verdict) = score::discrimination(a, &rivals).expect("a verdict");
    assert!(
        margin > 0 && verdict != "weak",
        "own writing gave margin {margin} ({verdict}): {a:?} vs {rivals:?}"
    );

    // Flat committee prose belongs to neither and should say so.
    let generic = "The team met on Tuesday to review the schedule. Several items were \
                   discussed. The first item concerned the timeline. The second concerned \
                   resourcing. A decision was reached. The meeting ended at four."
        .repeat(6);
    let (g, grivals) = score_pair(&generic);
    if let Some((m, v)) = score::discrimination(g, &grivals) {
        assert!(
            m < margin,
            "generic prose discriminated better ({m}, {v}) than characteristic prose ({margin})"
        );
    }
}

/// A second profile in a deliberately different register, for the rival side of
/// the discrimination test.
fn fixture_foreign(label: &str) -> (Temp, profile::Profile, calibrate::Calibration) {
    let dir = std::env::temp_dir().join(format!("va-rep-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t = Temp(dir.clone());
    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    for i in 0..14 {
        let body: String = (0..14)
            .map(|k| format!("Section {i}.{k}. {FOREIGN} {FOREIGN}\n\n"))
            .collect();
        std::fs::write(corpus.join(format!("d{i:03}.md")), body).unwrap();
    }
    let st = store::Store::open(Some(dir.join("store"))).unwrap();
    let ps = st.create_profile("rival").unwrap();
    let tg = tagger::embedded();
    ingest::ingest(
        &ps,
        &tg,
        &[corpus],
        &ingest::IngestOptions {
            recursive: true,
            ..Default::default()
        },
    )
    .unwrap();
    let p = profile::rebuild(&ps, &Filter::default()).unwrap();
    let bg = background::Background::bootstrap().unwrap();
    let cal = calibrate::recalibrate(&ps, &Filter::default(), &bg, calibrate::DEFAULT_SEED)
        .unwrap()
        .main;
    assert!(cal.usable, "{:?}", cal.notes);
    (t, p, cal)
}

/// `--explain` has to resolve both a family name and a single feature, and fail
/// usefully on anything else.
#[test]
fn explain_targets_resolve() {
    use voice_analyzer_core::features;
    let by_family = features::interpretable()
        .filter(|(_, c)| c.family.as_str() == "rhythm")
        .count();
    assert!(by_family > 5, "rhythm should have several features");

    let by_name = features::interpretable()
        .filter(|(_, c)| c.name == "burstiness")
        .count();
    assert_eq!(by_name, 1);

    let unknown = features::interpretable()
        .filter(|(_, c)| c.family.as_str() == "nonsense" || c.name == "nonsense")
        .count();
    assert_eq!(unknown, 0, "an unknown target must resolve to nothing");
}
