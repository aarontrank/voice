//! M7: registers, export/import, and the anti-gaming guards.
#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]

use std::path::PathBuf;
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::{background, bundle, calibrate, ingest, profile, score, store, tagger};

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const ESSAY: &str = "The plan was fine — it was also beside the point, because nobody asked \
    the question that would have killed it in ten minutes. I don't think we were wrong; we \
    were early, which is the same thing with worse timing, and the difference matters less \
    than people pretend. Most of the work is deciding what not to build.";

const NOTE: &str = "ok that works\nsounds good\nyep shipping it\ndone, take a look\nfine by me\n\
    on it\nsame here\ngive me an hour\nworks\nok cool\nnot sure, will check\nlater today\n";

fn build(label: &str) -> (Temp, store::Store, store::ProfileStore, profile::Profile) {
    let dir = std::env::temp_dir().join(format!("va-hard-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t = Temp(dir.clone());

    let essays = dir.join("essays");
    let notes = dir.join("notes");
    std::fs::create_dir_all(&essays).unwrap();
    std::fs::create_dir_all(&notes).unwrap();
    // Each document must be distinct and long enough to matter: identical files
    // are content-addressed to a single document (correctly), and a register
    // needs REGISTER_MIN_WORDS behind it before it is built at all.
    for i in 0..12 {
        std::fs::write(
            essays.join(format!("e{i:02}.md")),
            format!("# Essay {i}\n\nEntry {i} opens here. {}", ESSAY.repeat(10)),
        )
        .unwrap();
        std::fs::write(
            notes.join(format!("n{i:02}.md")),
            format!("note {i}\n{}", NOTE.repeat(24)),
        )
        .unwrap();
    }

    let st = store::Store::open(Some(dir.join("store"))).unwrap();
    let ps = st.create_profile("me").unwrap();
    let tg = tagger::embedded();
    let bg = background::Background::bootstrap().unwrap();
    for (path, tag) in [(essays, "essay"), (notes, "note")] {
        ingest::ingest(
            &ps,
            &tg,
            &[path],
            &ingest::IngestOptions {
                tags: vec![tag.to_string()],
                recursive: true,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let p = profile::rebuild_full(&ps, &Filter::default(), &bg, &tg).unwrap();
    (t, st, ps, p)
}

#[test]
fn registers_are_built_for_tags_with_enough_behind_them() {
    let (_t, _st, _ps, p) = build("registers");
    assert!(
        p.registers.len() >= 2,
        "expected essay and note registers, got {:?}",
        p.registers.iter().map(|r| &r.tag).collect::<Vec<_>>()
    );
    for r in &p.registers {
        assert!(r.docs >= profile::REGISTER_MIN_DOCS);
        assert!(r.words >= profile::REGISTER_MIN_WORDS);
        assert_eq!(r.features.len(), voice_analyzer_core::features::N_FEATURES);
    }
}

#[test]
fn the_right_register_is_selected_and_it_changes_the_answer() {
    // The Wilde finding, in miniature: a note judged against an essay profile is
    // measured against the wrong thing entirely.
    let (_t, _st, ps, p) = build("selection");
    let bg = background::Background::bootstrap().unwrap();
    let tg = tagger::embedded();
    let cal =
        calibrate::recalibrate(&ps, &Filter::default(), &bg, calibrate::DEFAULT_SEED).unwrap();

    let text = NOTE.repeat(18);
    let doc = voice_analyzer_core::doc::Doc::from_raw(
        &text,
        &voice_analyzer_core::normalize::Options::default(),
        &tg,
    );
    let v = voice_analyzer_core::features::extract(&doc, &tg);
    let picked = p.nearest_register(&v).expect("a register should be picked");
    assert_eq!(picked.tag, "note", "a note should select the note register");

    let run = |stats: &voice_analyzer_core::profile::Stats, tag: Option<&str>| {
        let (c, _) = cal.for_register(tag);
        score::score_document(
            &text,
            &voice_analyzer_core::normalize::Options::default(),
            stats,
            &bg,
            Some(c),
            &tg,
            5,
            score::DEFAULT_CHUNK_WORDS,
            None,
            calibrate::DEFAULT_SEED,
            None,
        )
        .score
    };
    let right = run(&picked.stats(), Some("note")).unwrap_or(0);
    let wrong = run(&p.register("essay").unwrap().stats(), Some("essay")).unwrap_or(0);
    assert!(
        right > wrong,
        "the correct register should score higher: note {right} vs essay {wrong}"
    );
}

#[test]
fn export_import_round_trips_including_the_manifest() {
    // Regression guard for two bugs that both produced a bundle which imported
    // "successfully" into an empty profile: an unflushed SQLite write-ahead log,
    // and an open connection flushing an empty database over the imported one.
    let (t, _st, ps, _p) = build("bundle");
    let before = ps.manifest.list(&Filter::default()).unwrap().len();
    assert!(before > 0);

    let dest = t.0.join("me.vaprof");
    let (files, bytes) = bundle::export(&ps, &dest, true).unwrap();
    assert!(files > 5 && bytes > 0);

    let dir2 = t.0.join("store2");
    let st2 = store::Store::open(Some(dir2)).unwrap();
    bundle::import(&st2, "copied", &dest, false).unwrap();

    let ps2 = st2.open_profile("copied").unwrap();
    let after = ps2.manifest.list(&Filter::default()).unwrap().len();
    assert_eq!(after, before, "the imported manifest lost its documents");

    // And the archive came with it, so a rebuild works from the bundle alone.
    let tg = tagger::embedded();
    let n = ingest::rebuild_vectors(&ps2, &tg).unwrap();
    assert_eq!(n, before);
}

#[test]
fn importing_over_an_existing_profile_needs_permission() {
    let (t, st, ps, _p) = build("overwrite");
    let dest = t.0.join("me.vaprof");
    bundle::export(&ps, &dest, false).unwrap();
    assert!(matches!(
        bundle::import(&st, "me", &dest, false),
        Err(voice_analyzer_core::Error::ProfileExists(_))
    ));
    assert!(bundle::import(&st, "me", &dest, true).is_ok());
}

#[test]
fn verbatim_copying_is_capped_but_original_writing_is_not() {
    let (_t, _st, ps, p) = build("verbatim");
    let bg = background::Background::bootstrap().unwrap();
    let tg = tagger::embedded();
    let cal =
        calibrate::recalibrate(&ps, &Filter::default(), &bg, calibrate::DEFAULT_SEED).unwrap();
    let index = voice_analyzer_core::verbatim::Index::load(&ps.dir.join("verbatim.bin"));
    assert!(
        !index.is_empty(),
        "the verbatim index should have been built"
    );

    let guards = score::Guards {
        verbatim: &index,
        idiolect: &p.idiolect,
        self_overlap_p95: p.verbatim_self_overlap_p95,
    };
    let run = |text: &str| {
        score::score_document(
            text,
            &voice_analyzer_core::normalize::Options::default(),
            &p.stats(),
            &bg,
            Some(&cal.main),
            &tg,
            5,
            score::DEFAULT_CHUNK_WORDS,
            None,
            calibrate::DEFAULT_SEED,
            Some(&guards),
        )
    };
    let copied = run(&ESSAY.repeat(6));
    let unguarded = score::score_document(
        &ESSAY.repeat(6),
        &voice_analyzer_core::normalize::Options::default(),
        &p.stats(),
        &bg,
        Some(&cal.main),
        &tg,
        5,
        score::DEFAULT_CHUNK_WORDS,
        None,
        calibrate::DEFAULT_SEED,
        None,
    );
    assert_eq!(
        copied.style_score, unguarded.style_score,
        "copy detection changed the style metric"
    );
    assert!(copied.style_score >= copied.score);
    let verified = score::score_and_verify(
        &ESSAY.repeat(6),
        &voice_analyzer_core::normalize::Options::default(),
        &p.stats(),
        &bg,
        Some(&cal.main),
        &tg,
        5,
        score::DEFAULT_CHUNK_WORDS,
        None,
        calibrate::DEFAULT_SEED,
        Some(&guards),
    );
    let verification = verified.verify.unwrap();
    assert_eq!(
        verification.gap,
        verification.score as i32 - copied.style_score.unwrap() as i32
    );
    let v = copied.verbatim.expect("overlap should be measured");
    assert!(
        v.share > 0.5,
        "a verbatim copy scored only {} overlap",
        v.share
    );
    assert!(v.capped);
    assert!(
        copied.score.unwrap_or(100) <= voice_analyzer_core::verbatim::CAPPED_SCORE,
        "copying was not capped: {:?}",
        copied.score
    );

    let original = run(
        "Something else entirely happened that week and nobody had the first idea what \
         to do about it, then or later, which is roughly how these things go.",
    );
    let ov = original.verbatim.expect("overlap should be measured");
    assert!(!ov.capped, "original prose was flagged as copied");
}

#[test]
fn the_idiolect_names_phrases_a_writer_could_adopt() {
    let (_t, _st, _ps, p) = build("idiolect");
    assert!(
        !p.idiolect.signatures.is_empty(),
        "no signature phrases found"
    );
    for s in p.idiolect.signatures.iter().take(10) {
        assert!(
            s.docs >= 3,
            "'{}' appeared in only {} documents",
            s.text,
            s.docs
        );
        // Bare function words are the function-word family's job, not this one.
        if !s.text.contains(' ') {
            assert!(
                voice_analyzer_core::features::wordlists::FUNCTION_WORDS
                    .binary_search(&s.text.as_str())
                    .is_err(),
                "'{}' is a function word masquerading as a signature",
                s.text
            );
        }
    }
}
