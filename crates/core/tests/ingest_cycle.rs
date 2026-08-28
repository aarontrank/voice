//! End-to-end: ingest -> profile -> forget -> rebuild, against a real store.
#![cfg(feature = "embedded-model")]

use std::path::PathBuf;
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::{features, ingest, profile, store, tagger};

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp(tag: &str) -> Temp {
    let p = std::env::temp_dir().join(format!("va-it-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    Temp(p)
}

fn corpus(dir: &PathBuf, n: usize) -> PathBuf {
    let c = dir.join("corpus");
    std::fs::create_dir_all(&c).unwrap();
    for i in 0..n {
        // Must clear ingest::MIN_WORDS (150) or these land in the too-short pile
        // and the test measures nothing.
        let para = format!(
            "Short thought. Then a considerably longer sentence that carries the argument \
             forward, because the rhythm here alternates deliberately between clipped statements \
             and extended ones. It matters. Document number {i} repeats the pattern so that \
             per-document rates stay stable across the corpus, which is what the profile \
             aggregates over. Another sentence entirely, so that paragraph statistics have \
             something to measure and the sentences-per-paragraph count is not degenerate."
        );
        let body = format!("# Note {i}\n\n{para}\n\n{para}\n\n{para}\n");
        std::fs::write(c.join(format!("note{i:02}.md")), body).unwrap();
    }
    c
}

#[test]
fn full_ingest_cycle() {
    let t = temp("cycle");
    let st = store::Store::open(Some(t.0.join("store"))).unwrap();
    let ps = st.create_profile("subject").unwrap();
    let tagger = tagger::embedded();
    let c = corpus(&t.0, 6);

    let opts = ingest::IngestOptions {
        tags: vec!["essay".into()],
        recursive: true,
        ..Default::default()
    };
    let r = ingest::ingest(&ps, &tagger, &[c.clone()], &opts).unwrap();
    assert_eq!(r.added.len(), 6, "skipped: {:?}", r.skipped);
    assert!(r.words_added() > 0);

    // Content addressing: the same bytes a second time are not a new document.
    let r2 = ingest::ingest(&ps, &tagger, &[c.clone()], &opts).unwrap();
    assert_eq!(r2.added.len(), 0);
    assert_eq!(r2.duplicates.len(), 6);

    let p = profile::rebuild(&ps, &Filter::default()).unwrap();
    assert_eq!(p.doc_count, 6);
    assert_eq!(p.features.len(), features::N_FEATURES);
    assert!(p.below_scoring_floor(), "6 documents is below the D11 floor");
    assert!(p.feature("sent_len_mean").unwrap().mean > 0.0);
    // Documents share a template, so the author's own variation is small but the
    // machinery must still produce finite statistics.
    assert!(p.features.iter().all(|f| f.mean.is_finite() && f.sd.is_finite()));

    // Forget one, and the matrix must stay dense and consistent with the manifest.
    let docs = ps.manifest.list(&Filter::default()).unwrap();
    let victim = docs[2].sha.clone();
    ingest::forget(&ps, &victim).unwrap();
    let after = ps.manifest.list(&Filter::default()).unwrap();
    assert_eq!(after.len(), 5);
    let mut rows: Vec<i64> = after.iter().map(|d| d.row).collect();
    rows.sort();
    assert_eq!(rows, vec![0, 1, 2, 3, 4], "rows must stay dense after compaction");

    let p = profile::rebuild(&ps, &Filter::default()).unwrap();
    assert_eq!(p.doc_count, 5);
}

#[test]
fn rebuild_reproduces_the_same_profile() {
    // §4's central claim: the archive is the source of truth, so recomputing
    // everything from it must land in exactly the same place.
    let t = temp("rebuild");
    let st = store::Store::open(Some(t.0.join("store"))).unwrap();
    let ps = st.create_profile("subject").unwrap();
    let tagger = tagger::embedded();
    let c = corpus(&t.0, 5);

    ingest::ingest(&ps, &tagger, &[c], &ingest::IngestOptions::default()).unwrap();
    let before = profile::rebuild(&ps, &Filter::default()).unwrap();

    ingest::rebuild_vectors(&ps, &tagger).unwrap();
    let after = profile::rebuild(&ps, &Filter::default()).unwrap();

    assert_eq!(before.doc_count, after.doc_count);
    for (a, b) in before.features.iter().zip(after.features.iter()) {
        assert_eq!(a.name, b.name);
        assert!(
            (a.mean - b.mean).abs() < 1e-6,
            "{} drifted across rebuild: {} vs {}",
            a.name,
            a.mean,
            b.mean
        );
    }
}

#[test]
fn date_windows_select_documents() {
    let t = temp("dates");
    let st = store::Store::open(Some(t.0.join("store"))).unwrap();
    let ps = st.create_profile("subject").unwrap();
    let tagger = tagger::embedded();
    let c = corpus(&t.0, 4);

    for (i, entry) in std::fs::read_dir(&c).unwrap().enumerate() {
        let path = entry.unwrap().path();
        let opts = ingest::IngestOptions {
            date: Some(if i < 2 { "2015-01-01".into() } else { "2025-01-01".into() }),
            ..Default::default()
        };
        ingest::ingest(&ps, &tagger, &[path], &opts).unwrap();
    }

    let all = profile::rebuild(&ps, &Filter::default()).unwrap();
    assert_eq!(all.doc_count, 4);

    let recent = profile::rebuild(
        &ps,
        &Filter {
            since: Some("2020-01-01".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(recent.doc_count, 2, "D13 --since must narrow the profile");
    assert_eq!(recent.since.as_deref(), Some("2020-01-01"));
}

#[test]
fn short_documents_are_archived_but_excluded() {
    let t = temp("short");
    let st = store::Store::open(Some(t.0.join("store"))).unwrap();
    let ps = st.create_profile("subject").unwrap();
    let tagger = tagger::embedded();
    let f = t.0.join("tiny.md");
    std::fs::write(&f, "Just a line.").unwrap();

    let r = ingest::ingest(&ps, &tagger, &[f], &ingest::IngestOptions::default()).unwrap();
    assert_eq!(r.too_short.len(), 1);
    assert_eq!(r.added.len(), 0);

    // Archived and visible, but carrying no vector row.
    let wide = Filter {
        include_short: true,
        ..Default::default()
    };
    assert_eq!(ps.manifest.list(&wide).unwrap().len(), 1);
    assert_eq!(ps.manifest.list(&Filter::default()).unwrap().len(), 0);
    assert_eq!(ps.manifest.list(&wide).unwrap()[0].row, -1);
}
