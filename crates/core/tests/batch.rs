#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]
use std::path::PathBuf;
use voice_analyzer_core::{background, batch, calibrate, store::Store};
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn fixture(label: &str) -> (Temp, Store, PathBuf) {
    let dir = std::env::temp_dir().join(format!("va-batch-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("chapter.txt"),
        "Alice went into the garden. It was quiet there.",
    )
    .unwrap();
    let manifest = dir.join("batch.json");
    std::fs::write(&manifest, r#"{"documents":[{"path":"chapter.txt","title":"Chapter One","tags":["fiction"],"group":"book-one","strip_quotes":false}]}"#).unwrap();
    let st = Store::open(Some(dir.join("store"))).unwrap();
    (Temp(dir), st, manifest)
}
#[test]
fn batch_noop_preserves_artifacts_and_metadata_and_dryrun_writes_no_profile() {
    let (_tmp, st, path) = fixture("noop");
    let plan = batch::run(&st, "author", &path, true, 42, true).unwrap();
    assert!(plan.dry_run);
    assert!(!st.exists("author"));
    let first = batch::run(&st, "author", &path, false, 42, true).unwrap();
    assert_eq!(first.changed, 1);
    assert!(first.rebuilt);
    assert!(!std::fs::read_dir(st.root()).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".batch-")));
    let ps = st.open_profile("author").unwrap();
    let doc = ps
        .manifest
        .list(&voice_analyzer_core::store::manifest::Filter {
            include_short: true,
            ..Default::default()
        })
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(
        ps.manifest
            .meta(&format!("group:{}", doc.sha))
            .unwrap()
            .as_deref(),
        Some("book-one")
    );
    let cal = std::fs::read(ps.dir.join("calibration.json")).unwrap();
    let mtime = std::fs::metadata(ps.dir.join("calibration.json"))
        .unwrap()
        .modified()
        .unwrap();
    drop(ps);
    let second = batch::run(&st, "author", &path, false, 42, true).unwrap();
    assert_eq!(second.changed, 0);
    assert_eq!(second.unchanged, 1);
    assert!(!second.rebuilt);
    assert_eq!(
        cal,
        std::fs::read(st.profile_dir("author").join("calibration.json")).unwrap()
    );
    assert_eq!(
        mtime,
        std::fs::metadata(st.profile_dir("author").join("calibration.json"))
            .unwrap()
            .modified()
            .unwrap()
    );
    let plan = batch::run(&st, "author", &path, true, 42, true).unwrap();
    assert_eq!(plan.unchanged, 1);
}
#[test]
fn failed_staged_validation_preserves_live_profile() {
    let (tmp, st, path) = fixture("rollback");
    batch::run(&st, "author", &path, false, 42, true).unwrap();
    let before = std::fs::read(st.profile_dir("author").join("profile.json")).unwrap();
    std::fs::write(
        tmp.0.join("chapter.txt"),
        "A changed short chapter, which must not replace the live archive after a failure.",
    )
    .unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest["default_register"] = "nonexistent".into();
    std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert!(batch::run(&st, "author", &path, false, 42, true).is_err());
    assert_eq!(
        before,
        std::fs::read(st.profile_dir("author").join("profile.json")).unwrap()
    );
    let ps = st.open_profile("author").unwrap();
    let docs = ps
        .manifest
        .list(&voice_analyzer_core::store::manifest::Filter {
            include_short: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].words, 9);
    assert!(!st.root().join("author.writer-lock").exists());
}
#[test]
fn fingerprint_rejects_metadata_and_background_changes() {
    let (_tmp, st, path) = fixture("freshness");
    batch::run(&st, "author", &path, false, 42, true).unwrap();
    let ps = st.open_profile("author").unwrap();
    let mut bg = background::Background::load(st.root()).unwrap();
    assert!(calibrate::load_fresh(&ps, &bg).unwrap().is_some());
    bg.stats.words += 1;
    assert!(calibrate::load_fresh(&ps, &bg).is_err());
    bg.stats.words -= 1;
    let mut d = ps
        .manifest
        .list(&voice_analyzer_core::store::manifest::Filter {
            include_short: true,
            ..Default::default()
        })
        .unwrap()
        .pop()
        .unwrap();
    d.tags.push("changed".into());
    ps.manifest.insert(&d).unwrap();
    assert!(calibrate::load_fresh(&ps, &bg).is_err());
}
#[test]
fn unfinished_journal_blocks_a_new_writer() {
    let (_tmp, st, _path) = fixture("journal");
    std::fs::write(st.root().join("author.batch-journal.json"), "{}").unwrap();
    assert!(batch::Lock::acquire(&st, "author").is_err());
}

#[test]
fn forgetting_removes_parsed_text_and_invalidates_calibration() {
    let (_tmp, st, path) = fixture("forget");
    batch::run(&st, "author", &path, false, 42, true).unwrap();
    let ps = st.open_profile("author").unwrap();
    let cache = ps.dir.join("cache");
    assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 1);
    let docs = ps
        .manifest
        .list(&voice_analyzer_core::store::manifest::Filter {
            include_short: true,
            ..Default::default()
        })
        .unwrap();
    voice_analyzer_core::ingest::forget(&ps, &docs[0].sha).unwrap();
    assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 0);
    let bg = background::Background::load(st.root()).unwrap();
    assert!(calibrate::load_fresh(&ps, &bg).is_err());
}
