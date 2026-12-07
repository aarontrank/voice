//! Stored state: the manifest's vector rows, rebuilds, and replacing a profile.
#![cfg(feature = "embedded-model")]

use std::path::{Path, PathBuf};
use voice_analyzer_core::store::manifest::{DocRecord, Filter};
use voice_analyzer_core::store::{ProfileStore, Store};
use voice_analyzer_core::{bundle, ingest, tagger};

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp(label: &str) -> (Temp, Store) {
    let p = std::env::temp_dir().join(format!("va3-state-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    let st = Store::open(Some(p.join("store"))).unwrap();
    (Temp(p), st)
}

fn add(ps: &ProfileStore, dir: &Path, name: &str, sentences: usize) {
    let f = dir.join(name);
    let text = format!("The {name} file says one short plain thing here. ").repeat(sentences);
    std::fs::write(&f, text).unwrap();
    ingest::ingest(ps, &tagger::embedded(), &[f], &ingest::IngestOptions::default()).unwrap();
}

fn all(ps: &ProfileStore) -> Vec<DocRecord> {
    let wide = Filter { include_short: true, ..Default::default() };
    ps.manifest.list(&wide).unwrap()
}

fn doc(ps: &ProfileStore, title: &str) -> DocRecord {
    all(ps).into_iter().find(|d| d.title == title).unwrap()
}

#[test]
fn forgetting_a_document_leaves_short_ones_without_a_vector() {
    let (t, st) = temp("remap");
    let ps = st.create_profile("p").unwrap();
    for (name, n) in [("long-a.md", 30), ("short.md", 2), ("long-b.md", 30), ("long-c.md", 30)] {
        add(&ps, &t.0, name, n);
    }
    ingest::forget(&ps, &doc(&ps, "long-a").sha).unwrap();
    assert_eq!(doc(&ps, "short").row, -1);
    assert_eq!((doc(&ps, "long-b").row, doc(&ps, "long-c").row), (0, 1));
}

#[test]
fn rows_damaged_by_an_older_version_are_repaired_on_open() {
    let (t, st) = temp("repair");
    let ps = st.create_profile("p").unwrap();
    add(&ps, &t.0, "long.md", 30);
    add(&ps, &t.0, "short.md", 2);
    let mut damaged = doc(&ps, "short");
    damaged.row = 0;
    ps.manifest.insert(&damaged).unwrap();
    drop(ps);

    let ps = st.open_profile("p").unwrap();
    assert_eq!(doc(&ps, "short").row, -1);
    assert_eq!(doc(&ps, "long").row, 0);
}

#[test]
fn rebuild_recounts_every_document_and_moves_it_across_the_word_floor() {
    let (t, st) = temp("recount");
    let ps = st.create_profile("p").unwrap();
    add(&ps, &t.0, "long.md", 30);
    add(&ps, &t.0, "short.md", 2);
    let (long, short) = (doc(&ps, "long"), doc(&ps, "short"));

    // As an older extractor might have counted them: each on the wrong side.
    let (mut a, mut b) = (long.clone(), short.clone());
    (a.words, a.sentences, a.too_short, a.row) = (9, 1, true, -1);
    (b.words, b.sentences, b.too_short, b.row) = (999, 99, false, 0);
    ps.manifest.insert(&a).unwrap();
    ps.manifest.insert(&b).unwrap();

    assert_eq!(ingest::rebuild_vectors(&ps, &tagger::embedded()).unwrap(), 1);
    for want in [long, short] {
        let got = doc(&ps, &want.title);
        assert_eq!(
            (got.words, got.sentences, got.too_short, got.row),
            (want.words, want.sentences, want.too_short, want.row)
        );
    }
}

#[test]
fn a_rebuild_that_fails_changes_no_rows() {
    let (t, st) = temp("failed-rebuild");
    let ps = st.create_profile("p").unwrap();
    for name in ["d.md", "c.md", "b.md", "a.md"] {
        add(&ps, &t.0, name, 30);
    }
    let before: Vec<i64> = all(&ps).iter().map(|d| d.row).collect();
    let last = all(&ps).pop().unwrap();
    std::fs::remove_file(ps.raw_path(&last.sha, &last.ext)).unwrap();
    assert!(ingest::rebuild_vectors(&ps, &tagger::embedded()).is_err());
    assert_eq!(all(&ps).iter().map(|d| d.row).collect::<Vec<_>>(), before);
}

#[test]
fn a_half_written_original_is_replaced_when_the_file_is_ingested_again() {
    let (t, st) = temp("partial");
    let ps = st.create_profile("p").unwrap();
    add(&ps, &t.0, "long.md", 30);
    let d = doc(&ps, "long");
    let whole = ps.read_raw(&d.sha, &d.ext).unwrap();
    std::fs::write(ps.raw_path(&d.sha, &d.ext), &whole[..20]).unwrap();
    ps.manifest.remove(&d.sha).unwrap();
    add(&ps, &t.0, "long.md", 30);
    assert_eq!(ps.read_raw(&d.sha, &d.ext).unwrap(), whole);
}

#[cfg(unix)]
#[test]
fn an_ingest_that_fails_part_way_keeps_the_vectors_it_made() {
    use std::os::unix::fs::PermissionsExt;
    let (t, st) = temp("partway");
    let ps = st.create_profile("p").unwrap();
    let dir = t.0.join("in");
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["a.md", "b.md"] {
        std::fs::write(dir.join(f), format!("The {f} file says a plain thing. ").repeat(40)).unwrap();
    }
    std::fs::set_permissions(dir.join("b.md"), PermissionsExt::from_mode(0o000)).unwrap();
    let opts = ingest::IngestOptions::default();
    assert!(ingest::ingest(&ps, &tagger::embedded(), &[dir], &opts).is_err());
    assert_eq!(doc(&ps, "a").row, 0);
    let saved = std::fs::read(ps.vectors_path()).unwrap();
    assert_eq!(saved[20..24], 1u32.to_le_bytes());
}

#[test]
fn an_older_profile_that_cannot_be_read_does_not_silently_lose_its_window() {
    let (_t, st) = temp("window");
    let ps = st.create_profile("p").unwrap();
    std::fs::write(ps.profile_path(), "{").unwrap();
    let e = ingest::stored_window(&ps).err().unwrap().to_string();
    assert!(e.contains("--all-dates"), "{e}");
}

/// A live profile `p` holding `old`, and a bundle holding `new`.
fn replaceable(label: &str) -> (Temp, Store, PathBuf) {
    let (t, st) = temp(label);
    let src = st.create_profile("src").unwrap();
    add(&src, &t.0, "new.md", 30);
    let file = t.0.join("src.vaprof");
    bundle::export(&src, &file, true).unwrap();
    add(&st.create_profile("p").unwrap(), &t.0, "old.md", 30);
    (t, st, file)
}

#[test]
fn importing_over_a_profile_leaves_nothing_of_the_old_one() {
    let (_t, st, file) = replaceable("import");
    let old = doc(&st.open_profile("p").unwrap(), "old");
    std::fs::write(st.profile_dir("p").join("profile.json"), "old numbers").unwrap();
    std::fs::write(st.profile_dir("p").join("manifest.sqlite-wal"), "old log").unwrap();

    bundle::import(&st, "p", &file, true).unwrap();

    assert!(!st.profile_dir("p").join("manifest.sqlite-wal").exists());
    assert!(!st.profile_dir("p").join("profile.json").exists());
    let ps = st.open_profile("p").unwrap();
    assert!(!ps.raw_path(&old.sha, &old.ext).exists());
    assert_eq!(all(&ps).iter().map(|d| d.title.as_str()).collect::<Vec<_>>(), ["new"]);
    assert_eq!(scratch(&st), Vec::<String>::new());
}

/// Anything in the store's root besides its profiles.
fn scratch(st: &Store) -> Vec<String> {
    std::fs::read_dir(st.root())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n != "profiles")
        .collect()
}

#[test]
fn a_bad_bundle_leaves_the_old_profile_intact() {
    let (t, st, file) = replaceable("bad");
    let good = std::fs::read(&file).unwrap();
    let mut entry_name = good[..12].to_vec();
    entry_name.extend(u32::MAX.to_le_bytes());
    let mut entry_data = good[..12].to_vec();
    entry_data.extend(1u32.to_le_bytes());
    entry_data.push(b'x');
    entry_data.extend(u64::MAX.to_le_bytes());
    let mut no_manifest = good[..12].to_vec();
    no_manifest[8..12].copy_from_slice(&0u32.to_le_bytes());
    let mut not_a_database = good[..12].to_vec();
    not_a_database[8..12].copy_from_slice(&1u32.to_le_bytes());
    not_a_database.extend(15u32.to_le_bytes());
    not_a_database.extend(b"manifest.sqlite");
    not_a_database.extend(1000u64.to_le_bytes());
    not_a_database.extend([7u8; 1000]);

    for (what, bytes) in [
        ("truncated", good[..good.len() - 5].to_vec()),
        ("name length", entry_name),
        ("data length", entry_data),
        ("no manifest", no_manifest),
        ("broken manifest", not_a_database),
    ] {
        let f = t.0.join("bad.vaprof");
        std::fs::write(&f, bytes).unwrap();
        assert!(bundle::import(&st, "p", &f, true).is_err(), "{what}");
        assert_eq!(doc(&st.open_profile("p").unwrap(), "old").row, 0, "{what}");
        assert!(bundle::import(&st, "fresh", &f, false).is_err(), "{what}");
        assert!(!st.exists("fresh"), "{what}");
        assert_eq!(scratch(&st), Vec::<String>::new(), "{what}");
    }
}
