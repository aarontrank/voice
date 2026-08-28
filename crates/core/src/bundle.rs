//! Profile export and import.
//!
//! A minimal container rather than tar or zip: the whole format is a length-
//! prefixed list of (path, bytes), which is a few dozen lines and no dependency.
//! Nothing here needs the features a real archive format exists to provide.

use crate::error::{io, Error, Result};
use crate::store::{ProfileStore, Store};
use std::path::{Path, PathBuf};

const MAGIC: [u8; 8] = *b"VAPROF\0\x01";

/// Artifacts that define a profile. The corpus is separate and optional: it is
/// the bulk of the size, and it is someone's personal writing (§15).
const CORE_FILES: &[&str] = &[
    "profile.json",
    "calibration.json",
    "vectors.bin",
    "manifest.sqlite",
    "verbatim.bin",
];

fn push_entry(out: &mut Vec<u8>, name: &str, data: &[u8]) {
    out.extend_from_slice(&(name.len() as u32).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
}

fn collect_corpus(dir: &Path, prefix: &str, out: &mut Vec<(String, Vec<u8>)>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    let mut names: Vec<PathBuf> = Vec::new();
    for e in io(std::fs::read_dir(dir), dir)? {
        names.push(io(e, dir)?.path());
    }
    // Sorted so the same profile always exports byte-identically.
    names.sort();
    for p in names {
        if p.is_file() {
            if let Some(f) = p.file_name().and_then(|f| f.to_str()) {
                let data = io(std::fs::read(&p), &p)?;
                out.push((format!("{prefix}/{f}"), data));
            }
        }
    }
    Ok(())
}

pub fn export(store: &ProfileStore, dest: &Path, with_corpus: bool) -> Result<(usize, u64)> {
    // Without this the manifest exports empty: see Manifest::checkpoint.
    store.manifest.checkpoint()?;
    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
    for f in CORE_FILES {
        let p = store.dir.join(f);
        if p.exists() {
            entries.push((f.to_string(), io(std::fs::read(&p), &p)?));
        }
    }
    if with_corpus {
        collect_corpus(&store.dir.join("corpus/raw"), "corpus/raw", &mut entries)?;
        collect_corpus(&store.dir.join("corpus/norm"), "corpus/norm", &mut entries)?;
    }

    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, data) in &entries {
        push_entry(&mut out, name, data);
    }
    let bytes = out.len() as u64;
    io(std::fs::write(dest, &out), dest)?;
    Ok((entries.len(), bytes))
}

pub fn import(store: &Store, name: &str, src: &Path, overwrite: bool) -> Result<usize> {
    Store::validate_name(name)?;
    if store.exists(name) && !overwrite {
        return Err(Error::ProfileExists(name.to_string()));
    }
    let data = io(std::fs::read(src), src)?;
    if data.len() < 12 || data[..8] != MAGIC {
        return Err(Error::Corrupt(format!(
            "{} is not a voice_analyzer profile bundle",
            src.display()
        )));
    }
    let count = u32::from_le_bytes(data[8..12].try_into().unwrap_or_default()) as usize;

    // Only the directory layout is needed, and the SQLite handle must not be
    // held while the file is replaced: creating the profile opens a connection
    // to a fresh empty manifest, and SQLite flushes that empty database over the
    // imported one when the handle drops. The bundle then imports "successfully"
    // into a profile with zero documents.
    let dir = store.profile_dir(name);
    for sub in ["corpus/raw", "corpus/norm", "versions"] {
        let p = dir.join(sub);
        io(std::fs::create_dir_all(&p), &p)?;
    }

    let mut off = 12usize;
    let mut written = 0usize;
    for _ in 0..count {
        if off + 4 > data.len() {
            return Err(Error::Corrupt("bundle truncated in an entry header".into()));
        }
        let nlen = u32::from_le_bytes(data[off..off + 4].try_into().unwrap_or_default()) as usize;
        off += 4;
        if off + nlen + 8 > data.len() {
            return Err(Error::Corrupt("bundle truncated in an entry name".into()));
        }
        let entry = String::from_utf8_lossy(&data[off..off + nlen]).into_owned();
        off += nlen;
        let dlen =
            u64::from_le_bytes(data[off..off + 8].try_into().unwrap_or_default()) as usize;
        off += 8;
        if off + dlen > data.len() {
            return Err(Error::Corrupt("bundle truncated in entry data".into()));
        }
        let body = &data[off..off + dlen];
        off += dlen;

        // Entry names come from a file, so they are untrusted: a bundle must not
        // be able to write outside the profile directory it claims to describe.
        if entry.contains("..") || entry.starts_with('/') || entry.contains('\\') {
            return Err(Error::Corrupt(format!(
                "bundle contains an unsafe path: {entry}"
            )));
        }
        let dest = dir.join(&entry);
        if let Some(parent) = dest.parent() {
            io(std::fs::create_dir_all(parent), parent)?;
        }
        io(std::fs::write(&dest, body), &dest)?;
        written += 1;
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsafe_paths() {
        let dir = std::env::temp_dir().join(format!("va-bundle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::open(Some(dir.clone())).unwrap();

        let mut evil = Vec::new();
        evil.extend_from_slice(&MAGIC);
        evil.extend_from_slice(&1u32.to_le_bytes());
        push_entry(&mut evil, "../../escaped.txt", b"nope");
        let f = dir.join("evil.vaprof");
        std::fs::write(&f, &evil).unwrap();

        let err = import(&store, "victim", &f, false).unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(ref m) if m.contains("unsafe path")),
            "got {err:?}"
        );
        assert!(!dir.join("escaped.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_a_file_that_is_not_a_bundle() {
        let dir = std::env::temp_dir().join(format!("va-bundle2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::open(Some(dir.clone())).unwrap();
        let f = dir.join("random.vaprof");
        std::fs::write(&f, b"not a bundle at all").unwrap();
        assert!(matches!(
            import(&store, "x", &f, false),
            Err(Error::Corrupt(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
