//! Paths, profile directories, and the archive.
//!
//! Every filesystem read and write in the tool goes through this module (§13.8),
//! which is what keeps `--data-dir` honest and lets tests point the whole store
//! at a temp directory.

pub mod manifest;
pub mod vectors;

use crate::error::{io, Error, Result};
use manifest::Manifest;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const ENV_HOME: &str = "VOICE_ANALYZER_HOME";

pub fn default_root() -> PathBuf {
    if let Ok(p) = std::env::var(ENV_HOME) {
        return PathBuf::from(p);
    }
    if let Ok(x) = std::env::var("XDG_DATA_HOME") {
        if !x.is_empty() {
            return PathBuf::from(x).join("voice_analyzer");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".voice_analyzer")
}

#[cfg(unix)]
fn restrict(path: &Path, mode: u32) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let perms = std::fs::Permissions::from_mode(mode);
    io(std::fs::set_permissions(path, perms), path)
}

#[cfg(not(unix))]
fn restrict(_path: &Path, _mode: u32) -> Result<()> {
    Ok(())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let d = h.finalize();
    let mut s = String::with_capacity(64);
    for b in d {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn open(root: Option<PathBuf>) -> Result<Store> {
        let root = root.unwrap_or_else(default_root);
        io(std::fs::create_dir_all(&root), &root)?;
        // The corpus is someone's complete personal writing (§15).
        restrict(&root, 0o700)?;
        let p = root.join("profiles");
        io(std::fs::create_dir_all(&p), &p)?;
        Ok(Store { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn profiles_dir(&self) -> PathBuf {
        self.root.join("profiles")
    }

    pub fn profile_dir(&self, name: &str) -> PathBuf {
        self.profiles_dir().join(name)
    }

    pub fn exists(&self, name: &str) -> bool {
        self.profile_dir(name).join("manifest.sqlite").exists()
    }

    pub fn list_profiles(&self) -> Result<Vec<String>> {
        let dir = self.profiles_dir();
        let mut out = Vec::new();
        if !dir.exists() {
            return Ok(out);
        }
        for e in io(std::fs::read_dir(&dir), &dir)? {
            let e = io(e, &dir)?;
            if e.path().join("manifest.sqlite").exists() {
                if let Some(n) = e.file_name().to_str() {
                    out.push(n.to_string());
                }
            }
        }
        out.sort();
        Ok(out)
    }

    /// Profile names become directory names, so they must not be able to escape
    /// the profiles directory or collide with the store's own files.
    pub fn validate_name(name: &str) -> Result<()> {
        let ok = !name.is_empty()
            && name.len() <= 64
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
            && !name.starts_with('.')
            && name != ".."
            && name != ".";
        if ok {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "profile name '{name}': use letters, digits, '-', '_' or '.', up to 64 characters"
            )))
        }
    }

    pub fn create_profile(&self, name: &str) -> Result<ProfileStore> {
        Self::validate_name(name)?;
        if self.exists(name) {
            return Err(Error::ProfileExists(name.to_string()));
        }
        let dir = self.profile_dir(name);
        for sub in ["corpus/raw", "corpus/norm", "versions"] {
            let p = dir.join(sub);
            io(std::fs::create_dir_all(&p), &p)?;
        }
        restrict(&dir, 0o700)?;
        ProfileStore::open(name, dir)
    }

    pub fn open_profile(&self, name: &str) -> Result<ProfileStore> {
        Self::validate_name(name)?;
        if !self.exists(name) {
            return Err(Error::NoSuchProfile(name.to_string()));
        }
        ProfileStore::open(name, self.profile_dir(name))
    }

    pub fn delete_profile(&self, name: &str) -> Result<()> {
        Self::validate_name(name)?;
        if !self.exists(name) {
            return Err(Error::NoSuchProfile(name.to_string()));
        }
        let dir = self.profile_dir(name);
        io(std::fs::remove_dir_all(&dir), &dir)
    }
}

pub struct ProfileStore {
    pub name: String,
    pub dir: PathBuf,
    pub manifest: Manifest,
}

impl ProfileStore {
    fn open(name: &str, dir: PathBuf) -> Result<ProfileStore> {
        for sub in ["corpus/raw", "corpus/norm", "versions"] {
            let p = dir.join(sub);
            io(std::fs::create_dir_all(&p), &p)?;
        }
        let manifest = Manifest::open(&dir.join("manifest.sqlite"))?;
        Ok(ProfileStore {
            name: name.to_string(),
            dir,
            manifest,
        })
    }

    pub fn vectors_path(&self) -> PathBuf {
        self.dir.join("vectors.bin")
    }

    pub fn profile_path(&self) -> PathBuf {
        self.dir.join("profile.json")
    }

    pub fn raw_path(&self, sha: &str, ext: &str) -> PathBuf {
        let name = if ext.is_empty() {
            sha.to_string()
        } else {
            format!("{sha}.{ext}")
        };
        self.dir.join("corpus/raw").join(name)
    }

    pub fn norm_path(&self, sha: &str) -> PathBuf {
        self.dir.join("corpus/norm").join(format!("{sha}.txt"))
    }

    /// Archives the original bytes before anything is transformed (§5 step 3).
    /// The archive is the source of truth: every derived artifact can be
    /// rebuilt from it, which is what makes the feature registry free to change.
    pub fn archive(&self, sha: &str, ext: &str, raw: &[u8], normalized: &str) -> Result<()> {
        let rp = self.raw_path(sha, ext);
        // A writer killed mid-copy leaves a short file under the right name.
        if std::fs::metadata(&rp).map_or(true, |m| m.len() != raw.len() as u64) {
            io(std::fs::write(&rp, raw), &rp)?;
            restrict(&rp, 0o600)?;
        }
        let np = self.norm_path(sha);
        io(std::fs::write(&np, normalized), &np)?;
        restrict(&np, 0o600)?;
        Ok(())
    }

    pub fn read_norm(&self, sha: &str) -> Result<String> {
        let p = self.norm_path(sha);
        io(std::fs::read_to_string(&p), &p)
    }

    pub fn read_raw(&self, sha: &str, ext: &str) -> Result<Vec<u8>> {
        let p = self.raw_path(sha, ext);
        io(std::fs::read(&p), &p)
    }

    /// The prose of an archived document, re-extracted from the original bytes.
    ///
    /// Every caller that rebuilds from the archive goes through here. They used
    /// to each do their own `from_utf8_lossy`, which was silently wrong the
    /// moment the archive could hold a .docx or a .pdf: the rebuild would feed
    /// zip container bytes to the tokenizer and produce a profile of binary
    /// noise, with no error anywhere.
    pub fn read_text(&self, sha: &str, ext: &str) -> Result<String> {
        let raw = self.read_raw(sha, ext)?;
        let name = format!("{sha}.{ext}");
        crate::extract::text_of(std::path::Path::new(&name), &raw)
    }

    /// The manifest goes first: a record whose original is gone would make every
    /// later rebuild fail.
    pub fn forget(&self, sha: &str, ext: &str) -> Result<()> {
        self.manifest.remove(sha)?;
        let _ = std::fs::remove_file(self.raw_path(sha, ext));
        let _ = std::fs::remove_file(self.norm_path(sha));
        let cache = self.dir.join("cache");
        if cache.exists() {
            for entry in io(std::fs::read_dir(&cache), &cache)? {
                let entry = io(entry, &cache)?;
                if entry
                    .file_name()
                    .to_string_lossy()
                    .contains(&format!("{sha}-"))
                {
                    io(std::fs::remove_file(entry.path()), &entry.path())?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "va-store-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        (Store::open(Some(dir.clone())).unwrap(), dir)
    }

    #[test]
    fn sha_is_content_addressed() {
        assert_eq!(sha256_hex(b"abc").len(), 64);
        assert_eq!(sha256_hex(b"abc"), sha256_hex(b"abc"));
        assert_ne!(sha256_hex(b"abc"), sha256_hex(b"abd"));
    }

    #[test]
    fn rejects_path_traversal_in_profile_names() {
        assert!(Store::validate_name("aaron").is_ok());
        assert!(Store::validate_name("aaron-work_2").is_ok());
        assert!(Store::validate_name("..").is_err());
        assert!(Store::validate_name("../etc").is_err());
        assert!(Store::validate_name("a/b").is_err());
        assert!(Store::validate_name("").is_err());
        assert!(Store::validate_name(".hidden").is_err());
    }

    #[test]
    fn profile_lifecycle() {
        let (s, dir) = temp_store();
        assert!(s.list_profiles().unwrap().is_empty());
        let p = s.create_profile("test").unwrap();
        assert!(p.dir.join("corpus/raw").exists());
        assert_eq!(s.list_profiles().unwrap(), vec!["test"]);
        assert!(matches!(
            s.create_profile("test"),
            Err(Error::ProfileExists(_))
        ));
        assert!(matches!(
            s.open_profile("missing"),
            Err(Error::NoSuchProfile(_))
        ));
        s.delete_profile("test").unwrap();
        assert!(s.list_profiles().unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn archive_preserves_raw_bytes() {
        let (s, dir) = temp_store();
        let p = s.create_profile("arch").unwrap();
        let raw = b"# Title\n\nSome *text*.";
        let sha = sha256_hex(raw);
        p.archive(&sha, "md", raw, "Some text.").unwrap();
        assert_eq!(p.read_raw(&sha, "md").unwrap(), raw);
        assert_eq!(p.read_norm(&sha).unwrap(), "Some text.");
        std::fs::remove_dir_all(&dir).ok();
    }
}
