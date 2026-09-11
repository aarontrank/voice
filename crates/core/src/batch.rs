//! Staged, recoverable corpus transactions. Live state changes only after validation.
use crate::{
    background, calibrate,
    error::{io, Error, Result},
    ingest, profile,
    store::{manifest::Filter, Store},
    tagger,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub path: PathBuf,
    #[serde(default)]
    pub tags: Vec<String>,
    pub title: Option<String>,
    pub date: Option<String>,
    /// Stable book/work identifier for grouped evaluation.
    pub group: Option<String>,
    #[serde(default = "yes")]
    pub strip_quotes: bool,
    #[serde(default)]
    pub keep_code: bool,
}
fn yes() -> bool {
    true
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    #[serde(default)]
    pub documents: Vec<Document>,
    #[serde(default)]
    pub remove: Vec<String>,
    pub default_register: Option<String>,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub changed: usize,
    pub unchanged: usize,
    pub removed: usize,
    pub dry_run: bool,
    pub rebuilt: bool,
}

/// Shared by CLI writers. A crash leaves a lock requiring explicit recovery;
/// never silently admit a second writer while the first might still be alive.
pub struct Lock(PathBuf);
impl Lock {
    pub fn acquire(st: &Store, name: &str) -> Result<Self> {
        Store::validate_name(name)?;
        let journal = st.root().join(format!("{name}.batch-journal.json"));
        if journal.exists() {
            return Err(Error::Unsupported(format!(
                "unfinished batch journal {}; recover it before writing",
                journal.display()
            )));
        }
        let path = st.root().join(format!("{name}.writer-lock"));
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)
            .map_err(|e| Error::Unsupported(format!("cannot acquire {}: {e}; another writer may be active. If a writer crashed, inspect the batch journal before removing this lock",path.display())))?;
        use std::io::Write;
        io(writeln!(f, "{}", std::process::id()), &path)?;
        Ok(Self(path))
    }
}
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    io(std::fs::create_dir_all(to), to)?;
    for e in io(std::fs::read_dir(from), from)? {
        let e = io(e, from)?;
        let src = e.path();
        let dest = to.join(e.file_name());
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.ends_with("-wal") || name.ends_with("-shm") {
            continue;
        }
        if src.is_dir() {
            copy_tree(&src, &dest)?;
        } else {
            io(std::fs::copy(&src, &dest), &dest)?;
        }
    }
    Ok(())
}
struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn plan(st: &Store, name: &str, batch: &Batch, dry: bool) -> Result<Report> {
    let ps = if st.exists(name) {
        Some(st.open_profile(name)?)
    } else {
        None
    };
    let mut removed = std::collections::HashSet::new();
    for needle in &batch.remove {
        let matches = match &ps {
            Some(p) => p.manifest.resolve(needle)?,
            None => vec![],
        };
        if matches.len() != 1 {
            return Err(Error::Unsupported(format!(
                "remove selector '{needle}' matched {} documents; expected one",
                matches.len()
            )));
        }
        if !removed.insert(matches[0].clone()) {
            return Err(Error::Unsupported("duplicate removal in batch".into()));
        }
    }
    let mut report = Report {
        changed: 0,
        unchanged: 0,
        removed: removed.len(),
        dry_run: dry,
        rebuilt: false,
    };
    for d in &batch.documents {
        let sha = crate::store::sha256_hex(&io(std::fs::read(&d.path), &d.path)?);
        let old = match &ps {
            Some(p) => p.manifest.get(&sha)?,
            None => None,
        };
        let same = if let (Some(old), Some(ps)) = (old, &ps) {
            !removed.contains(&sha)
                && old.source == d.path.to_string_lossy()
                && old.tags == d.tags
                && old.title
                    == d.title.clone().unwrap_or_else(|| {
                        d.path.file_stem().unwrap().to_string_lossy().into_owned()
                    })
                && d.date.as_ref().is_none_or(|date| date == &old.date)
                && old.strip_quotes == d.strip_quotes
                && old.keep_code == d.keep_code
                && ps
                    .manifest
                    .meta(&format!("group:{sha}"))?
                    .unwrap_or_default()
                    == d.group.clone().unwrap_or_default()
        } else {
            false
        };
        if same {
            report.unchanged += 1;
        } else {
            report.changed += 1;
        }
    }
    Ok(report)
}

pub fn run(
    st: &Store,
    name: &str,
    path: &Path,
    dry: bool,
    seed: u64,
    quiet: bool,
) -> Result<Report> {
    Store::validate_name(name)?;
    let mut batch: Batch = serde_json::from_slice(&io(std::fs::read(path), path)?)?;
    let mut paths = std::collections::HashSet::new();
    let mut hashes = std::collections::HashSet::new();
    // Preflight every file before any corpus write, resolving relative paths at the manifest.
    for d in &mut batch.documents {
        if d.path.is_relative() {
            d.path = path.parent().unwrap_or(Path::new(".")).join(&d.path);
        }
        d.path = io(std::fs::canonicalize(&d.path), &d.path)?;
        if !paths.insert(d.path.clone()) {
            return Err(Error::Unsupported("duplicate path in batch".into()));
        }
        if let Some(date) = &d.date {
            if !crate::date::is_valid(date) {
                return Err(Error::Unsupported(format!("invalid date {date}")));
            }
        }
        if d.tags.iter().any(|s| s.is_empty() || s.contains(',')) {
            return Err(Error::Unsupported(
                "tags must be nonempty and cannot contain commas".into(),
            ));
        }
        let raw = io(std::fs::read(&d.path), &d.path)?;
        crate::extract::text_of(&d.path, &raw)?;
        let sha = crate::store::sha256_hex(&raw);
        if !hashes.insert(sha) {
            return Err(Error::Unsupported(
                "duplicate content in batch; each content hash has one metadata record".into(),
            ));
        }
    }
    let _lock = if dry {
        None
    } else {
        Some(Lock::acquire(st, name)?)
    };
    let planned = plan(st, name, &batch, dry)?;
    if dry || (planned.changed == 0 && planned.removed == 0 && batch.default_register.is_none()) {
        return Ok(planned);
    }
    if planned.changed == 0 && planned.removed == 0 && st.exists(name) {
        let live = st.open_profile(name)?;
        if batch.default_register.as_ref() == live.manifest.meta("default_register")?.as_ref() {
            return Ok(planned);
        }
    }
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let stage = Stage(
        st.root()
            .join(format!(".batch-{}-{nonce}", std::process::id())),
    );
    let scratch = Store::open(Some(stage.0.clone()))?;
    if st.exists(name) {
        let live = st.open_profile(name)?;
        live.manifest.checkpoint()?;
        drop(live);
        copy_tree(&st.profile_dir(name), &scratch.profile_dir(name))?;
    } else {
        drop(scratch.create_profile(name)?);
    }
    let ps = scratch.open_profile(name)?;
    let tg = tagger::embedded();
    let mut report = Report {
        changed: 0,
        unchanged: 0,
        removed: 0,
        dry_run: false,
        rebuilt: false,
    };
    for needle in &batch.remove {
        ingest::forget(&ps, needle)?;
        report.removed += 1;
    }
    // Finish all removals first, then hold one matrix for all additions.
    for d in &batch.documents {
        let sha = crate::store::sha256_hex(&io(std::fs::read(&d.path), &d.path)?);
        let source = d.path.to_string_lossy();
        for old in ps.manifest.list(&Filter {
            include_short: true,
            ..Default::default()
        })? {
            if (old.source == source && old.sha != sha)
                || (old.sha == sha
                    && (old.strip_quotes != d.strip_quotes || old.keep_code != d.keep_code))
            {
                ingest::forget(&ps, &old.sha)?;
                report.removed += 1;
            }
        }
    }
    let mut vectors = crate::store::vectors::Vectors::load(
        &ps.vectors_path(),
        crate::features::schema_version(),
        crate::features::N_FEATURES,
    )?;
    let mut added = false;
    for (i, d) in batch.documents.iter().enumerate() {
        if !quiet {
            eprintln!(
                "document {}/{}: {}",
                i + 1,
                batch.documents.len(),
                d.path.display()
            );
        }
        let sha = crate::store::sha256_hex(&io(std::fs::read(&d.path), &d.path)?);
        let source = d.path.to_string_lossy().to_string();
        let old = ps.manifest.get(&sha)?;
        let opts = ingest::IngestOptions {
            tags: d.tags.clone(),
            title: d.title.clone(),
            date: d.date.clone(),
            normalize: crate::normalize::Options {
                strip_quotes: d.strip_quotes,
                keep_code: d.keep_code,
            },
            ..Default::default()
        };
        if old.is_none() {
            let mut r = ingest::IngestReport::default();
            ingest::ingest_one(&ps, &mut vectors, &tg, &d.path, &opts, &mut r)?;
            added = true;
            if !r.skipped.is_empty() {
                return Err(Error::Unsupported(format!("file skipped: {:?}", r.skipped)));
            }
            report.changed += 1;
        }
        let mut rec = ps
            .manifest
            .get(&sha)?
            .ok_or_else(|| Error::Corrupt("missing ingested record".into()))?;
        let title = d
            .title
            .clone()
            .unwrap_or_else(|| d.path.file_stem().unwrap().to_string_lossy().into_owned());
        let group_key = format!("group:{sha}");
        let group = d.group.clone().unwrap_or_default();
        let metadata_changed = rec.tags != d.tags
            || rec.title != title
            || rec.source != source
            || d.date.as_ref().is_some_and(|x| *x != rec.date)
            || ps.manifest.meta(&group_key)?.unwrap_or_default() != group;
        if old.is_some() {
            if metadata_changed {
                report.changed += 1;
            } else {
                report.unchanged += 1;
            }
        }
        rec.tags = d.tags.clone();
        rec.title = title;
        rec.source = source;
        if let Some(date) = &d.date {
            rec.date = date.clone();
        }
        ps.manifest.insert(&rec)?;
        ps.manifest.set_meta(&group_key, &group)?;
    }
    if added {
        vectors.save(&ps.vectors_path())?;
    }
    let current_setting = ps.manifest.meta("default_register")?;
    let setting_changed = batch
        .default_register
        .as_ref()
        .is_some_and(|t| current_setting.as_ref() != Some(t));
    if report.changed == 0 && report.removed == 0 && !setting_changed {
        return Ok(report);
    }
    if report.changed > 0 || report.removed > 0 {
        if !quiet {
            eprintln!("rebuilding once, then calibrating whole profile and registers...");
        }
        let bg = background::Background::load(st.root())?;
        profile::rebuild_full(&ps, &Filter::default(), &bg, &tg)?;
        calibrate::recalibrate(&ps, &Filter::default(), &bg, seed)?;
        report.rebuilt = true;
    }
    if let Some(t) = batch.default_register {
        let p = profile::load(&ps)?;
        if t != "whole" && t != "auto" && !p.as_ref().is_some_and(|p| p.register(&t).is_some()) {
            return Err(Error::Unsupported(format!(
                "default register {t} is not ready"
            )));
        }
        ps.manifest.set_meta("default_register", &t)?;
    }
    ps.manifest.checkpoint()?;
    drop(ps);
    let live = st.profile_dir(name);
    let prepared = scratch.profile_dir(name);
    let backup = st.root().join(format!(".batch-backup-{name}-{nonce}"));
    let journal = st.root().join(format!("{name}.batch-journal.json"));
    io(
        std::fs::write(
            &journal,
            serde_json::to_vec(
                &serde_json::json!({"live":live,"backup":backup,"prepared":prepared}),
            )?,
        ),
        &journal,
    )?;
    let had_live = live.exists();
    // Once journaled, retain prepared data on failure for explicit recovery.
    std::mem::forget(stage);
    if had_live {
        io(std::fs::rename(&live, &backup), &live)?;
    }
    if let Err(e) = std::fs::rename(&prepared, &live) {
        if had_live {
            let _ = std::fs::rename(&backup, &live);
        }
        return Err(Error::Io(e, live));
    }
    if had_live {
        io(std::fs::remove_dir_all(&backup), &backup)?;
    }
    io(std::fs::remove_file(&journal), &journal)?;
    if let Some(parent) = prepared.parent() {
        let _ = std::fs::remove_dir(parent);
        if let Some(stage_root) = parent.parent() {
            let _ = std::fs::remove_dir(stage_root);
        }
    }
    Ok(report)
}
