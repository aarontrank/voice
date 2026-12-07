//! Ingestion: resolve, archive, normalize, vectorize, index (§5).

use crate::date;
use crate::doc::Doc;
use crate::error::{io, Error, Result};
use crate::features;
use crate::normalize::{self, Options};
use crate::store::manifest::{DocRecord, Filter};
use crate::store::vectors::Vectors;
use crate::store::{sha256_hex, ProfileStore};
use crate::tagger::Tagger;
use std::path::{Path, PathBuf};

/// Below this, a document still gets archived but is excluded from the profile
/// mean (§5 step 1). Short notes are real writing, but their per-document rates
/// are so noisy that averaging them in adds variance without adding evidence.
pub const MIN_WORDS: u64 = 150;

pub struct IngestOptions {
    pub tags: Vec<String>,
    pub title: Option<String>,
    pub date: Option<String>,
    pub recursive: bool,
    pub exclude: Vec<String>,
    pub dry_run: bool,
    pub normalize: Options,
}

impl Default for IngestOptions {
    fn default() -> Self {
        IngestOptions {
            tags: Vec::new(),
            title: None,
            date: None,
            recursive: false,
            exclude: Vec::new(),
            dry_run: false,
            normalize: Options::default(),
        }
    }
}

#[derive(Debug, Default)]
pub struct IngestReport {
    pub added: Vec<(String, u64)>,
    pub duplicates: Vec<PathBuf>,
    pub too_short: Vec<(PathBuf, u64)>,
    pub skipped: Vec<(PathBuf, String)>,
    /// Populated only under --dry-run, so the extracted features can be
    /// inspected before anything is committed to the archive.
    pub vectors: Vec<(PathBuf, Vec<f32>)>,
}

impl IngestReport {
    pub fn words_added(&self) -> u64 {
        self.added.iter().map(|(_, w)| w).sum()
    }
}

fn is_texty(path: &Path) -> bool {
    crate::extract::is_supported(path)
}

fn excluded(path: &Path, patterns: &[String]) -> bool {
    let s = path.to_string_lossy();
    patterns.iter().any(|p| {
        // Substring match plus a '*' wildcard, which covers the shapes people
        // actually pass (--exclude drafts, --exclude '*.tmp') without pulling in
        // a glob dependency.
        match p.split_once('*') {
            Some((a, b)) => s.contains(a) && s.ends_with(b),
            None => s.contains(p.as_str()),
        }
    })
}

pub fn resolve(inputs: &[PathBuf], opts: &IngestOptions) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for input in inputs {
        if input.is_dir() {
            collect_dir(input, opts, &mut out)?;
        } else if input.is_file() {
            if !excluded(input, &opts.exclude) {
                out.push(input.clone());
            }
        } else {
            return Err(Error::Io(
                std::io::Error::new(std::io::ErrorKind::NotFound, "no such file or directory"),
                input.clone(),
            ));
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn collect_dir(dir: &Path, opts: &IngestOptions, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in io(std::fs::read_dir(dir), dir)? {
        let e = io(e, dir)?;
        let p = e.path();
        if excluded(&p, &opts.exclude) {
            continue;
        }
        if p.is_dir() {
            if opts.recursive {
                collect_dir(&p, opts, out)?;
            }
        } else if is_texty(&p) {
            out.push(p);
        }
    }
    Ok(())
}

/// Ingests one file. Returns None when the document is already archived.
pub(crate) fn ingest_one(
    store: &ProfileStore,
    vectors: &mut Vectors,
    tagger: &Tagger<'_>,
    path: &Path,
    opts: &IngestOptions,
    report: &mut IngestReport,
) -> Result<()> {
    let raw = io(std::fs::read(path), path)?;
    let sha = sha256_hex(&raw);

    if store.manifest.contains(&sha)? {
        report.duplicates.push(path.to_path_buf());
        return Ok(());
    }

    let text = match crate::extract::text_of(path, &raw) {
        Ok(t) => t,
        Err(e) => {
            // Named rather than swallowed: the user needs to know which file to
            // convert and to what.
            report.skipped.push((path.to_path_buf(), e.to_string()));
            return Ok(());
        }
    };

    let norm = normalize::normalize(&text, &opts.normalize);
    let doc = Doc::build(&norm, tagger);
    let words = doc.word_count;
    let too_short = words < MIN_WORDS;

    if opts.dry_run {
        if too_short {
            report.too_short.push((path.to_path_buf(), words));
        } else {
            report
                .vectors
                .push((path.to_path_buf(), features::extract(&doc, tagger)));
            report.added.push((sha, words));
        }
        return Ok(());
    }

    let ext = crate::extract::ext(path).unwrap_or_else(|| "txt".into());
    store.archive(&sha, &ext, &raw, &norm.text)?;
    let ext = ext.clone();

    // Short documents are archived and indexed but carry no vector row: they are
    // kept so a later --rebuild can reconsider them, and so nothing the user
    // handed us is silently discarded.
    let row = if too_short {
        -1
    } else {
        let v = features::extract(&doc, tagger);
        vectors.push(&v) as i64
    };

    let date = opts
        .date
        .clone()
        .filter(|d| date::is_valid(d))
        .unwrap_or_else(|| {
            std::fs::metadata(path)
                .and_then(|m| m.modified())
                .map(date::from_system_time)
                .unwrap_or_else(|_| date::today())
        });

    let title = opts.title.clone().unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    });

    store.manifest.insert(&DocRecord {
        sha: sha.clone(),
        source: path.to_string_lossy().to_string(),
        title,
        tags: opts.tags.clone(),
        date,
        words,
        sentences: doc.sentences.len() as u64,
        added_at: date::today(),
        row,
        too_short,
        ext,
        strip_quotes: opts.normalize.strip_quotes,
        keep_code: opts.normalize.keep_code,
    })?;

    if let Some(record) = store.manifest.get(&sha)? {
        crate::parsed_cache::save(store, &record, &doc)?;
    }
    if too_short {
        report.too_short.push((path.to_path_buf(), words));
    } else {
        report.added.push((sha, words));
    }
    Ok(())
}

pub fn ingest(
    store: &ProfileStore,
    tagger: &Tagger<'_>,
    inputs: &[PathBuf],
    opts: &IngestOptions,
) -> Result<IngestReport> {
    let files = resolve(inputs, opts)?;
    let mut report = IngestReport::default();
    // --dry-run inspects without touching state, so it must not fail merely
    // because the stored matrix predates a registry change -- seeing the new
    // features is exactly what the user asked for.
    let mut vectors = if opts.dry_run {
        Vectors::new(features::schema_version(), features::N_FEATURES)
    } else {
        Vectors::load(
            &store.vectors_path(),
            features::schema_version(),
            features::N_FEATURES,
        )?
    };

    let before = vectors.rows();
    let result = files
        .iter()
        .try_for_each(|path| ingest_one(store, &mut vectors, tagger, path, opts, &mut report));

    // Also when a file failed: the ones before it are already in the manifest.
    if !opts.dry_run && (vectors.rows() > before || !report.too_short.is_empty()) {
        vectors.save(&store.vectors_path())?;
    }
    result.map(|()| report)
}

/// Remembers the date window that `stored_window` gives every later rebuild.
pub fn set_window(store: &ProfileStore, f: &Filter) -> Result<()> {
    let window = serde_json::to_string(&(&f.since, &f.until))?;
    store.manifest.set_meta("date_window", &window)
}

/// The profile's date window, for a writer to rebuild with. It is kept in the
/// manifest because a crash can cut profile.json short; a profile from before
/// that has it copied over here.
pub fn stored_window(store: &ProfileStore) -> Result<Filter> {
    if let Some(window) = store.manifest.meta("date_window")? {
        let (since, until) = serde_json::from_str(&window)?;
        return Ok(Filter {
            since,
            until,
            ..Default::default()
        });
    }
    let p = crate::profile::load(store).map_err(|e| {
        Error::Corrupt(format!(
            "{}: {e}; its date window is unknown, so rebuild with --all-dates, --since or --until",
            store.profile_path().display()
        ))
    })?;
    let window = p.map_or_else(Filter::default, |p| Filter {
        since: p.since,
        until: p.until,
        ..Default::default()
    });
    set_window(store, &window)?;
    Ok(window)
}

/// Re-extracts features for every archived document (§4: the archive is the
/// source of truth, so a registry change costs a rebuild, never data). Word
/// counts are taken again too, so a document can cross `MIN_WORDS` either way.
/// Returns the number of vectors.
pub fn rebuild_vectors(store: &ProfileStore, tagger: &Tagger<'_>) -> Result<usize> {
    let mut docs = store.manifest.list(&Filter {
        include_short: true,
        ..Default::default()
    })?;
    let mut vectors = Vectors::new(features::schema_version(), features::N_FEATURES);

    for d in &mut docs {
        // Rebuild from the *raw* archive, re-running normalization under the
        // options this document was ingested with.
        //
        // Reading the normalized copy instead would be faster and silently
        // wrong: the structure signals (headings, lists, code, link and glyph
        // habits) are observed while cleaning the original and are not
        // recoverable from the cleaned text. An earlier version did exactly
        // that, and every Structure feature reset to zero on rebuild -- with no
        // error, just a profile that quietly stopped describing the author.
        let raw = store.read_raw(&d.sha, &d.ext)?;
        let text = store.read_text(&d.sha, &d.ext)?;
        let norm = crate::normalize::normalize(
            &text,
            &Options {
                strip_quotes: d.strip_quotes,
                keep_code: d.keep_code,
            },
        );
        store.archive(&d.sha, &d.ext, &raw, &norm.text)?;
        let doc = Doc::build(&norm, tagger);
        d.words = doc.word_count;
        d.sentences = doc.sentences.len() as u64;
        d.too_short = d.words < MIN_WORDS;
        d.row = if d.too_short {
            -1
        } else {
            vectors.push(&features::extract(&doc, tagger)) as i64
        };
        crate::parsed_cache::save(store, d, &doc)?;
    }
    // Only now that nothing can fail: a half-renumbered manifest would pair
    // documents with each other's vectors.
    vectors.save(&store.vectors_path())?;
    for d in &docs {
        store.manifest.insert(d)?;
    }
    Ok(vectors.rows())
}

/// The one archived document that a sha prefix or source path names.
pub fn find(store: &ProfileStore, needle: &str) -> Result<DocRecord> {
    let mut matches = store.manifest.resolve(needle)?;
    if matches.is_empty() {
        // A batch stores absolute paths, whatever was typed.
        if let Ok(full) = std::fs::canonicalize(needle) {
            matches = store.manifest.resolve(&full.to_string_lossy())?;
        }
    }
    match &matches[..] {
        [] => Err(Error::Unsupported(format!(
            "no archived document matches '{needle}'; --ls-corpus lists them"
        ))),
        [sha] => store
            .manifest
            .get(sha)?
            .ok_or_else(|| Error::Corrupt("manifest lost a row mid-operation".into())),
        many => Err(Error::Unsupported(format!(
            "'{needle}' matches {} documents; name one by a longer sha prefix (--ls-corpus)",
            many.len()
        ))),
    }
}

/// Removes a document and compacts the matrix so row indices stay dense.
pub fn forget(store: &ProfileStore, needle: &str) -> Result<String> {
    let rec = find(store, needle)?;
    let mut vectors = Vectors::load(
        &store.vectors_path(),
        features::schema_version(),
        features::N_FEATURES,
    )?;
    if rec.row >= 0 {
        let mapping = vectors.compact(&[rec.row as usize]);
        store.forget(&rec.sha, &rec.ext)?;
        store.manifest.remap_rows(&mapping)?;
        vectors.save(&store.vectors_path())?;
    } else {
        store.forget(&rec.sha, &rec.ext)?;
    }
    Ok(rec.sha)
}
