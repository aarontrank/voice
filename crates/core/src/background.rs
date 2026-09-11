//! The background corpus (§7.4).
//!
//! Three things depend on having a sample of "how people write in general":
//! z-scoring for Burrows's Delta (§8.1), keyness expectations (§6.8), and the
//! impostor pool (§8.3). All three degrade quietly if the background is thin or
//! single-genre — the scores stay plausible-looking while meaning less — which
//! is why `--background-stats` reports against explicit adequacy targets rather
//! than leaving the user to guess.

use crate::error::{io, Error, Result};
use crate::features;
use crate::store::vectors::Vectors;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Per-feature reference statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackgroundStats {
    pub schema_version: u64,
    pub source: String,
    pub built_at: String,
    pub docs: usize,
    pub words: u64,
    /// How many distinct authors the source is believed to contain. §7.4 puts
    /// this above word count in importance: per-feature `sd` needs cross-author
    /// spread to mean anything, and the impostor pool needs genuine variety or
    /// §8.3 degenerates into "closer to Aaron than to the same three writers".
    pub authors: usize,
    pub mean: Vec<f32>,
    pub sd: Vec<f32>,
    /// The most frequent phrases as text, for finding anti-phrases: things
    /// people write constantly that this author never does. The hashed table
    /// answers "how often does this phrase occur" but cannot enumerate, so the
    /// common head is kept as strings.
    #[serde(default)]
    pub common: Vec<(String, u32)>,
}

pub struct Background {
    pub stats: BackgroundStats,
    pub impostors: Vectors,
    /// How often phrases occur in writing generally (§6.8). Empty when the
    /// background predates the table; keyness then simply reports nothing
    /// rather than inventing expectations.
    pub phrases: crate::phrases::PhraseTable,
    /// True when this is the corpus shipped with the tool rather than one the
    /// user built from their own reading (D4). Reports say so.
    pub is_bootstrap: bool,
}

#[cfg(feature = "embedded-background")]
static BOOTSTRAP_STATS: &str = include_str!("../../../assets/background_stats.json");
#[cfg(feature = "embedded-background")]
static BOOTSTRAP_IMPOSTORS: &[u8] = include_bytes!("../../../assets/background_impostors.bin");
#[cfg(feature = "embedded-background")]
static BOOTSTRAP_PHRASES: &[u8] = include_bytes!("../../../assets/background_phrases.bin");

fn stats_path(root: &Path) -> PathBuf {
    root.join("background").join("stats.json")
}

fn impostors_path(root: &Path) -> PathBuf {
    root.join("background").join("impostors.bin")
}

fn phrases_path(root: &Path) -> PathBuf {
    root.join("background").join("phrases.bin")
}

impl Background {
    /// Prefers a user-built background; falls back to the bootstrap.
    pub fn load(root: &Path) -> Result<Background> {
        let sp = stats_path(root);
        if sp.exists() {
            let text = io(std::fs::read_to_string(&sp), &sp)?;
            let stats: BackgroundStats = serde_json::from_str(&text)?;
            let current = features::schema_version();
            if stats.schema_version != current {
                return Err(Error::SchemaMismatch {
                    stored: stats.schema_version,
                    current,
                });
            }
            let impostors = Vectors::load(&impostors_path(root), current, features::N_FEATURES)?;
            let phrases = std::fs::read(phrases_path(root))
                .ok()
                .and_then(|b| crate::phrases::PhraseTable::from_bytes(&b))
                .unwrap_or_default();
            return Ok(Background {
                stats,
                impostors,
                phrases,
                is_bootstrap: false,
            });
        }
        Self::bootstrap()
    }

    #[cfg(feature = "embedded-background")]
    pub fn bootstrap() -> Result<Background> {
        let mut stats: BackgroundStats = serde_json::from_str(BOOTSTRAP_STATS)?;
        // The treebanks label documents, not verified author identities.
        stats.authors = 0;
        let current = features::schema_version();
        if stats.schema_version != current {
            return Err(Error::SchemaMismatch {
                stored: stats.schema_version,
                current,
            });
        }
        let impostors = Vectors::from_bytes(BOOTSTRAP_IMPOSTORS, current, features::N_FEATURES)?;
        let phrases =
            crate::phrases::PhraseTable::from_bytes(BOOTSTRAP_PHRASES).unwrap_or_default();
        Ok(Background {
            stats,
            impostors,
            phrases,
            is_bootstrap: true,
        })
    }

    #[cfg(not(feature = "embedded-background"))]
    pub fn bootstrap() -> Result<Background> {
        Err(Error::Unsupported(
            "no background corpus: build one with --build-background <dir> (§7.4)".into(),
        ))
    }

    /// Standard deviations are floored before use. A feature that happens to be
    /// near-constant across the background would otherwise divide a small
    /// difference by a near-zero denominator and dominate the whole distance.
    pub fn z(&self, feature: usize, value: f32) -> f32 {
        let m = self.stats.mean.get(feature).copied().unwrap_or(0.0);
        let s = self.stats.sd.get(feature).copied().unwrap_or(0.0);
        let denom = s.max(1e-4);
        (value - m) / denom
    }

    pub fn adequacy(&self) -> Vec<String> {
        let mut notes = Vec::new();
        if self.is_bootstrap {
            notes.push(
                "using the bootstrap corpus shipped with the tool; scores are provisional \
                 until you build a suitable independent reference corpus (--build-background). \
                 Its document count does not establish author diversity; modern web prose is not a validated literary reference"
                    .into(),
            );
        }
        if self.stats.docs < 200 {
            notes.push(format!("{} documents, target 200+", self.stats.docs));
        }
        if self.stats.words < 2_000_000 {
            notes.push(format!("{} words, target 2,000,000+", self.stats.words));
        }
        if self.stats.authors == 0 {
            notes.push(
                "distinct author count unknown; directory imports do not supply author identities"
                    .into(),
            );
        } else if self.stats.authors < 20 {
            notes.push(format!(
                "{} distinct authors, target 20+ — this matters more than word count",
                self.stats.authors
            ));
        }
        notes
    }
}

/// Builds background statistics from a set of already-extracted vectors.
pub fn build(source: &str, authors: usize, words: u64, vectors: &Vectors) -> BackgroundStats {
    let n = vectors.rows();
    let cols = features::N_FEATURES;
    let mut mean = vec![0.0f32; cols];
    let mut sd = vec![0.0f32; cols];

    if n > 0 {
        for c in 0..cols {
            let mut sum = 0.0f64;
            for r in 0..n {
                sum += vectors
                    .row(r)
                    .and_then(|v| v.get(c))
                    .copied()
                    .unwrap_or(0.0) as f64;
            }
            let m = sum / n as f64;
            let mut var = 0.0f64;
            for r in 0..n {
                let x = vectors
                    .row(r)
                    .and_then(|v| v.get(c))
                    .copied()
                    .unwrap_or(0.0) as f64;
                var += (x - m) * (x - m);
            }
            let v = if n > 1 { var / (n - 1) as f64 } else { 0.0 };
            mean[c] = m as f32;
            sd[c] = v.sqrt() as f32;
        }
    }

    BackgroundStats {
        schema_version: features::schema_version(),
        source: source.to_string(),
        built_at: crate::date::today(),
        docs: n,
        words,
        authors,
        mean,
        sd,
        common: Vec::new(),
    }
}

pub fn save(
    root: &Path,
    stats: &BackgroundStats,
    impostors: &Vectors,
    phrases: &crate::phrases::PhraseTable,
) -> Result<()> {
    let dir = root.join("background");
    io(std::fs::create_dir_all(&dir), &dir)?;
    let sp = stats_path(root);
    io(
        std::fs::write(&sp, serde_json::to_string_pretty(stats)?),
        &sp,
    )?;
    impostors.save(&impostors_path(root))?;
    let pp = phrases_path(root);
    io(std::fs::write(&pp, phrases.to_bytes()), &pp)
}

/// Extracts vectors for a set of documents. Documents below the ingest floor are
/// skipped: their per-document rates are too noisy to contribute a useful row to
/// a reference distribution.
pub struct BuiltCorpus {
    pub vectors: Vectors,
    pub words: u64,
    pub skipped: usize,
    pub phrases: std::collections::HashMap<String, u32>,
    pub phrase_total: u64,
    pub docs: u32,
}

pub fn vectors_from_texts<I: IntoIterator<Item = String>>(
    texts: I,
    tagger: &crate::tagger::Tagger<'_>,
) -> BuiltCorpus {
    let mut vectors = Vectors::new(features::schema_version(), features::N_FEATURES);
    let mut words = 0u64;
    let mut skipped = 0usize;
    let mut phrases: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut phrase_total = 0u64;
    let mut docs = 0u32;
    let opts = crate::normalize::Options::default();
    for text in texts {
        let doc = crate::doc::Doc::from_raw(&text, &opts, tagger);
        if doc.word_count < crate::ingest::MIN_WORDS {
            skipped += 1;
            continue;
        }
        words += doc.word_count;
        docs += 1;
        for (k, v) in crate::phrases::ngrams_of_doc(&doc) {
            *phrases.entry(k).or_insert(0) += v;
            phrase_total += v as u64;
        }
        vectors.push(&features::extract(&doc, tagger));
    }
    BuiltCorpus {
        vectors,
        words,
        skipped,
        phrases,
        phrase_total,
        docs,
    }
}

/// Reads every text file under `dir` (recursively) as one background document.
pub fn read_dir_texts(dir: &Path) -> Result<Vec<String>> {
    let mut paths = Vec::new();
    collect(dir, &mut paths)?;
    paths.sort();
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        if let Ok(bytes) = std::fs::read(&p) {
            if let Ok(s) = crate::extract::text_of(&p, &bytes) {
                out.push(s);
            }
        }
    }
    Ok(out)
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in io(std::fs::read_dir(dir), dir)? {
        let p = io(e, dir)?.path();
        if p.is_dir() {
            collect(&p, out)?;
        } else if crate::extract::is_supported(&p) {
            out.push(p);
        }
    }
    Ok(())
}
