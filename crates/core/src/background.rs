//! The background corpus (§7.4).
//!
//! Three things depend on having a sample of "how people write in general":
//! z-scoring for Burrows's Delta (§8.1), keyness expectations (§6.8), and the
//! impostor pool (§8.3). All three degrade quietly if the background is thin or
//! single-genre — the scores stay plausible-looking while meaning less — which
//! is why `--background-stats` reports against explicit adequacy targets rather
//! than leaving the user to guess.

use crate::calibrate::windows::{spread, LENGTHS};
use crate::error::{io, Error, Result};
use crate::features;
use crate::store::vectors::Vectors;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Per-feature reference statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackgroundStats {
    pub schema_version: u64,
    pub source: String,
    pub built_at: String,
    /// Documents by people. They are the first rows of the impostor pool; machine
    /// drafts follow them.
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
    /// Which document each impostor row came from. Rows sharing a source are
    /// copies of one text. Empty when every row is its own source.
    #[serde(default)]
    pub sources: Vec<u32>,
}

/// Passages cut from background documents at the lengths calibration uses, so
/// that other people's writing is measured at the same length as the author's.
pub struct Windows {
    pub meta: Vec<WindowMeta>,
    /// One row per `meta` entry.
    pub vectors: Vectors,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowMeta {
    /// The calibration length this passage stands for.
    pub length: u32,
    pub words: u32,
    /// Matches `BackgroundStats::sources`, or the row number when that is empty.
    pub source: u32,
}

impl Windows {
    fn push(&mut self, meta: WindowMeta, vector: &[f32]) {
        self.meta.push(meta);
        self.vectors.push(vector);
    }

    /// Takes over the passages of `other` that `keep` accepts, renumbering their
    /// sources by `shift`.
    fn append(&mut self, other: &Windows, shift: usize, mut keep: impl FnMut(&WindowMeta) -> bool) {
        for (i, m) in other.meta.iter().enumerate().filter(|(_, m)| keep(m)) {
            if let Some(v) = other.vectors.row(i) {
                let source = m.source + shift as u32;
                self.push(WindowMeta { source, ..*m }, v);
            }
        }
    }

    fn count(&self, length: usize) -> usize {
        self.meta.iter().filter(|m| m.length as usize == length).count()
    }

    /// At most `want(length)` passages of each length, as evenly from all
    /// `sources` as they allow.
    fn thinned(&self, sources: usize, want: impl Fn(usize) -> usize) -> Windows {
        let mut out = Windows::empty();
        for length in LENGTHS {
            let mut room = vec![0; sources];
            let of_length = |m: &WindowMeta| m.length as usize == length;
            self.meta.iter().filter(|m| of_length(m)).for_each(|m| room[m.source as usize] += 1);
            let mut take = spread(&room, want(length));
            out.append(self, 0, |m| {
                let left = &mut take[m.source as usize];
                let keep = of_length(m) && *left > 0;
                *left -= keep as usize;
                keep
            });
        }
        out
    }

    pub fn empty() -> Windows {
        Windows {
            meta: Vec::new(),
            vectors: Vectors::new(features::schema_version(), features::N_FEATURES),
        }
    }
}

pub struct Background {
    pub stats: BackgroundStats,
    pub impostors: Vectors,
    /// Empty for a background that predates them.
    pub windows: Windows,
    /// How often phrases occur in writing generally (§6.8). Empty when the
    /// background predates the table; keyness then simply reports nothing
    /// rather than inventing expectations.
    pub phrases: crate::phrases::PhraseTable,
    /// True when this is the corpus shipped with the tool rather than one the
    /// user built from their own reading (D4). Reports say so.
    pub is_bootstrap: bool,
    floored_sd: OnceLock<Vec<f32>>,
}

#[cfg(feature = "embedded-background")]
static BOOTSTRAP_STATS: &str = include_str!("../../../assets/background_stats.json");
#[cfg(feature = "embedded-background")]
static BOOTSTRAP_IMPOSTORS: &[u8] = include_bytes!("../../../assets/background_impostors.bin");
#[cfg(feature = "embedded-background")]
static BOOTSTRAP_PHRASES: &[u8] = include_bytes!("../../../assets/background_phrases.bin");
#[cfg(feature = "embedded-background")]
static BOOTSTRAP_WINDOWS: &[u8] = include_bytes!("../../../assets/background_windows.bin");
#[cfg(feature = "embedded-background")]
static BOOTSTRAP_WINDOW_META: &str = include_str!("../../../assets/background_windows.json");

fn stats_path(root: &Path) -> PathBuf {
    root.join("background").join("stats.json")
}

fn impostors_path(root: &Path) -> PathBuf {
    root.join("background").join("impostors.bin")
}

fn phrases_path(root: &Path) -> PathBuf {
    root.join("background").join("phrases.bin")
}

fn windows_path(root: &Path) -> PathBuf {
    root.join("background").join("windows.bin")
}

fn window_meta_path(root: &Path) -> PathBuf {
    root.join("background").join("windows.json")
}

impl Background {
    pub fn new(
        stats: BackgroundStats,
        impostors: Vectors,
        windows: Windows,
        phrases: crate::phrases::PhraseTable,
        is_bootstrap: bool,
    ) -> Background {
        Background {
            stats,
            impostors,
            windows,
            phrases,
            is_bootstrap,
            floored_sd: OnceLock::new(),
        }
    }

    /// Prefers a user-built background; falls back to the bootstrap.
    pub fn load(root: &Path) -> Result<Background> {
        let sp = stats_path(root);
        if sp.exists() {
            let text = io(std::fs::read_to_string(&sp), &sp)?;
            let stats: BackgroundStats = serde_json::from_str(&text)?;
            let current = features::schema_version();
            if stats.schema_version != current {
                return Err(Error::Stale(
                    "your background was built by another version of this tool; run \
                     --build-background again on all of its files, then --rebuild --all"
                        .into(),
                ));
            }
            let impostors = Vectors::load(&impostors_path(root), current, features::N_FEATURES)?;
            let phrases = std::fs::read(phrases_path(root))
                .ok()
                .and_then(|b| crate::phrases::PhraseTable::from_bytes(&b))
                .unwrap_or_default();
            let mut windows = Windows::empty();
            let mp = window_meta_path(root);
            if mp.exists() {
                windows.meta = serde_json::from_slice(&io(std::fs::read(&mp), &mp)?)?;
                windows.vectors =
                    Vectors::load(&windows_path(root), current, features::N_FEATURES)?;
            }
            if impostors.rows() < stats.docs || windows.meta.len() != windows.vectors.rows() {
                return Err(Error::Stale(
                    "your background was only partly saved; run --build-background again on all \
                     of its files"
                        .into(),
                ));
            }
            return Ok(Background::new(stats, impostors, windows, phrases, false));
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
            return Err(Error::Stale(
                "this binary was compiled with an outdated background; run install.sh again".into(),
            ));
        }
        let impostors = Vectors::from_bytes(BOOTSTRAP_IMPOSTORS, current, features::N_FEATURES)?;
        let phrases =
            crate::phrases::PhraseTable::from_bytes(BOOTSTRAP_PHRASES).unwrap_or_default();
        let windows = Windows {
            meta: serde_json::from_str(BOOTSTRAP_WINDOW_META)?,
            vectors: Vectors::from_bytes(BOOTSTRAP_WINDOWS, current, features::N_FEATURES)?,
        };
        Ok(Background::new(stats, impostors, windows, phrases, true))
    }

    #[cfg(not(feature = "embedded-background"))]
    pub fn bootstrap() -> Result<Background> {
        Err(Error::Unsupported(
            "no background corpus: build one with --build-background <dir> (§7.4)".into(),
        ))
    }

    /// How much each column varies between writers, never below the quietest
    /// tenth of its own family. A column the background hardly ever uses (a
    /// heading, "thence") would otherwise divide one occurrence by almost
    /// nothing and outweigh every other column together.
    pub fn floored_sd(&self) -> &[f32] {
        self.floored_sd.get_or_init(|| {
            let registry = features::registry();
            let mut sd = self.stats.sd.clone();
            sd.resize(registry.len(), 0.0);
            let mut floors: Vec<(features::Family, f32)> = Vec::new();
            for (i, c) in registry.iter().enumerate() {
                let known = floors.iter().find(|(f, _)| *f == c.family).map(|x| x.1);
                let floor = known.unwrap_or_else(|| {
                    let mut seen: Vec<f64> = registry
                        .iter()
                        .zip(&self.stats.sd)
                        .filter(|(o, sd)| o.family == c.family && **sd > 0.0)
                        .map(|(_, sd)| *sd as f64)
                        .collect();
                    seen.sort_by(f64::total_cmp);
                    let floor = (crate::calibrate::percentile(&seen, 0.10) as f32).max(1e-4);
                    floors.push((c.family, floor));
                    floor
                });
                sd[i] = sd[i].max(floor);
            }
            sd
        })
    }

    /// A value in background standard deviations, clipped so that no single
    /// column decides a comparison.
    pub fn z(&self, feature: usize, value: f32) -> f32 {
        let mean = self.stats.mean.get(feature).copied().unwrap_or(0.0);
        let sd = self.floored_sd().get(feature).copied().unwrap_or(1.0);
        ((value - mean) / sd).clamp(-3.0, 3.0)
    }

    pub fn source(&self, row: usize) -> u32 {
        self.stats.sources.get(row).copied().unwrap_or(row as u32)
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
        if self.windows.meta.is_empty() {
            notes.push(
                "no passages cut to length: only drafts about as long as these documents are \
                 compared with other people's writing directly"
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
        sources: Vec::new(),
    }
}

pub fn save(root: &Path, bg: &Background) -> Result<()> {
    let dir = root.join("background");
    io(std::fs::create_dir_all(&dir), &dir)?;
    bg.impostors.save(&impostors_path(root))?;
    bg.windows.vectors.save(&windows_path(root))?;
    let mp = window_meta_path(root);
    io(std::fs::write(&mp, serde_json::to_vec(&bg.windows.meta)?), &mp)?;
    let pp = phrases_path(root);
    io(std::fs::write(&pp, bg.phrases.to_bytes()), &pp)?;
    let sp = stats_path(root);
    io(std::fs::write(&sp, serde_json::to_string_pretty(&bg.stats)?), &sp)
}

/// Builds a background from one text per document, on top of `old` if given.
/// Also returns how many texts were too short to use.
pub fn from_texts(
    source: &str,
    texts: &[String],
    old: Option<&Background>,
    tagger: &crate::tagger::Tagger<'_>,
) -> (Background, usize) {
    let built = vectors_from_texts(texts.iter().cloned(), tagger);
    let mut pool = Vectors::new(features::schema_version(), features::N_FEATURES);
    let mut people = Windows::empty();
    let mut words = built.words;
    let mut phrases = crate::phrases::PhraseTable::default();
    let mut common: Vec<String> = Vec::new();
    if let Some(old) = old {
        (0..old.stats.docs).filter_map(|r| old.impostors.row(r)).for_each(|v| _ = pool.push(v));
        people.append(&old.windows, 0, |m| (m.source as usize) < old.stats.docs);
        words += old.stats.words;
        phrases = old.phrases.clone();
        common.extend(old.stats.common.iter().map(|(p, _)| p.clone()));
    }
    let rows = |v: &Vectors| (0..v.rows()).filter_map(|r| v.row(r).map(<[f32]>::to_vec)).collect();
    let new: Vec<Vec<f32>> = rows(&built.vectors);
    new.iter().for_each(|v| _ = pool.push(v));
    let docs = pool.rows();
    let cut = windows_from_texts(texts, PER_LENGTH, tagger);
    // As many of the new ones as their documents are of the corpus, or more where
    // the old ones leave room.
    let cut = cut.thinned(new.len(), |length| {
        (PER_LENGTH * new.len() / docs.max(1)).max(PER_LENGTH - people.count(length))
    });
    let mut people = people.thinned(docs, |length| PER_LENGTH - cut.count(length));
    people.append(&cut, docs - new.len(), |_| true);

    // Drafts stay out of the phrases, which are about how people write.
    let drafts = machine_drafts();
    let drafted: Vec<Vec<f32>> = rows(&vectors_from_texts(drafts.clone(), tagger).vectors);
    let copies = spread(&vec![MACHINE_DRAFT_COPIES; drafted.len()], docs / 3);
    let mut sources: Vec<u32> = (0..docs as u32).collect();
    for (i, (v, n)) in drafted.iter().zip(copies).enumerate() {
        for _ in 0..n {
            pool.push(v);
            sources.push((docs + i) as u32);
        }
    }
    // In the same proportion at every length, so that no pass mark is set by
    // machine drafts alone.
    let copied = pool.rows() - docs;
    let drafted = windows_from_texts(&drafts, PER_LENGTH, tagger)
        .thinned(drafted.len(), |length| people.count(length) * copied / docs.max(1));
    people.append(&drafted, docs, |_| true);

    let phrases = phrases.plus(&built.phrases, built.phrase_total, built.docs, 3, 60_000);
    // Longer phrases are too specific to be things "everyone writes".
    common.extend(built.phrases.into_keys().filter(|p| p.split(' ').count() <= 2));
    common.sort();
    common.dedup();
    let counted = common.into_iter().map(|p| (phrases.count(&p), p));
    let mut common: Vec<(String, u32)> =
        counted.filter(|(c, _)| *c >= 20).map(|(c, p)| (p, c)).collect();
    common.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    common.truncate(1500);

    // Neither treebanks nor directories say who wrote what.
    let mut stats = build(source, 0, words, &pool);
    stats.docs = docs;
    stats.sources = sources;
    stats.common = common;
    (Background::new(stats, pool, people, phrases, false), built.skipped)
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

/// How often a machine draft may be counted in a background, so that a few dozen
/// make up a quarter of the comparison texts beside hundreds by people.
pub const MACHINE_DRAFT_COPIES: usize = 4;

/// Generic prose by a language model: the usual alternative to an author's own
/// draft, and nothing like it is in the treebanks.
pub fn machine_drafts() -> Vec<String> {
    let file = include_str!("machine_drafts.txt");
    let drafts = file.split("=====\n").skip(1);
    drafts.map(|d| d.trim().to_string()).collect()
}

/// Passages of each length by people in a background.
const PER_LENGTH: usize = 200;

/// Cuts up to `per_length` passages of each length, spread evenly over the
/// documents `vectors_from_texts` keeps. A passage's source is its document's row.
fn windows_from_texts(
    texts: &[String],
    per_length: usize,
    tagger: &crate::tagger::Tagger<'_>,
) -> Windows {
    use crate::doc::Doc;

    let opts = crate::normalize::Options::default();
    let kept: Vec<(&String, usize)> = texts
        .par_iter()
        .map(|t| (t, Doc::from_raw(t, &opts, tagger).word_count))
        .filter(|(_, words)| *words >= crate::ingest::MIN_WORDS)
        .map(|(t, words)| (t, words as usize))
        .collect();
    let counts = LENGTHS.map(|length| {
        let room: Vec<usize> = kept.iter().map(|(_, words)| words / length).collect();
        spread(&room, per_length)
    });
    let cut: Vec<(WindowMeta, Vec<f32>)> = kept
        .par_iter()
        .enumerate()
        .flat_map_iter(|(row, (text, _))| {
            let mut out = Vec::new();
            if counts.iter().all(|c| c[row] == 0) {
                return out;
            }
            let doc = Doc::from_raw(text, &opts, tagger);
            let parent = features::extract(&doc, tagger);
            // Golden-ratio steps, so that passages come from all over documents.
            let phase = (row as f64 * 0.618_033_988_749_895).fract();
            for (length, count) in LENGTHS.iter().zip(&counts) {
                for (a, b) in doc.passages(*length, count[row], phase) {
                    let w = doc.window(a, b);
                    let meta = WindowMeta {
                        length: *length as u32,
                        words: w.word_count as u32,
                        source: row as u32,
                    };
                    out.push((meta, Doc::window_vector(&w, &parent, tagger)));
                }
            }
            out
        })
        .collect();
    let mut windows = Windows::empty();
    for (meta, v) in cut {
        windows.push(meta, &v);
    }
    windows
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_drafts_are_whole_texts_without_the_file_header() {
        let drafts = machine_drafts();
        assert_eq!(drafts.len(), 48);
        assert!(drafts[0].starts_with("# Growing Vegetables"));
        assert!(drafts.iter().all(|d| d.split_whitespace().count() > 150));
        assert!(!drafts.iter().any(|d| d.contains("=====") || d.contains("separator line")));
    }

    fn texts(n: usize, words: usize, tag: &str) -> Vec<String> {
        let sentence = |d: usize, i: usize| format!("The {tag} walked to town {d} and back {i}. ");
        (0..n).map(|d| (0..words / 9).map(|i| sentence(d, i)).collect()).collect()
    }

    fn passages(bg: &Background, length: u32, from: usize, to: usize) -> usize {
        let of = |m: &&WindowMeta| m.length == length && (from..to).contains(&(m.source as usize));
        bg.windows.meta.iter().filter(of).count()
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn passages_keep_the_proportions_of_the_corpus() {
        let tagger = crate::tagger::embedded();
        let (bg, _) = from_texts("a", &texts(210, 300, "baker"), None, &tagger);
        assert_eq!((passages(&bg, 200, 0, 210), passages(&bg, 400, 0, 210)), (200, 0));
        assert_eq!(passages(&bg, 400, 210, 999), 0, "no length is judged by machine drafts alone");
        let drafts = passages(&bg, 200, 210, 999);
        assert!((40..=67).contains(&drafts), "{drafts}");

        let (bg, _) = from_texts("b", &texts(70, 1200, "sailor"), Some(&bg), &tagger);
        assert_eq!((passages(&bg, 200, 0, 210), passages(&bg, 200, 210, 280)), (150, 50));
        assert_eq!(passages(&bg, 400, 210, 280), 140, "the only ones this long");
    }

    #[cfg(feature = "embedded-background")]
    #[test]
    fn the_shipped_background_counts_each_machine_draft_four_times_as_one_source() {
        let bg = Background::bootstrap().unwrap();
        assert_eq!(bg.stats.sources.len(), bg.impostors.rows());
        let mut copies = std::collections::BTreeMap::new();
        for s in &bg.stats.sources {
            *copies.entry(*s).or_insert(0) += 1;
        }
        let drafts: Vec<usize> = copies.values().copied().filter(|n| *n > 1).collect();
        assert!(drafts.len() >= 40, "only {} drafts", drafts.len());
        assert!(drafts.iter().all(|n| *n == MACHINE_DRAFT_COPIES));
        assert_eq!(bg.stats.docs + drafts.len(), copies.len());
        assert!(bg.windows.meta.iter().all(|m| copies.contains_key(&m.source)));
        let drafted = |m: &&WindowMeta| m.length == 100 && copies[&m.source] > 1;
        assert!(bg.windows.meta.iter().filter(drafted).count() > 20);
    }
}
