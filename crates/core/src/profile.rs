//! Aggregating per-document vectors into a voice profile (§7.1).

use crate::error::Result;
use crate::features::{self, N_FEATURES};
use crate::store::manifest::{DocRecord, Filter};
use crate::store::vectors::Vectors;
use crate::store::ProfileStore;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureStats {
    pub name: String,
    pub family: String,
    pub unit: String,
    /// Word-count weighted mean: a 4,000-word essay is more evidence about a
    /// voice than a 200-word note, and averaging per-document rates unweighted
    /// would treat them as equal.
    pub mean: f64,
    /// The author's own variability on this feature. §7.2: this is the number
    /// that makes a deviation interpretable, because "far from the mean" only
    /// means something relative to how much the author themself moves.
    pub sd: f64,
    pub p10: f64,
    pub p50: f64,
    pub p90: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    pub schema_version: u64,
    pub tagger_version: u32,
    pub built_at: String,
    pub doc_count: usize,
    pub word_count: u64,
    pub sentence_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<String>,
    pub tags: Vec<TagSummary>,
    pub features: Vec<FeatureStats>,
    /// §6.8. Report-level rather than a vector family: its vocabulary is
    /// corpus-specific, so it cannot be fixed columns, and hashing it would
    /// destroy the only thing that makes it useful — being able to name the
    /// phrase back to the writer.
    #[serde(default, skip_serializing_if = "crate::idiolect::Idiolect::is_empty")]
    pub idiolect: crate::idiolect::Idiolect,
    /// How much this author repeats their own long phrasings across documents
    /// (§10.3). The verbatim cap is set above this rather than at a constant.
    #[serde(default)]
    pub verbatim_self_overlap_p95: f64,
    /// Documents that share over half their long runs with one other document.
    #[serde(default)]
    pub near_duplicates: usize,
    /// The same documents by sha, in sets of near-duplicates of one another.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub near_duplicate_sets: Vec<Vec<String>>,
    /// Sub-profiles for tags with enough behind them to be worth conditioning on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub registers: Vec<Register>,
}

/// A register-conditioned sub-profile (§7.3).
///
/// M7's validation made the case concrete: Wilde trained on *De Profundis* and
/// tested on *Dorian Gray* scored AUC 0.601 — barely above chance, on the same
/// author — while every other author scored 0.85 to 1.00. A confessional letter
/// and a gothic novel are different registers, and a profile of one does not
/// recognise the other. Scoring an email against an essay profile is the same
/// failure in miniature.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Register {
    pub tag: String,
    pub docs: usize,
    pub words: u64,
    pub features: Vec<FeatureStats>,
}

impl Register {
    pub fn stats(&self) -> Stats {
        Stats {
            mean: self.features.iter().map(|f| f.mean).collect(),
            sd: self.features.iter().map(|f| f.sd).collect(),
            p10: self.features.iter().map(|f| f.p10).collect(),
            p90: self.features.iter().map(|f| f.p90).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TagSummary {
    pub tag: String,
    pub docs: usize,
    pub words: u64,
    /// Enough for a score of its own.
    pub register_ready: bool,
}

fn weighted_mean(vals: &[(f64, f64)]) -> f64 {
    let wsum: f64 = vals.iter().map(|(_, w)| *w).sum();
    if wsum <= 0.0 {
        return 0.0;
    }
    vals.iter().map(|(v, w)| v * w).sum::<f64>() / wsum
}

fn weighted_sd(vals: &[(f64, f64)], mean: f64) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let wsum: f64 = vals.iter().map(|(_, w)| *w).sum();
    if wsum <= 0.0 {
        return 0.0;
    }
    let n = vals.len() as f64;
    // Reliability-weighted variance with Bessel-style correction, so a profile
    // built from few documents does not understate its own spread.
    let num: f64 = vals.iter().map(|(v, w)| w * (v - mean).powi(2)).sum();
    (num / (wsum * (n - 1.0) / n)).sqrt()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let f = idx - lo as f64;
    sorted[lo] * (1.0 - f) + sorted[hi] * f
}

/// The per-feature statistics a scorer actually needs.
///
/// Separated from `Profile` because leave-one-out calibration builds N of these
/// per run and must not pay for percentiles, JSON, or tag summaries to do it.
#[derive(Debug, Clone)]
pub struct Stats {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
    pub p10: Vec<f64>,
    pub p90: Vec<f64>,
}

impl Stats {
    pub fn zeros(n: usize) -> Stats {
        Stats {
            mean: vec![0.0; n],
            sd: vec![0.0; n],
            p10: vec![0.0; n],
            p90: vec![0.0; n],
        }
    }
}

/// A register needs this much behind it before conditioning on it helps more
/// than the extra noise costs.
pub const REGISTER_MIN_DOCS: usize = 5;
pub const REGISTER_MIN_WORDS: u64 = 5_000;

impl Profile {
    pub fn register(&self, tag: &str) -> Option<&Register> {
        self.registers.iter().find(|r| r.tag == tag)
    }

    /// Picks the register whose centroid is closest to a candidate vector.
    ///
    /// Without this, a short informal note is silently judged against long-form
    /// prose and scores badly for reasons that have nothing to do with whose
    /// voice it is.
    pub fn nearest_register(&self, candidate: &[f32]) -> Option<&Register> {
        let scalar = crate::features::N_SCALAR;
        self.registers
            .iter()
            .map(|r| {
                // Compared on the interpretable scalar block only, each feature
                // normalized by the register's own spread: the wide blocks are
                // dominated by shared vocabulary and would make every register
                // look alike.
                let mut acc = 0.0f64;
                let mut n = 0usize;
                for i in 0..scalar {
                    let Some(f) = r.features.get(i) else { continue };
                    let x = candidate.get(i).copied().unwrap_or(0.0) as f64;
                    let denom = f.sd.max((f.mean.abs() * 0.05).max(1e-6));
                    acc += ((x - f.mean) / denom).abs().min(6.0);
                    n += 1;
                }
                (r, if n == 0 { f64::MAX } else { acc / n as f64 })
            })
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(r, _)| r)
    }

    pub fn stats(&self) -> Stats {
        Stats {
            mean: self.features.iter().map(|f| f.mean).collect(),
            sd: self.features.iter().map(|f| f.sd).collect(),
            p10: self.features.iter().map(|f| f.p10).collect(),
            p90: self.features.iter().map(|f| f.p90).collect(),
        }
    }

    pub fn build(
        name: &str,
        docs: &[DocRecord],
        vectors: &Vectors,
        tags: Vec<TagSummary>,
        filter: &Filter,
    ) -> Profile {
        let mut features = Vec::with_capacity(N_FEATURES);
        for (i, def) in features::registry().iter().enumerate() {
            let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(docs.len());
            for d in docs {
                if d.row < 0 {
                    continue;
                }
                if let Some(row) = vectors.row(d.row as usize) {
                    if let Some(v) = row.get(i) {
                        pairs.push((*v as f64, d.words.max(1) as f64));
                    }
                }
            }
            let mean = weighted_mean(&pairs);
            let sd = weighted_sd(&pairs, mean);
            let mut raw: Vec<f64> = pairs.iter().map(|(v, _)| *v).collect();
            raw.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            features.push(FeatureStats {
                name: def.name.clone(),
                family: def.family.as_str().to_string(),
                unit: def.unit.to_string(),
                mean,
                sd,
                p10: percentile(&raw, 0.10),
                p50: percentile(&raw, 0.50),
                p90: percentile(&raw, 0.90),
            });
        }

        Profile {
            name: name.to_string(),
            schema_version: crate::features::schema_version(),
            tagger_version: crate::tagger::TAGGER_VERSION,
            built_at: crate::date::today(),
            doc_count: docs.len(),
            word_count: docs.iter().map(|d| d.words).sum(),
            sentence_count: docs.iter().map(|d| d.sentences).sum(),
            since: filter.since.clone(),
            until: filter.until.clone(),
            tags,
            features,
            idiolect: Default::default(),
            verbatim_self_overlap_p95: 0.0,
            near_duplicates: 0,
            near_duplicate_sets: Vec::new(),
            registers: Vec::new(),
        }
    }

    pub fn feature(&self, name: &str) -> Option<&FeatureStats> {
        self.features.iter().find(|f| f.name == name)
    }

    /// D11: below the floor a calibrated score is undefined, not merely noisy.
    pub fn below_scoring_floor(&self) -> bool {
        self.doc_count < 10 || self.word_count < 15_000
    }

    pub fn adequacy(&self) -> &'static str {
        if self.below_scoring_floor() {
            "diagnostic-only (below the scoring floor of 10 docs / 15k words)"
        } else if self.doc_count < 20 || self.word_count < 50_000 {
            "scoreable, low confidence"
        } else {
            "adequate"
        }
    }
}

/// Recomputes the profile from the archive and stores it.
pub fn rebuild(store: &ProfileStore, filter: &Filter) -> Result<Profile> {
    let docs = store.manifest.list(filter)?;
    let vectors = Vectors::load(
        &store.vectors_path(),
        crate::features::schema_version(),
        N_FEATURES,
    )?;
    let (min_docs, min_words) = crate::calibrate::REGISTER_FLOOR;
    let tags = crate::store::manifest::tag_counts(&docs)
        .into_iter()
        .map(|(tag, (docs, words))| TagSummary {
            register_ready: docs >= min_docs && words >= min_words,
            tag,
            docs,
            words,
        })
        .collect();
    let mut p = Profile::build(&store.name, &docs, &vectors, tags, filter);

    // Register sub-profiles, built from the same vectors.
    let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for d in &docs {
        for t in &d.tags {
            seen.insert(t.clone());
        }
    }
    for tag in seen {
        let subset: Vec<DocRecord> = docs
            .iter()
            .filter(|d| d.tags.iter().any(|t| *t == tag))
            .cloned()
            .collect();
        let words: u64 = subset.iter().map(|d| d.words).sum();
        if subset.len() < REGISTER_MIN_DOCS || words < REGISTER_MIN_WORDS {
            continue;
        }
        let sub = Profile::build(&store.name, &subset, &vectors, vec![], filter);
        p.registers.push(Register {
            tag,
            docs: subset.len(),
            words,
            features: sub.features,
        });
    }
    let path = store.profile_path();
    let json = serde_json::to_string_pretty(&p)?;
    crate::error::io(std::fs::write(&path, json), &path)?;
    Ok(p)
}

/// The word runs of `docs`, for the copying check.
pub fn copying_index(
    store: &ProfileStore,
    docs: &[DocRecord],
    tagger: &crate::tagger::Tagger<'_>,
) -> Result<crate::verbatim::Index> {
    let mut index = crate::verbatim::Index::default();
    for d in docs {
        index.add(&crate::parsed_cache::load(store, d, tagger)?);
    }
    index.finish();
    Ok(index)
}

/// Rebuilds the profile plus the artifacts that need the corpus text rather
/// than the vectors: the idiolect tables (§6.8) and the verbatim index (§10.3).
pub fn rebuild_full(
    store: &ProfileStore,
    filter: &Filter,
    bg: &crate::background::Background,
    tagger: &crate::tagger::Tagger<'_>,
) -> Result<Profile> {
    let mut p = rebuild(store, filter)?;
    p.idiolect = crate::idiolect::build_filtered(store, bg, tagger, filter)?;

    let docs = store.manifest.list(filter)?;
    let index = copying_index(store, &docs, tagger)?;
    let mut overlaps = index.self_overlaps();
    overlaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    p.verbatim_self_overlap_p95 = percentile(&overlaps, 0.95);
    let sets = index.near_duplicate_sets();
    p.near_duplicates = sets.iter().map(Vec::len).sum();
    let shas = |set: &Vec<usize>| set.iter().map(|i| docs[*i].sha.clone()).collect();
    p.near_duplicate_sets = sets.iter().map(shas).collect();
    index.save(&store.dir.join("verbatim.bin"))?;

    let path = store.profile_path();
    let json = serde_json::to_string_pretty(&p)?;
    crate::error::io(std::fs::write(&path, json), &path)?;
    Ok(p)
}

pub fn load(store: &ProfileStore) -> Result<Option<Profile>> {
    let p = store.profile_path();
    if !p.exists() {
        return Ok(None);
    }
    let s = crate::error::io(std::fs::read_to_string(&p), &p)?;
    let mut p: Profile = serde_json::from_str(&s)?;
    if p.idiolect.version != crate::idiolect::VERSION {
        p.idiolect = Default::default();
    }
    Ok(Some(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighting_favours_longer_documents() {
        // A 10,000-word document saying 10.0 should dominate a 100-word outlier.
        let vals = vec![(10.0, 10_000.0), (100.0, 100.0)];
        let m = weighted_mean(&vals);
        assert!(
            m < 12.0,
            "weighted mean was pulled too far by the short doc: {m}"
        );
        let unweighted = (10.0 + 100.0) / 2.0;
        assert!(m < unweighted / 4.0);
    }

    #[test]
    fn degenerate_inputs() {
        assert_eq!(weighted_mean(&[]), 0.0);
        assert_eq!(weighted_sd(&[], 0.0), 0.0);
        assert_eq!(weighted_sd(&[(1.0, 1.0)], 1.0), 0.0);
        assert_eq!(percentile(&[], 0.5), 0.0);
        assert_eq!(percentile(&[4.0], 0.9), 4.0);
    }

    #[test]
    fn scoring_floor_matches_d11() {
        let mk = |docs, words| Profile {
            name: "t".into(),
            schema_version: 0,
            tagger_version: 0,
            built_at: String::new(),
            doc_count: docs,
            word_count: words,
            sentence_count: 0,
            since: None,
            until: None,
            tags: vec![],
            features: vec![],
            idiolect: Default::default(),
            verbatim_self_overlap_p95: 0.0,
            near_duplicates: 0,
            near_duplicate_sets: Vec::new(),
            registers: Vec::new(),
        };
        assert!(mk(3, 3_000).below_scoring_floor());
        assert!(mk(9, 100_000).below_scoring_floor(), "doc count binds too");
        assert!(mk(12, 14_000).below_scoring_floor(), "word count binds too");
        assert!(!mk(10, 15_000).below_scoring_floor());
        assert_eq!(mk(25, 60_000).adequacy(), "adequate");
    }
}
