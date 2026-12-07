//! Verbatim-overlap detection (§10.3 defense 2).
//!
//! Reproducing an author's sentences is not matching their voice, but it will
//! move every metric in the right direction at once — which makes it the single
//! most effective way to game this tool, and the least useful thing an agent
//! could do. So long shared n-grams are detected and a high overlap caps the
//! score outright rather than merely deducting from it.
//!
//! Stored as a sorted array of hashes: the question is only ever "did this exact
//! run of words appear in the corpus", so the text itself is not needed.

use crate::doc::Doc;
use crate::error::{io, Result};
use crate::tagger::hash::Fnv;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Long enough that a shared run is copying rather than coincidence. Common
/// idiom ("at the end of the day") tops out well below this.
pub const N: usize = 8;

/// Above this share of a draft's long n-grams appearing verbatim in the corpus,
/// the score is capped.
pub const OVERLAP_LIMIT: f64 = 0.02;
pub const CAPPED_SCORE: u8 = 60;

/// However much an author repeats themselves, more than this is copying.
pub const MAX_LIMIT: f64 = 0.20;

const MAGIC: [u8; 8] = *b"VAVRB\0\0\x01";

/// Every `N`-word run in the document, hashed. Runs do not cross sentences.
pub fn hashes_of(doc: &Doc) -> Vec<u64> {
    let mut out = Vec::new();
    for s in &doc.sentences {
        let words: Vec<String> = s
            .tokens
            .iter()
            .filter(|t| crate::segment::is_word(t))
            .map(|t| t.to_lowercase())
            .collect();
        if words.len() < N {
            continue;
        }
        for w in words.windows(N) {
            out.push(Fnv::new().byte(0xBB).text(&w.join(" ")).get());
        }
    }
    out
}

/// A cluster id per document, given each one's runs (`hashes_of`).
///
/// Two documents that each share more than half of their distinct runs with the
/// other are in one cluster, and so on from one to the next. Such a group that
/// is mostly contained in larger documents joins only the one it shares most
/// with: a two-line note must not tie together every letter that quotes it.
pub fn near_duplicates(docs: &[Vec<u64>]) -> Vec<usize> {
    let mut pairs: Vec<(u64, usize)> = docs
        .iter()
        .enumerate()
        .flat_map(|(i, d)| d.iter().map(move |h| (*h, i)))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();

    let mut distinct = vec![0usize; docs.len()];
    let mut shared_runs: Vec<Vec<&[(u64, usize)]>> = vec![Vec::new(); docs.len()];
    for same in pairs.chunk_by(|a, b| a.0 == b.0) {
        for (_, d) in same {
            distinct[*d] += 1;
            if same.len() > 1 {
                shared_runs[*d].push(same);
            }
        }
    }

    let mut cluster: Vec<usize> = (0..docs.len()).collect();
    let join = |cluster: &mut [usize], a: usize, b: usize| {
        let (from, to) = (cluster[a].max(cluster[b]), cluster[a].min(cluster[b]));
        if from != to {
            cluster.iter_mut().filter(|c| **c == from).for_each(|c| *c = to);
        }
    };
    // For each document mostly contained in another: (runs shared, itself, the other).
    let mut contained: Vec<(usize, usize, usize)> = Vec::new();
    // A count per document, not per pair, so a footer on every email stays cheap.
    let mut counts = vec![0usize; docs.len()];
    for (a, runs) in shared_runs.iter().enumerate() {
        counts.fill(0);
        for (_, b) in runs.iter().copied().flatten() {
            counts[*b] += 1;
        }
        counts[a] = 0;
        let mut best = (0, a, a);
        for (b, n) in counts.iter().copied().enumerate() {
            if n * 2 > distinct[a].max(distinct[b]) {
                join(&mut cluster, a, b);
            } else if n * 2 > distinct[a] && n > best.0 {
                best = (n, a, b);
            }
        }
        contained.push(best);
    }

    contained.sort_by_key(|(n, a, _)| (std::cmp::Reverse(*n), *a));
    let groups = cluster.clone();
    let mut placed = vec![false; docs.len()];
    for (n, a, b) in contained {
        if n > 0 && groups[a] != groups[b] && !std::mem::replace(&mut placed[groups[a]], true) {
            join(&mut cluster, a, b);
        }
    }
    cluster
}

#[derive(Default)]
pub struct Index {
    keys: Vec<u64>,
    pending: Vec<Vec<u64>>,
    /// Near-duplicate cluster of each pending document.
    clusters: Vec<usize>,
}

impl Index {
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn add(&mut self, doc: &Doc) {
        let mut h = hashes_of(doc);
        h.sort_unstable();
        h.dedup();
        self.keys.extend(h.iter().copied());
        self.pending.push(h);
    }

    pub fn finish(&mut self) {
        self.keys.sort_unstable();
        self.keys.dedup();
        self.clusters = near_duplicates(&self.pending);
    }

    /// The documents that are near-duplicates of each other, as positions in the
    /// order they were added.
    pub fn near_duplicate_sets(&self) -> Vec<Vec<usize>> {
        let mut sets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, c) in self.clusters.iter().enumerate() {
            sets.entry(*c).or_default().push(i);
        }
        sets.into_values().filter(|s| s.len() > 1).collect()
    }

    /// The share of each indexed document's long runs that also appear in
    /// another document that is not its near-duplicate — the author's own rate
    /// of self-repetition. Drafts of one piece are not a habit.
    ///
    /// This is what the cap has to be measured against. A fixed threshold
    /// assumes every writer reuses their own phrasing equally, and they do not:
    /// someone with stock formulations would be permanently flagged for copying
    /// themselves.
    pub fn self_overlaps(&self) -> Vec<f64> {
        let docs = || self.pending.iter().zip(&self.clusters);
        // The cluster each run was first seen in, and whether another has it too.
        let mut seen: HashMap<u64, (usize, bool)> = HashMap::new();
        for (d, c) in docs() {
            for h in d {
                let e = seen.entry(*h).or_insert((*c, false));
                e.1 |= e.0 != *c;
            }
        }
        docs()
            .filter(|(d, _)| !d.is_empty())
            .map(|(d, _)| d.iter().filter(|h| seen[h].1).count() as f64 / d.len() as f64)
            .collect()
    }

    pub fn contains(&self, h: u64) -> bool {
        self.keys.binary_search(&h).is_ok()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + self.keys.len() * 8);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&(self.keys.len() as u32).to_le_bytes());
        for k in &self.keys {
            out.extend_from_slice(&k.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Index> {
        if b.len() < 12 || b[..8] != MAGIC {
            return None;
        }
        let n = u32::from_le_bytes(b[8..12].try_into().ok()?) as usize;
        if b.len() < 12 + n * 8 {
            return None;
        }
        let mut keys = Vec::with_capacity(n);
        for i in 0..n {
            let o = 12 + i * 8;
            keys.push(u64::from_le_bytes(b[o..o + 8].try_into().ok()?));
        }
        Some(Index {
            keys,
            ..Default::default()
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        io(std::fs::write(path, self.to_bytes()), path)
    }

    pub fn load(path: &Path) -> Index {
        std::fs::read(path)
            .ok()
            .and_then(|b| Index::from_bytes(&b))
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Overlap {
    pub matched: usize,
    pub total: usize,
    pub share: f64,
    /// The threshold actually applied, after allowing for how much this author
    /// repeats their own phrasing.
    pub limit: f64,
    pub capped: bool,
}

/// `self_overlap_p95` is how much the author repeats themselves across their own
/// documents; the cap sits above that, between the floor and `MAX_LIMIT`.
pub fn check(doc: &Doc, index: &Index, self_overlap_p95: f64) -> Overlap {
    let hs = hashes_of(doc);
    let total = hs.len();
    let matched = hs.iter().filter(|h| index.contains(**h)).count();
    let share = if total == 0 {
        0.0
    } else {
        matched as f64 / total as f64
    };
    let limit = OVERLAP_LIMIT.max(self_overlap_p95 * 1.5).min(MAX_LIMIT);
    Overlap {
        matched,
        total,
        share,
        limit,
        capped: share > limit,
    }
}

#[cfg(all(test, feature = "embedded-model"))]
mod tests {
    use super::*;

    fn doc_of(text: &str) -> Doc {
        let t = crate::tagger::embedded();
        Doc::from_raw(text, &crate::normalize::Options::default(), &t)
    }

    const CORPUS: &str = "The plan was fine but it was also entirely beside the point of the \
        exercise, because nobody had thought to ask the one question that would have killed it \
        in about ten minutes flat.";

    #[test]
    fn copied_text_is_detected() {
        let mut idx = Index::default();
        idx.add(&doc_of(CORPUS));
        idx.finish();
        assert!(idx.len() > 5);

        let copied = check(&doc_of(CORPUS), &idx, 0.0);
        assert!(copied.share > 0.9, "verbatim copy scored {}", copied.share);
        assert!(copied.capped);
    }

    #[test]
    fn original_text_is_not_flagged() {
        let mut idx = Index::default();
        idx.add(&doc_of(CORPUS));
        idx.finish();
        let fresh = check(
            &doc_of(
                "Something completely different happened later that week, and none of us had \
                 any idea what to do about it at the time or afterwards.",
            ),
            &idx,
            0.0,
        );
        assert_eq!(fresh.matched, 0, "original prose must not be flagged");
        assert!(!fresh.capped);
    }

    #[test]
    fn short_and_empty_inputs_are_safe() {
        let idx = Index::default();
        let o = check(&doc_of("Too short."), &idx, 0.0);
        assert_eq!(o.total, 0);
        assert!(!o.capped);
        assert!(Index::from_bytes(&[0u8; 4]).is_none());
    }

    #[test]
    fn index_roundtrips() {
        let mut idx = Index::default();
        idx.add(&doc_of(CORPUS));
        idx.finish();
        let back = Index::from_bytes(&idx.to_bytes()).expect("roundtrip");
        assert_eq!(back.len(), idx.len());
    }
}
