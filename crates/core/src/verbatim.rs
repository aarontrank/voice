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
use std::path::Path;

/// Long enough that a shared run is copying rather than coincidence. Common
/// idiom ("at the end of the day") tops out well below this.
pub const N: usize = 8;

/// Above this share of a draft's long n-grams appearing verbatim in the corpus,
/// the score is capped.
pub const OVERLAP_LIMIT: f64 = 0.02;
pub const CAPPED_SCORE: u8 = 60;

const MAGIC: [u8; 8] = *b"VAVRB\0\0\x01";

fn hashes_of(doc: &Doc) -> Vec<u64> {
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

#[derive(Default)]
pub struct Index {
    keys: Vec<u64>,
    /// How many documents each run appears in. Lets a document's overlap
    /// against *the rest of the corpus* be computed without building N separate
    /// indexes: a run is shared if it occurs in at least two documents.
    doc_counts: Vec<u32>,
    pending: Vec<Vec<u64>>,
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
        let mut counts = vec![0u32; self.keys.len()];
        for doc in &self.pending {
            for h in doc {
                if let Ok(i) = self.keys.binary_search(h) {
                    counts[i] += 1;
                }
            }
        }
        self.doc_counts = counts;
    }

    /// The share of each indexed document's long runs that also appear in at
    /// least one other document — the author's own rate of self-repetition.
    ///
    /// This is what the cap has to be measured against. A fixed threshold
    /// assumes every writer reuses their own phrasing equally, and they do not:
    /// someone with stock formulations would be permanently flagged for copying
    /// themselves.
    pub fn self_overlaps(&self) -> Vec<f64> {
        self.pending
            .iter()
            .filter(|d| !d.is_empty())
            .map(|d| {
                let shared = d
                    .iter()
                    .filter(|h| {
                        self.keys
                            .binary_search(h)
                            .map(|i| self.doc_counts.get(i).copied().unwrap_or(0) >= 2)
                            .unwrap_or(false)
                    })
                    .count();
                shared as f64 / d.len() as f64
            })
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
            doc_counts: Vec::new(),
            pending: Vec::new(),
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
/// documents; the cap sits above that, never below the floor.
pub fn check(doc: &Doc, index: &Index, self_overlap_p95: f64) -> Overlap {
    let hs = hashes_of(doc);
    let total = hs.len();
    let matched = hs.iter().filter(|h| index.contains(**h)).count();
    let share = if total == 0 {
        0.0
    } else {
        matched as f64 / total as f64
    };
    let limit = OVERLAP_LIMIT.max(self_overlap_p95 * 1.5).min(0.95);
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
