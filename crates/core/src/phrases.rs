//! Word n-gram counting and the phrase table.
//!
//! §6.8's keyness needs to know how often a phrase appears in writing generally,
//! which the feature vector cannot answer: phrase vocabulary is corpus-specific,
//! so it cannot be fixed columns (the same argument as D16). The background
//! therefore carries a separate table of phrase counts.
//!
//! Stored hashed rather than as text: 60,000 phrases as strings would be
//! megabytes, while a sorted array of (hash, count) is 720 KB and answers the
//! only question ever asked of it — "how often does *this* phrase occur?"

use crate::tagger::hash::Fnv;
use std::collections::HashMap;

/// Starts at 1. §6.8's motivating example — an author who has never once used
/// "delve" — is a single word, and the most vivid tells usually are.
pub const MIN_N: usize = 1;
pub const MAX_N: usize = 5;

const MAGIC: [u8; 8] = *b"VAPHR\0\0\x01";
const HEADER: usize = 24;

pub fn hash_phrase(p: &str) -> u64 {
    Fnv::new().byte(0xA7).text(p).get()
}

/// Lowercased word n-grams. Punctuation is dropped: "the thing is," and "the
/// thing is" are the same habit.
pub fn ngrams(tokens: &[String]) -> HashMap<String, u32> {
    let words: Vec<String> = tokens
        .iter()
        .filter(|t| crate::segment::is_word(t))
        .map(|t| t.to_lowercase())
        .collect();
    let mut out = HashMap::new();
    for n in MIN_N..=MAX_N {
        if words.len() < n {
            break;
        }
        for w in words.windows(n) {
            *out.entry(w.join(" ")).or_insert(0u32) += 1;
        }
    }
    out
}

pub fn ngrams_of_doc(doc: &crate::doc::Doc) -> HashMap<String, u32> {
    let mut out: HashMap<String, u32> = HashMap::new();
    // Counted per sentence so a phrase is never assembled across a boundary.
    for s in &doc.sentences {
        for (k, v) in ngrams(&s.tokens) {
            *out.entry(k).or_insert(0) += v;
        }
    }
    out
}

/// A sorted (hash, count) table.
#[derive(Debug, Clone, Default)]
pub struct PhraseTable {
    pub total: u64,
    pub docs: u32,
    keys: Vec<u64>,
    counts: Vec<u32>,
}

impl PhraseTable {
    /// Keeps phrases seen at least `min_count` times, capped at `cap` by
    /// frequency. Rare background phrases are dropped deliberately: a phrase
    /// absent from the table is treated as near-zero expectation, which is
    /// exactly right for keyness — it is what makes it a signature.
    pub fn build(counts: &HashMap<String, u32>, total: u64, docs: u32, min_count: u32, cap: usize) -> PhraseTable {
        PhraseTable::default().plus(counts, total, docs, min_count, cap)
    }

    /// This table with more writing counted in. What it pruned earlier stays lost,
    /// so a phrase that was rare in both halves can be a use or two short.
    pub fn plus(&self, counts: &HashMap<String, u32>, total: u64, docs: u32, min_count: u32, cap: usize) -> PhraseTable {
        let mut sums: HashMap<u64, u32> =
            self.keys.iter().copied().zip(self.counts.iter().copied()).collect();
        for (p, c) in counts {
            *sums.entry(hash_phrase(p)).or_insert(0) += c;
        }
        let mut kept: Vec<(u64, u32)> = sums.into_iter().filter(|(_, c)| *c >= min_count).collect();
        kept.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        kept.truncate(cap);
        kept.sort_by_key(|(h, _)| *h);
        PhraseTable {
            total: self.total + total,
            docs: self.docs + docs,
            keys: kept.iter().map(|(h, _)| *h).collect(),
            counts: kept.iter().map(|(_, c)| *c).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn count(&self, phrase: &str) -> u32 {
        let h = hash_phrase(phrase);
        match self.keys.binary_search(&h) {
            Ok(i) => self.counts[i],
            Err(_) => 0,
        }
    }

    /// The most frequent phrases, as hashes. Used to find anti-phrases: things
    /// everyone writes that this author never does.
    pub fn top_hashes(&self, n: usize) -> Vec<(u64, u32)> {
        let mut v: Vec<(u64, u32)> = self
            .keys
            .iter()
            .copied()
            .zip(self.counts.iter().copied())
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        v
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + self.keys.len() * 12);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&self.total.to_le_bytes());
        out.extend_from_slice(&(self.keys.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.docs.to_le_bytes());
        for k in &self.keys {
            out.extend_from_slice(&k.to_le_bytes());
        }
        for c in &self.counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<PhraseTable> {
        if b.len() < HEADER || b[..8] != MAGIC {
            return None;
        }
        let total = u64::from_le_bytes(b[8..16].try_into().ok()?);
        let n = u32::from_le_bytes(b[16..20].try_into().ok()?) as usize;
        let docs = u32::from_le_bytes(b[20..24].try_into().ok()?);
        if b.len() < HEADER + n * 12 {
            return None;
        }
        let mut keys = Vec::with_capacity(n);
        let mut counts = Vec::with_capacity(n);
        for i in 0..n {
            let o = HEADER + i * 8;
            keys.push(u64::from_le_bytes(b[o..o + 8].try_into().ok()?));
        }
        let base = HEADER + n * 8;
        for i in 0..n {
            let o = base + i * 4;
            counts.push(u32::from_le_bytes(b[o..o + 4].try_into().ok()?));
        }
        Some(PhraseTable {
            total,
            docs,
            keys,
            counts,
        })
    }
}

/// Log-likelihood keyness (G-squared).
///
/// Preferred over a raw frequency ratio because it accounts for how much
/// evidence stands behind each count: a phrase used twice in a small corpus and
/// a phrase used two hundred times are not equally characteristic, and a ratio
/// cannot tell them apart.
pub fn log_likelihood(a: f64, b: f64, total_a: f64, total_b: f64) -> f64 {
    if total_a <= 0.0 || total_b <= 0.0 {
        return 0.0;
    }
    let e1 = total_a * (a + b) / (total_a + total_b);
    let e2 = total_b * (a + b) / (total_a + total_b);
    let t1 = if a > 0.0 && e1 > 0.0 { a * (a / e1).ln() } else { 0.0 };
    let t2 = if b > 0.0 && e2 > 0.0 { b * (b / e2).ln() } else { 0.0 };
    let g = 2.0 * (t1 + t2);
    // Signed, so over- and under-use are distinguishable.
    if a / total_a >= b / total_b {
        g
    } else {
        -g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_extraction() {
        let toks: Vec<String> = "the thing is , it works"
            .split(' ')
            .map(String::from)
            .collect();
        let g = ngrams(&toks);
        assert_eq!(g.get("the thing"), Some(&1));
        assert_eq!(g.get("the thing is"), Some(&1));
        // Punctuation is dropped, so the phrase closes over it.
        assert_eq!(g.get("thing is it"), Some(&1));
        assert!(!g.keys().any(|k| k.contains(',')));
    }

    #[test]
    fn table_roundtrip_and_lookup() {
        let mut c = HashMap::new();
        c.insert("the thing is".to_string(), 40u32);
        c.insert("of the".to_string(), 900u32);
        c.insert("rare once".to_string(), 1u32);
        let t = PhraseTable::build(&c, 10_000, 50, 3, 100);
        assert_eq!(t.len(), 2, "rare phrases are pruned");
        assert_eq!(t.count("of the"), 900);
        assert_eq!(t.count("rare once"), 0);

        let bytes = t.to_bytes();
        let back = PhraseTable::from_bytes(&bytes).expect("roundtrip");
        assert_eq!(back.len(), t.len());
        assert_eq!(back.count("the thing is"), 40);
        assert_eq!(back.total, 10_000);
        assert!(PhraseTable::from_bytes(&[0u8; 4]).is_none());
    }

    #[test]
    fn keyness_is_signed_and_evidence_weighted() {
        // Overused by the author.
        let over = log_likelihood(50.0, 5.0, 10_000.0, 10_000.0);
        assert!(over > 0.0);
        // Underused.
        let under = log_likelihood(5.0, 50.0, 10_000.0, 10_000.0);
        assert!(under < 0.0);
        // More evidence, same ratio, stronger signal.
        let weak = log_likelihood(2.0, 0.2, 1_000.0, 1_000.0);
        let strong = log_likelihood(200.0, 20.0, 100_000.0, 100_000.0);
        assert!(strong > weak);
        assert_eq!(log_likelihood(1.0, 1.0, 0.0, 10.0), 0.0);
    }
}
