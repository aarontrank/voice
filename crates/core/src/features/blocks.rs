//! Wide feature blocks: function words, POS grams, character n-grams.
//!
//! These differ from the scalar families in what they are *for*. A scalar
//! feature like `burstiness` is meant to be read by a human and acted on (§9's
//! deviation table). These blocks are meant to be *compared* — they feed
//! Burrows's Delta and the impostor scorer (§8.1, §8.3), where what matters is
//! that two vectors are commensurable, not that column 412 is interpretable.

use super::wordlists::{FUNCTION_WORDS, PTB_TAGS};
use crate::doc::Doc;
use crate::tagger::hash::Fnv;
use crate::tagger::Tagger;

pub const N_FUNCWORDS: usize = FUNCTION_WORDS.len();
pub const N_POS: usize = PTB_TAGS.len();

/// Hashed rather than enumerated. 49 tags give 2,401 possible bigrams, most of
/// which never occur; hashing keeps the vector narrow at the cost of some
/// collisions, which Delta tolerates because it compares whole vectors.
pub const N_POS_BIGRAMS: usize = 256;

/// Character n-grams (§6.3) are the most robust cross-topic authorship signal
/// there is, but their natural vocabulary is corpus-dependent — and a
/// corpus-dependent vocabulary would make vectors incomparable between profiles
/// and would shift as a corpus grows. Hashing into a fixed bucket count makes
/// the column meaning depend only on the schema.
pub const N_CHARGRAMS: usize = 768;

fn bucket(h: u64, n: usize) -> usize {
    (h % n as u64) as usize
}

/// Relative frequency of each function word, per 1,000 words.
pub fn funcwords(doc: &Doc, out: &mut [f32]) {
    debug_assert_eq!(out.len(), N_FUNCWORDS);
    let mut total = 0u64;
    let mut counts = vec![0u32; N_FUNCWORDS];
    for tok in doc.tokens() {
        if !crate::segment::is_word(tok) {
            continue;
        }
        total += 1;
        let lower = tok.to_lowercase();
        if let Ok(i) = FUNCTION_WORDS.binary_search(&lower.as_str()) {
            counts[i] += 1;
        }
    }
    let scale = if total == 0 { 0.0 } else { 1000.0 / total as f64 };
    for (o, c) in out.iter_mut().zip(counts.iter()) {
        *o = (*c as f64 * scale) as f32;
    }
}

/// POS unigram rates, as a share of all tokens.
pub fn pos_unigrams(doc: &Doc, tagger: &Tagger<'_>, out: &mut [f32]) {
    debug_assert_eq!(out.len(), N_POS);
    let mut counts = vec![0u32; N_POS];
    let mut total = 0u64;
    for (_, id) in doc.tagged() {
        total += 1;
        let name = tagger.tag_name(id);
        if let Ok(i) = PTB_TAGS.binary_search(&name) {
            counts[i] += 1;
        }
    }
    let scale = if total == 0 { 0.0 } else { 1.0 / total as f64 };
    for (o, c) in out.iter_mut().zip(counts.iter()) {
        *o = (*c as f64 * scale) as f32;
    }
}

pub fn pos_bigrams(doc: &Doc, tagger: &Tagger<'_>, out: &mut [f32]) {
    debug_assert_eq!(out.len(), N_POS_BIGRAMS);
    let mut counts = vec![0u32; N_POS_BIGRAMS];
    let mut total = 0u64;
    for sent in &doc.sentences {
        for w in sent.tags.windows(2) {
            let h = Fnv::new()
                .byte(1)
                .text(tagger.tag_name(w[0]))
                .byte(0)
                .text(tagger.tag_name(w[1]))
                .get();
            counts[bucket(h, N_POS_BIGRAMS)] += 1;
            total += 1;
        }
    }
    let scale = if total == 0 { 0.0 } else { 1.0 / total as f64 };
    for (o, c) in out.iter_mut().zip(counts.iter()) {
        *o = (*c as f64 * scale) as f32;
    }
}

/// Character 3-, 4- and 5-grams over the lowercased text with whitespace
/// preserved — word boundaries are part of the signal, so they are not stripped.
pub fn chargrams(doc: &Doc, out: &mut [f32]) {
    debug_assert_eq!(out.len(), N_CHARGRAMS);
    let mut counts = vec![0u32; N_CHARGRAMS];
    let mut total = 0u64;

    // Rebuild a flat surface from tokens: cheaper than carrying the text along,
    // and it normalizes spacing so that formatting does not leak into the grams.
    let mut flat = String::new();
    for sent in &doc.sentences {
        for t in sent.tokens.iter().filter(|t| !crate::segment::is_placeholder(t)) {
            flat.push_str(&t.to_lowercase());
            flat.push(' ');
        }
    }
    let chars: Vec<char> = flat.chars().collect();
    let mut buf = String::with_capacity(8);
    for n in 3usize..=5 {
        if chars.len() < n {
            continue;
        }
        for w in chars.windows(n) {
            buf.clear();
            buf.extend(w.iter());
            let h = Fnv::new().byte(n as u8).text(&buf).get();
            counts[bucket(h, N_CHARGRAMS)] += 1;
            total += 1;
        }
    }
    let scale = if total == 0 { 0.0 } else { 1000.0 / total as f64 };
    for (o, c) in out.iter_mut().zip(counts.iter()) {
        *o = (*c as f64 * scale) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordlists_are_sorted_for_binary_search() {
        // Both lists are searched with binary_search; unsorted entries would be
        // silently unfindable rather than a compile error.
        let mut fw = FUNCTION_WORDS.to_vec();
        fw.sort();
        assert_eq!(fw.as_slice(), FUNCTION_WORDS, "FUNCTION_WORDS must be sorted");
        let mut tags = PTB_TAGS.to_vec();
        tags.sort();
        assert_eq!(tags.as_slice(), PTB_TAGS, "PTB_TAGS must be sorted");
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn function_words_track_usage() {
        let t = crate::tagger::embedded();
        let opts = crate::normalize::Options::default();
        let d = Doc::from_raw(
            "The cat sat on the mat, and the dog sat on the other mat as well.",
            &opts,
            &t,
        );
        let mut out = vec![0.0; N_FUNCWORDS];
        funcwords(&d, &mut out);
        let the = FUNCTION_WORDS.binary_search(&"the").unwrap();
        let whether = FUNCTION_WORDS.binary_search(&"whether").unwrap();
        assert!(out[the] > 0.0, "'the' should register");
        assert_eq!(out[whether], 0.0, "'whether' does not appear");
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn chargrams_are_stable_and_distinguish_texts() {
        let t = crate::tagger::embedded();
        let opts = crate::normalize::Options::default();
        let mk = |s: &str| {
            let d = Doc::from_raw(s, &opts, &t);
            let mut v = vec![0.0; N_CHARGRAMS];
            chargrams(&d, &mut v);
            v
        };
        let a = mk("The quick brown fox jumps over the lazy dog repeatedly.");
        let a2 = mk("The quick brown fox jumps over the lazy dog repeatedly.");
        let b = mk("Zzz qqq xxx wwww vvvv uuuu tttt ssss rrrr qqqq pppp oooo.");
        assert_eq!(a, a2, "same input must give the same vector");
        assert_ne!(a, b);
        let sum: f32 = a.iter().sum();
        assert!((sum - 1000.0).abs() < 1.0, "rates should sum to ~1000, got {sum}");
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn empty_docs_produce_zero_blocks() {
        let t = crate::tagger::embedded();
        let d = Doc::from_raw("", &crate::normalize::Options::default(), &t);
        let mut fw = vec![9.0; N_FUNCWORDS];
        funcwords(&d, &mut fw);
        assert!(fw.iter().all(|x| *x == 0.0));
        let mut cg = vec![9.0; N_CHARGRAMS];
        chargrams(&d, &mut cg);
        assert!(cg.iter().all(|x| *x == 0.0));
    }
}
