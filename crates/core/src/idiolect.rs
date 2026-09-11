//! Signature phrases and anti-phrases (§6.8).
//!
//! This family is deliberately **not** part of the feature vector. Its
//! vocabulary is corpus-specific, so it cannot be fixed columns without making
//! two profiles incomparable — the same argument that hashed the character
//! n-grams in D16. But hashing is no use here either, because the whole value is
//! being able to name the phrase back to the writer.
//!
//! So idiolect lives at the report layer: the phrases an author reaches for
//! constantly, and the ones everyone else uses that they never touch. For an
//! agent trying to sound like someone, these are the most directly actionable
//! output the tool produces.

use crate::background::Background;
use crate::doc::Doc;
use crate::error::Result;
use crate::phrases::{log_likelihood, ngrams_of_doc};
use crate::store::manifest::Filter;
use crate::store::ProfileStore;
use crate::tagger::Tagger;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A phrase must appear in at least this many documents to count as a habit
/// rather than a quirk of one piece.
const MIN_DOCS: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phrase {
    pub text: String,
    pub count: u32,
    pub docs: u32,
    pub per_10k: f64,
    pub keyness: f64,
    #[serde(default)]
    pub content_marker: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Idiolect {
    pub total_ngrams: u64,
    /// Phrases the author uses far more than writing in general.
    pub signatures: Vec<Phrase>,
    /// Common phrases the author never uses at all.
    pub anti: Vec<String>,
}

impl Idiolect {
    pub fn is_empty(&self) -> bool {
        self.signatures.is_empty() && self.anti.is_empty()
    }
}

/// True when `outer` contains `inner` as a whole run of words, not merely as a
/// substring — "the ratio" must not match inside "the rationale".
#[cfg(test)]
fn contains_phrase(outer: &str, inner: &str) -> bool {
    if outer.split(' ').count() <= inner.split(' ').count() {
        return false;
    }
    let o: Vec<&str> = outer.split(' ').collect();
    let i: Vec<&str> = inner.split(' ').collect();
    o.windows(i.len()).any(|w| w == i.as_slice())
}

/// Re-joins clitics for display: the tokenizer splits "it's" into "it" + "'s"
/// to match the tagger's training data, which should not leak into prose the
/// user reads.
pub fn readable(phrase: &str) -> String {
    phrase
        .replace(" 's", "'s")
        .replace(" n't", "n't")
        .replace(" 're", "'re")
        .replace(" 've", "'ve")
        .replace(" 'll", "'ll")
        .replace(" 'd", "'d")
        .replace(" 'm", "'m")
}

/// Accumulated counts plus document frequency, so a phrase repeated 40 times in
/// one document is not mistaken for a habit.
#[derive(Default)]
struct Counts {
    total: u64,
    counts: HashMap<String, u32>,
    docs: HashMap<String, u32>,
    proper: std::collections::HashSet<String>,
}

impl Counts {
    fn add_doc(&mut self, doc: &Doc) {
        for (k, v) in ngrams_of_doc(doc) {
            *self.counts.entry(k.clone()).or_insert(0) += v;
            *self.docs.entry(k).or_insert(0) += 1;
            self.total += v as u64;
        }
    }
}

// The largest count among retained superphrases answers the old pairwise
// existential test exactly. With n-grams bounded at five tokens, indexing every
// contiguous subphrase is O(phrases), rather than O(phrases squared).
fn collapse_nested(by_length: Vec<Phrase>) -> Vec<Phrase> {
    let mut parent_counts: HashMap<String, u32> = HashMap::new();
    let mut kept = Vec::new();
    for cand in by_length {
        if parent_counts
            .get(&cand.text)
            .is_some_and(|n| (cand.count as f64) < (*n as f64) * 1.5)
        {
            continue;
        }
        let words: Vec<_> = cand.text.split(' ').collect();
        for start in 0..words.len() {
            for end in start + 1..=words.len() {
                let count = parent_counts
                    .entry(words[start..end].join(" "))
                    .or_default();
                *count = (*count).max(cand.count);
            }
        }
        kept.push(cand);
    }
    kept
}

pub fn build(store: &ProfileStore, bg: &Background, tagger: &Tagger<'_>) -> Result<Idiolect> {
    build_filtered(store, bg, tagger, &Filter::default())
}

pub fn build_filtered(
    store: &ProfileStore,
    bg: &Background,
    tagger: &Tagger<'_>,
    filter: &Filter,
) -> Result<Idiolect> {
    let docs = store.manifest.list(filter)?;
    let mut c = Counts::default();
    for d in &docs {
        let doc = crate::parsed_cache::load(store, d, tagger)?;
        for s in &doc.sentences {
            for (token, tag) in s.tokens.iter().zip(&s.tags) {
                if tagger.tag_name(*tag).starts_with("NNP") {
                    c.proper.insert(token.to_lowercase());
                }
            }
        }
        c.add_doc(&doc);
    }
    Ok(from_counts(&c, bg))
}

fn from_counts(c: &Counts, bg: &Background) -> Idiolect {
    if c.total == 0 || bg.phrases.is_empty() {
        return Idiolect::default();
    }
    let bg_total = bg.phrases.total as f64;
    let mine_total = c.total as f64;

    let mut signatures: Vec<Phrase> = Vec::new();
    for (text, count) in &c.counts {
        let docs = c.docs.get(text).copied().unwrap_or(0);
        if docs < MIN_DOCS {
            continue;
        }
        // A bare function word is not a signature. Everyone uses "it" and
        // "because"; how often they do is already the function-word family
        // (§6.2), measured properly against a background distribution. Listing
        // them here would crowd out the phrases a writer could actually adopt.
        if !text.contains(' ')
            && crate::features::wordlists::FUNCTION_WORDS
                .binary_search(&text.as_str())
                .is_ok()
        {
            continue;
        }
        let bg_count = bg.phrases.count(text) as f64;
        let g = log_likelihood(*count as f64, bg_count, mine_total, bg_total);
        if g <= 0.0 {
            continue;
        }
        signatures.push(Phrase {
            text: text.clone(),
            count: *count,
            docs,
            per_10k: *count as f64 * 10_000.0 / mine_total,
            keyness: g,
            content_marker: text.split_whitespace().any(|t| c.proper.contains(t)),
        });
    }
    signatures.sort_by(|a, b| {
        b.keyness
            .partial_cmp(&a.keyness)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.text.cmp(&b.text))
    });

    // Collapse nested n-grams. "the honest version", "honest version" and "the
    // honest" are one habit seen through three windows; keeping all three fills
    // the list with restatements of itself.
    //
    // This has to run longest-first. Ranked by keyness, a short phrase often
    // outranks the longer one that contains it, gets kept, and then the longer
    // form is never recognised as its parent.
    let mut by_length = signatures;
    by_length.sort_by(|a, b| {
        b.text
            .split(' ')
            .count()
            .cmp(&a.text.split(' ').count())
            .then(
                b.keyness
                    .partial_cmp(&a.keyness)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    let mut kept = collapse_nested(by_length);
    kept.sort_by(|a, b| {
        b.keyness
            .partial_cmp(&a.keyness)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.text.cmp(&b.text))
    });
    let mut signatures = kept;
    signatures.truncate(60);

    // Anti-phrases: common in general writing, absent from this author.
    //
    // Function words are excluded for the same reason signatures exclude them
    // (§6.2 measures those properly, against a background distribution) and for
    // a sharper one: "the author never uses 'be'" is not an observation a writer
    // can act on, and one such line crowds out a real tell like "delve".
    let mut anti: Vec<String> = bg
        .stats
        .common
        .iter()
        .filter(|(p, _)| !c.counts.contains_key(p))
        .filter(|(p, _)| {
            p.split(' ').all(|w| {
                crate::features::wordlists::FUNCTION_WORDS
                    .binary_search(&w)
                    .is_err()
            })
        })
        .map(|(p, _)| p.clone())
        .take(40)
        .collect();
    anti.sort();
    Idiolect {
        total_ngrams: c.total,
        signatures,
        anti,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PhraseFinding {
    pub phrase: String,
    pub yours: u32,
    pub author_per_10k: f64,
    pub note: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PhraseReport {
    /// Signature phrases the author uses that this draft never does.
    pub missing_signatures: Vec<PhraseFinding>,
    /// Phrases in this draft that the author has never once written.
    pub unlike_author: Vec<PhraseFinding>,
    /// Phrases repeated far more than the author repeats them — the shape
    /// phrase-stuffing takes when an agent optimizes against §6.8 (§10.3).
    pub overused: Vec<PhraseFinding>,
}

/// Compares a candidate's phrases against the profile's idiolect.
pub fn compare(doc: &Doc, idio: &Idiolect, bg: &Background) -> PhraseReport {
    let mut out = PhraseReport::default();
    if idio.is_empty() {
        return out;
    }
    let mine = ngrams_of_doc(doc);
    let total: u64 = mine.values().map(|v| *v as u64).sum();
    if total == 0 {
        return out;
    }

    for s in idio
        .signatures
        .iter()
        .filter(|s| !s.content_marker)
        .take(25)
    {
        let used = mine.get(&s.text).copied().unwrap_or(0);
        if used == 0 && s.per_10k >= 1.0 {
            out.missing_signatures.push(PhraseFinding {
                phrase: s.text.clone(),
                yours: 0,
                author_per_10k: s.per_10k,
                note: format!(
                    "the author writes this about {:.1} times per 10k words; this draft never does",
                    s.per_10k
                ),
            });
        } else if used > 0 {
            let rate = used as f64 * 10_000.0 / total as f64;
            // Symmetric with §10.3: overshooting a signature is as wrong as
            // missing it, and it is what stuffing looks like.
            if rate > s.per_10k * 4.0 && used >= 3 {
                out.overused.push(PhraseFinding {
                    phrase: s.text.clone(),
                    yours: used,
                    author_per_10k: s.per_10k,
                    note: format!(
                        "used {:.1} times per 10k words against the author's {:.1} — reads as pastiche",
                        rate, s.per_10k
                    ),
                });
            }
        }
    }
    out.missing_signatures.truncate(8);
    out.overused.truncate(8);

    // Words the author never uses, weighted toward ones that are common
    // elsewhere: an ordinary word absent from a large corpus is a real tell.
    let mut unlike: Vec<PhraseFinding> = Vec::new();
    for (phrase, count) in &mine {
        if phrase.split(' ').count() > 2 || *count < 2 {
            continue;
        }
        if idio.total_ngrams == 0 {
            break;
        }
        let bg_count = bg.phrases.count(phrase);
        if bg_count < 10 {
            continue;
        }
        let author_uses = idio.signatures.iter().any(|s| s.text == *phrase);
        if author_uses {
            continue;
        }
        if idio.anti.iter().any(|a| a == phrase) {
            unlike.push(PhraseFinding {
                phrase: phrase.clone(),
                yours: *count,
                author_per_10k: 0.0,
                note: "common in general writing, but the author never uses it".into(),
            });
        }
    }
    unlike.sort_by(|a, b| b.yours.cmp(&a.yours).then(a.phrase.cmp(&b.phrase)));
    unlike.truncate(8);
    out.unlike_author = unlike;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "embedded-model", feature = "embedded-background"))]
    fn doc_of(text: &str) -> Doc {
        let t = crate::tagger::embedded();
        Doc::from_raw(text, &crate::normalize::Options::default(), &t)
    }

    #[cfg(all(feature = "embedded-model", feature = "embedded-background"))]
    #[test]
    fn signatures_need_repetition_across_documents() {
        let bg = Background::bootstrap().unwrap();
        let mut c = Counts::default();
        // One document using a distinctive phrase many times is a quirk.
        c.add_doc(&doc_of(&"The whole shebang collapsed. ".repeat(12)));
        let one = from_counts(&c, &bg);
        assert!(
            !one.signatures.iter().any(|s| s.text == "whole shebang"),
            "a single document should not establish a signature"
        );

        // The same phrase across several documents is a habit.
        for _ in 0..4 {
            c.add_doc(&doc_of("The whole shebang collapsed again, as it does."));
        }
        let many = from_counts(&c, &bg);
        assert!(
            many.signatures.iter().any(|s| s.text.contains("shebang")),
            "got: {:?}",
            many.signatures
                .iter()
                .take(5)
                .map(|s| &s.text)
                .collect::<Vec<_>>()
        );
    }

    #[cfg(all(feature = "embedded-model", feature = "embedded-background"))]
    #[test]
    fn overuse_is_flagged_as_pastiche() {
        let bg = Background::bootstrap().unwrap();
        let mut c = Counts::default();
        for _ in 0..5 {
            c.add_doc(&doc_of(
                "Here is the thing. It matters. Some other words to pad the document out a bit \
                 so the rates are not degenerate, and so on and so forth.",
            ));
        }
        let idio = from_counts(&c, &bg);
        assert!(!idio.signatures.is_empty());
        let sig = idio.signatures[0].text.clone();
        // A draft repeating the top signature far above the author's own rate.
        let stuffed = doc_of(&format!("{sig}. ").repeat(20));
        let rep = compare(&stuffed, &idio, &bg);
        assert!(
            !rep.overused.is_empty(),
            "stuffing '{sig}' should be flagged, got {rep:?}"
        );
    }

    #[cfg(all(feature = "embedded-model", feature = "embedded-background"))]
    #[test]
    fn empty_inputs_are_safe() {
        let bg = Background::bootstrap().unwrap();
        let idio = from_counts(&Counts::default(), &bg);
        assert!(idio.is_empty());
        let rep = compare(&doc_of(""), &idio, &bg);
        assert!(rep.missing_signatures.is_empty() && rep.unlike_author.is_empty());
    }
}

#[cfg(test)]
mod collapse_tests {
    use super::*;
    #[test]
    fn indexed_collapse_matches_pairwise_reference_including_count_boundary() {
        let mut phrases = Vec::new();
        for length in 1..=5 {
            for offset in 0..25 {
                let text = (offset..offset + length)
                    .map(|i| format!("word{i}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                phrases.push(Phrase {
                    text,
                    count: ((offset * 17 + length * 13) % 80 + 1) as u32,
                    docs: 5,
                    per_10k: 1.0,
                    keyness: offset as f64,
                    content_marker: false,
                });
            }
        }
        for (text, count) in [
            ("rare border phrase", 2),
            ("border phrase", 3),
            ("rare border", 2),
        ] {
            phrases.push(Phrase {
                text: text.into(),
                count,
                docs: 2,
                per_10k: 1.0,
                keyness: 100.0,
                content_marker: false,
            });
        }
        phrases.sort_by(|a, b| {
            b.text
                .split(' ')
                .count()
                .cmp(&a.text.split(' ').count())
                .then(b.keyness.total_cmp(&a.keyness))
        });
        let mut reference: Vec<Phrase> = Vec::new();
        for cand in &phrases {
            if !reference.iter().any(|k| {
                contains_phrase(&k.text, &cand.text) && (cand.count as f64) < k.count as f64 * 1.5
            }) {
                reference.push(cand.clone());
            }
        }
        assert_eq!(
            collapse_nested(phrases)
                .iter()
                .map(|p| &p.text)
                .collect::<Vec<_>>(),
            reference.iter().map(|p| &p.text).collect::<Vec<_>>()
        );
    }
}
