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
use crate::features::wordlists::{FUNCTION_WORDS, PTB_TAGS};
use crate::phrases::{log_likelihood, ngrams_of_doc};
use crate::store::manifest::Filter;
use crate::store::ProfileStore;
use crate::tagger::Tagger;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

mod overused;

/// Raise this when a stored field changes meaning or a form is added to an
/// `overused` entry: `profile::load` drops an
/// idiolect from any other version until the profile is rebuilt.
pub const VERSION: u32 = 1;

/// Below this many expected uses, absence is chance rather than avoidance.
const MIN_EXPECTED: f64 = 3.0;

/// The least text in which "never" says something about a rare word.
const MIN_WORDS_FOR_NEVER: u64 = 10_000;

/// Kept apart so that a corpus about one subject does not crowd out its turns of phrase.
const MAX_SIGNATURES: usize = 60;
const MAX_CONTENT_MARKERS: usize = 20;

/// A phrase must appear in at least this many documents to count as a habit
/// rather than a quirk of one piece.
const MIN_DOCS: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phrase {
    pub text: String,
    pub count: u32,
    pub docs: u32,
    /// Uses per 10,000 words.
    pub per_10k: f64,
    pub keyness: f64,
    /// What the author writes about rather than how, so never advice.
    #[serde(default)]
    pub content_marker: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Idiolect {
    #[serde(default)]
    pub version: u32,
    /// Words in the corpus this was built from.
    #[serde(default)]
    pub words: u64,
    pub total_ngrams: u64,
    /// Phrases the author uses far more than writing in general.
    pub signatures: Vec<Phrase>,
    /// Common phrases the author never uses at all, the most common first. A
    /// phrase is left out when a word in it is listed already.
    pub anti: Vec<String>,
    /// Entries of the built-in list (`overused`) the author never uses in any form.
    #[serde(default)]
    pub never_overused: Vec<String>,
}

impl Idiolect {
    pub fn is_empty(&self) -> bool {
        self.signatures.is_empty() && self.anti.is_empty() && self.never_overused.is_empty()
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
    words: u64,
    counts: HashMap<String, u32>,
    docs: HashMap<String, u32>,
    tags: Tags,
}

/// How often each word was tagged as a name, a noun, and any kind of subject matter.
#[derive(Default)]
struct TagUse {
    all: u32,
    proper: u32,
    noun: u32,
    content: u32,
}

#[derive(Default)]
struct Tags(HashMap<String, TagUse>);

impl Tags {
    fn add(&mut self, doc: &Doc) {
        for (token, id) in doc.tagged() {
            let tag = PTB_TAGS.get(id as usize).copied().unwrap_or("");
            let noun = tag.starts_with("NN");
            let t = self.0.entry(token.to_lowercase()).or_default();
            t.all += 1;
            t.proper += tag.starts_with("NNP") as u32;
            t.noun += noun as u32;
            t.content += (noun || tag.starts_with("JJ") || tag == "CD") as u32;
        }
    }

    /// Decided by a word's usual tag: one mistagged "So" must not make a name of
    /// every phrase with "so" in it.
    fn usually(&self, word: &str, kind: fn(&TagUse) -> u32) -> bool {
        self.0.get(word).is_some_and(|t| kind(t) * 2 > t.all)
    }

    fn any(&self, phrase: &str, kind: fn(&TagUse) -> u32) -> bool {
        phrase.split(' ').any(|w| self.usually(w, kind))
    }

    /// Names a person or place, or is nothing but nouns, adjectives and numbers.
    /// "The whale" is as much a subject as "whale"; "the same" and "many more"
    /// are not subjects.
    fn is_content(&self, phrase: &str) -> bool {
        self.any(phrase, |t| t.proper)
            || phrase.strip_prefix("the ").unwrap_or(phrase).split(' ').all(|w| {
                self.usually(w, |t| t.content) && FUNCTION_WORDS.binary_search(&w).is_err()
            })
    }
}

impl Counts {
    fn add_doc(&mut self, doc: &Doc) {
        self.words += doc.word_count;
        self.tags.add(doc);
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
        c.add_doc(&crate::parsed_cache::load(store, d, tagger)?);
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
            && FUNCTION_WORDS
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
            per_10k: *count as f64 * 10_000.0 / c.words as f64,
            keyness: g,
            content_marker: c.tags.is_content(text),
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
    let (mut style, mut content) = (0, 0);
    signatures.retain(|s| {
        let (n, max) = if s.content_marker {
            (&mut content, MAX_CONTENT_MARKERS)
        } else {
            (&mut style, MAX_SIGNATURES)
        };
        *n += 1;
        *n <= max
    });

    let expected = |n: u32| n as f64 * c.words as f64 / bg.stats.words.max(1) as f64;
    let mut avoided: Vec<&(String, u32)> = bg
        .stats
        .common
        .iter()
        .filter(|(p, n)| expected(*n) >= MIN_EXPECTED && !c.counts.contains_key(p))
        .collect();
    avoided.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let words: HashSet<&str> = avoided.iter().map(|(p, _)| p.as_str()).collect();
    avoided.retain(|(p, _)| !p.contains(' ') || !p.split(' ').any(|w| words.contains(w)));

    let never_overused = overused::ENTRIES
        .iter()
        .filter(|e| c.words >= MIN_WORDS_FOR_NEVER && overused::uses(e, &c.counts).next().is_none())
        .map(|e| overused::name(e).to_string())
        .collect();
    Idiolect {
        version: VERSION,
        words: c.words,
        total_ngrams: c.total,
        signatures,
        anti: avoided.into_iter().map(|(p, _)| p.clone()).collect(),
        never_overused,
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
pub fn compare(doc: &Doc, idio: &Idiolect, _bg: &Background) -> PhraseReport {
    let mut out = PhraseReport::default();
    if idio.is_empty() {
        return out;
    }
    let mine = ngrams_of_doc(doc);
    if mine.is_empty() {
        return out;
    }
    let per_10k = 10_000.0 / doc.word_count.max(1) as f64;

    for s in idio
        .signatures
        .iter()
        .filter(|s| !s.content_marker)
        .take(25)
    {
        let used = mine.get(&s.text).copied().unwrap_or(0);
        if used == 0 && s.per_10k / per_10k >= MIN_EXPECTED {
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
            let rate = used as f64 * per_10k;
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

    let mut tags = Tags::default();
    tags.add(doc);
    let mut unlike: Vec<PhraseFinding> = Vec::new();
    for entry in overused::ENTRIES {
        if !idio.never_overused.iter().any(|n| n == overused::name(entry)) {
            continue;
        }
        let used: Vec<_> = overused::uses(entry, &mine)
            .filter(|(form, _)| !tags.any(form, |t| t.proper))
            .collect();
        if let Some((form, _)) = used.first() {
            unlike.push(PhraseFinding {
                phrase: form.clone(),
                yours: used.iter().map(|(_, n)| n).sum(),
                author_per_10k: 0.0,
                note: format!("the author has never used this in {} words", thousands(idio.words)),
            });
        }
    }
    unlike.sort_by(|a, b| b.yours.cmp(&a.yours).then(a.phrase.cmp(&b.phrase)));

    // A common noun the author never wrote is this draft's subject, not its voice.
    let mut common: Vec<(&String, u32)> = idio
        .anti
        .iter()
        .filter_map(|p| mine.get(p).map(|n| (p, *n)))
        .filter(|(p, n)| *n >= 2 && !tags.any(p, |t| t.noun))
        .filter(|(p, _)| !unlike.iter().any(|f| f.phrase == **p))
        .collect();
    common.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    unlike.extend(common.into_iter().take(8).map(|(p, n)| PhraseFinding {
        phrase: p.clone(),
        yours: n,
        author_per_10k: 0.0,
        note: "common in general writing, but the author never uses it".into(),
    }));
    out.unlike_author = unlike;
    out
}

fn thousands(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else {
        format!("{},{:03}", thousands(n / 1000), n % 1000)
    }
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
