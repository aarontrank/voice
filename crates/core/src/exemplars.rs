//! The author's own passages closest in subject to a draft (§6.9), for an agent
//! to read before writing.
//!
//! BM25 over the archive, read at run time. Only the draft's own terms are ever
//! counted, so there is no index to build, store or go stale.

use crate::doc::Doc;
use crate::error::{Error, Result};
use crate::features::{self, wordlists::FUNCTION_WORDS, Family};
use crate::normalize::{
    self, Options, CODE_SENTINEL, EMAIL_SENTINEL, NUM_SENTINEL, URL_SENTINEL,
};
use crate::profile::Stats;
use crate::segment;
use crate::store::manifest::{DocRecord, Filter};
use crate::store::ProfileStore;
use crate::tagger::Tagger;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

const MIN_WORDS: usize = 150;
const MAX_WORDS: usize = 300;
/// BM25's usual constants: term saturation and length normalization.
const K1: f64 = 1.2;
const B: f64 = 0.75;

#[derive(Debug, Clone, Serialize)]
pub struct Passage {
    pub title: String,
    pub date: String,
    pub words: usize,
    pub text: String,
}

/// A paragraph, or part of one too long to show whole.
struct Unit {
    text: String,
    paragraph: usize,
    /// Which sentences of the paragraph, when it had to be cut.
    sentences: Option<Range<usize>>,
    words: usize,
    /// Uses of each draft term, by term index.
    hits: Vec<(usize, u32)>,
}

struct Candidate {
    doc: usize,
    units: Range<usize>,
    words: usize,
    hits: Vec<(usize, u32)>,
}

fn count_words(text: &str) -> usize {
    text.split_whitespace()
        .filter(|w| w.contains(char::is_alphanumeric))
        .count()
}

/// Lowercased content words, with possessives and plurals folded together.
fn terms(text: &str) -> impl Iterator<Item = String> + '_ {
    // Every other piece is the inside of a sentinel ("URL"), not the author's word.
    text.split('\u{2766}')
        .step_by(2)
        .flat_map(|s| s.split(|c: char| !c.is_alphanumeric() && c != '\''))
        .filter_map(|w| {
            let w = w.trim_matches('\'').to_lowercase();
            let w = w.strip_suffix("'s").unwrap_or(&w);
            if w.chars().count() < 2
                || w.contains('\'')
                || FUNCTION_WORDS.binary_search(&w).is_ok()
            {
                return None;
            }
            let plural = w.len() > 3 && w.ends_with('s') && !w.ends_with("ss");
            Some(w[..w.len() - plural as usize].to_string())
        })
}

/// Sentences long enough that finding one twice means the same piece of
/// writing, not a shared sign-off.
fn distinctive(text: &str) -> impl Iterator<Item = String> + '_ {
    segment::paragraphs(text)
        .into_iter()
        .flat_map(segment::sentences)
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|s| count_words(s) >= 8)
}

/// The draft's terms, each with an index and its number of uses.
fn query(draft: &str) -> HashMap<String, (usize, f64)> {
    let mut q = HashMap::new();
    for t in terms(draft) {
        let next = q.len();
        q.entry(t).or_insert((next, 0.0)).1 += 1.0;
    }
    q
}

fn add_hit(hits: &mut Vec<(usize, u32)>, term: usize, n: u32) {
    match hits.iter_mut().find(|(t, _)| *t == term) {
        Some(h) => h.1 += n,
        None => hits.push((term, n)),
    }
}

fn units(norm: &str, q: &HashMap<String, (usize, f64)>) -> Vec<Unit> {
    let mut out = Vec::new();
    let mut push = |text: String, paragraph, sentences| {
        let mut hits = Vec::new();
        for t in terms(&text) {
            if let Some((i, _)) = q.get(&t) {
                add_hit(&mut hits, *i, 1);
            }
        }
        let words = count_words(&text);
        out.push(Unit {
            text,
            paragraph,
            sentences,
            words,
            hits,
        });
    };
    for (p, para) in segment::paragraphs(norm).into_iter().enumerate() {
        if count_words(para) <= MAX_WORDS {
            push(para.to_string(), p, None);
            continue;
        }
        let sents = segment::sentences(para);
        let mut start = 0;
        while start < sents.len() {
            let mut end = start;
            let mut n = 0;
            while end < sents.len() && n < MIN_WORDS {
                n += count_words(&sents[end]);
                end += 1;
            }
            push(sents[start..end].join(" "), p, Some(start..end));
            start = end;
        }
    }
    out
}

/// Up to `n` passages of 150-300 words, one per document, closest in subject
/// first, with a preference for those nearest to `stats` in style. Skips any
/// passage that is already in the draft.
pub fn find(
    store: &ProfileStore,
    draft: &str,
    opts: &Options,
    stats: &Stats,
    filter: &Filter,
    n: usize,
    tagger: &Tagger<'_>,
) -> Result<Vec<Passage>> {
    let draft = normalize::normalize(draft, opts).text;
    let q = query(&draft);
    if q.is_empty() {
        return Err(Error::Unsupported(
            "the text names no subject to look for".into(),
        ));
    }
    let records = store.manifest.list(filter)?;
    let docs: Vec<(&DocRecord, Vec<Unit>)> = records
        .iter()
        .filter_map(|d| Some((d, units(&store.read_norm(&d.sha).ok()?, &q))))
        .collect();
    if records.is_empty() {
        return Err(Error::Unsupported(
            "the profile has no documents to search".into(),
        ));
    }
    if docs.is_empty() {
        return Err(Error::Unsupported(
            "no archived text to search; a profile imported without its documents needs a \
             bundle exported --with-corpus"
                .into(),
        ));
    }

    // Most of the passage is already in the draft, or in a passage chosen before.
    let repeats = |text: &str, seen: &HashSet<String>| {
        let all: Vec<String> = distinctive(text).collect();
        all.iter().filter(|s| seen.contains(*s)).count() * 2 > all.len()
    };
    let mut seen: HashSet<String> = distinctive(&draft).collect();
    let mut candidates = Vec::new();
    for (doc, (_, units)) in docs.iter().enumerate() {
        for start in 0..units.len() {
            let mut words = 0;
            let mut hits = Vec::new();
            for (end, u) in units.iter().enumerate().skip(start) {
                words += u.words;
                if words > MAX_WORDS {
                    break;
                }
                for (t, k) in &u.hits {
                    add_hit(&mut hits, *t, *k);
                }
                if words >= MIN_WORDS {
                    candidates.push(Candidate {
                        doc,
                        units: start..end + 1,
                        words,
                        hits: hits.clone(),
                    });
                }
            }
        }
    }

    let total = candidates.len() as f64;
    let mean_words = candidates.iter().map(|c| c.words as f64).sum::<f64>() / total.max(1.0);
    let mut df = vec![0.0; q.len()];
    for (t, _) in candidates.iter().flat_map(|c| &c.hits) {
        df[*t] += 1.0;
    }
    let mut weight = vec![0.0; q.len()];
    for (i, uses) in q.values() {
        let idf = (1.0 + (total - df[*i] + 0.5) / (df[*i] + 0.5)).ln();
        weight[*i] = idf * uses * (K1 + 1.0) / (uses + K1);
    }
    let relevance = |c: &Candidate| -> f64 {
        let norm = K1 * (1.0 - B + B * c.words as f64 / mean_words);
        c.hits
            .iter()
            .map(|(t, k)| weight[*t] * *k as f64 * (K1 + 1.0) / (*k as f64 + norm))
            .sum()
    };

    let mut ranked: Vec<(f64, &Candidate)> = candidates
        .iter()
        .filter(|c| !c.hits.is_empty())
        .map(|c| (relevance(c), c))
        .collect();
    // Stable, so ties keep the archive's date order and results repeat exactly.
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Style needs the tagger, so it is measured for a shortlist only.
    let mut used = HashSet::new();
    let mut shortlist: Vec<(f64, &Candidate, String)> = Vec::new();
    for (score, c) in ranked {
        if shortlist.len() >= n.saturating_mul(4) {
            break;
        }
        if used.contains(&c.doc) {
            continue;
        }
        let units = &docs[c.doc].1[c.units.clone()];
        let text: Vec<&str> = units.iter().map(|u| u.text.as_str()).collect();
        let text = text.join("\n\n");
        if repeats(&text, &seen) {
            continue;
        }
        used.insert(c.doc);
        let distance = style_distance(&text, stats, tagger);
        shortlist.push((score / (1.0 + distance), c, text));
    }
    shortlist.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut out = Vec::new();
    for (_, c, text) in shortlist {
        if out.len() == n {
            break;
        }
        if repeats(&text, &seen) {
            continue;
        }
        seen.extend(distinctive(&text));
        let (record, units) = &docs[c.doc];
        out.push(Passage {
            title: record.title.clone(),
            date: record.date.clone(),
            words: c.words,
            text: as_written(store, record, &units[c.units.clone()]),
        });
    }
    Ok(out)
}

/// Mean distance from the author's average over the features a writer would
/// recognise, in the author's own spreads. Layout is left out: a passage has none.
fn style_distance(text: &str, stats: &Stats, tagger: &Tagger<'_>) -> f64 {
    let v = features::extract(&Doc::from_raw(text, &Options::default(), tagger), tagger);
    let (mut sum, mut n) = (0.0, 0.0);
    for (i, c) in features::interpretable() {
        if c.family == Family::Structure {
            continue;
        }
        let (mean, sd) = (stats.mean[i], stats.sd[i]);
        let spread = sd.max(mean.abs() * 0.05).max(1e-6);
        sum += ((v[i] as f64 - mean) / spread).abs().min(6.0);
        n += 1.0;
    }
    sum / f64::max(n, 1.0)
}

/// The passage with the author's own dashes, quote marks and emphasis, which
/// the normalized copy has flattened. A paragraph that cannot be matched to the
/// original is given in its normalized form.
fn as_written(store: &ProfileStore, d: &DocRecord, units: &[Unit]) -> String {
    let opts = Options {
        strip_quotes: d.strip_quotes,
        keep_code: d.keep_code,
    };
    let raw = store.read_text(&d.sha, &d.ext).unwrap_or_default();
    let raw = raw.replace("\r\n", "\n");
    let norm = store.read_norm(&d.sha).unwrap_or_default();
    let norm = segment::paragraphs(&norm);
    let mut originals = HashMap::new();
    for para in segment::paragraphs(&raw) {
        // A paragraph that also holds someone else's words is never shown raw.
        let quotes = para.lines().any(|l| {
            let l = l.trim();
            l.starts_with('>') || l.ends_with("wrote:")
        });
        if !quotes {
            originals.insert(normalize::normalize(para, &opts).text, para);
        }
    }
    let mut out = String::new();
    let mut last = None;
    for u in units {
        let original = originals.get(norm[u.paragraph]).and_then(|para| {
            let Some(range) = &u.sentences else {
                return Some(para.to_string());
            };
            let sents = segment::sentences(para);
            let same = sents.len() == segment::sentences(norm[u.paragraph]).len();
            same.then(|| sents[range.clone()].join(" "))
        });
        // Much longer means code or a table came with it.
        let original = original.filter(|o| count_words(o) <= u.words + u.words / 5 + 5);
        if !out.is_empty() {
            out.push_str(if last == Some(u.paragraph) { " " } else { "\n\n" });
        }
        last = Some(u.paragraph);
        out.push_str(&original.unwrap_or_else(|| {
            u.text
                .replace(CODE_SENTINEL, "[code]")
                .replace(URL_SENTINEL, "[link]")
                .replace(EMAIL_SENTINEL, "[email]")
                .replace(NUM_SENTINEL, "[number]")
                .replace('\u{2028}', "\n")
        }));
    }
    out
}
