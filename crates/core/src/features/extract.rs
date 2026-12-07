//! Computing the feature vector for one document.
//!
//! Every value is a *rate* — per 1,000 words, per sentence, or a proportion —
//! so that documents of wildly different lengths are directly comparable. A raw
//! count would make length the dominant signal in every comparison.

use super::wordlists::{
    BE_FORMS, BOOSTERS, DISCOURSE_OPENERS, FIRST_PLURAL, FIRST_SINGULAR, HEDGES,
    LATINATE_SUFFIXES, NUMBER_WORDS, SECOND_PERSON, SUBORDINATORS, THIRD_PERSON, TIME_NOUNS,
    TRANSITIONS,
};
use super::{N_SCALAR, SCALAR};
use crate::doc::{Doc, Sentence};
use crate::normalize::NUM_SENTINEL;
use crate::segment::is_placeholder;
use crate::tagger::Tagger;
use std::collections::HashMap;

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

fn sd(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64).sqrt()
}

/// Linear-interpolated percentile on a sorted slice.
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
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Moving-average type-token ratio.
///
/// Plain TTR is used constantly for "vocabulary richness" and is close to
/// useless: it falls monotonically with length, so it measures document size
/// more than vocabulary. MATTR averages TTR over a fixed window and is
/// length-stable, which is what makes it comparable across a corpus.
fn mattr(words: &[String], window: usize) -> f64 {
    if words.is_empty() {
        return 0.0;
    }
    if words.len() <= window {
        let uniq: std::collections::HashSet<&String> = words.iter().collect();
        return uniq.len() as f64 / words.len() as f64;
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for w in &words[..window] {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }
    let mut total = counts.len() as f64;
    let mut n = 1usize;
    for i in window..words.len() {
        let out = words[i - window].as_str();
        if let Some(c) = counts.get_mut(out) {
            *c -= 1;
            if *c == 0 {
                counts.remove(out);
            }
        }
        *counts.entry(words[i].as_str()).or_insert(0) += 1;
        total += counts.len() as f64;
        n += 1;
    }
    (total / n as f64) / window as f64
}

/// Counts vowel groups, discounting a silent trailing 'e'. Crude, and adequate:
/// what matters for register is the distribution across a document, not whether
/// any single word is right.
fn syllables(word: &str) -> usize {
    let w = word.trim_matches(|c: char| !c.is_alphabetic()).to_lowercase();
    if w.is_empty() {
        return 0;
    }
    let is_v = |c: char| "aeiouy".contains(c);
    let mut n = 0;
    let mut prev_v = false;
    for c in w.chars() {
        let v = is_v(c);
        if v && !prev_v {
            n += 1;
        }
        prev_v = v;
    }
    if w.ends_with('e') && n > 1 && !w.ends_with("le") {
        n -= 1;
    }
    n.max(1)
}

/// MTLD: the mean length of a token run that sustains a TTR above 0.72,
/// averaged over forward and backward passes. Unlike MATTR it does not need a
/// window size chosen in advance, and it degrades gracefully on short texts.
fn mtld(words: &[String]) -> f64 {
    fn pass(words: &[String]) -> f64 {
        let mut factors = 0.0f64;
        let mut types: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut tokens = 0usize;
        for w in words {
            types.insert(w.as_str());
            tokens += 1;
            let ttr = types.len() as f64 / tokens as f64;
            if ttr <= 0.72 {
                factors += 1.0;
                types.clear();
                tokens = 0;
            }
        }
        if tokens > 0 {
            let ttr = types.len() as f64 / tokens as f64;
            factors += (1.0 - ttr) / (1.0 - 0.72);
        }
        if factors <= 0.0 {
            words.len() as f64
        } else {
            words.len() as f64 / factors
        }
    }
    if words.len() < 20 {
        return 0.0;
    }
    let rev: Vec<String> = words.iter().rev().cloned().collect();
    (pass(words) + pass(&rev)) / 2.0
}

/// Yule's K: how concentrated the vocabulary is on repeated words. Unlike TTR
/// it is close to length-independent by construction.
fn yules_k(freq: &HashMap<&str, usize>) -> f64 {
    let n: usize = freq.values().sum();
    if n == 0 {
        return 0.0;
    }
    let mut spectrum: HashMap<usize, usize> = HashMap::new();
    for c in freq.values() {
        *spectrum.entry(*c).or_insert(0) += 1;
    }
    let sum: f64 = spectrum
        .iter()
        .map(|(m, vm)| (*m * *m * *vm) as f64)
        .sum::<f64>();
    10_000.0 * (sum - n as f64) / (n as f64 * n as f64)
}

/// A preference between two habits, pulled toward 0.5 by two imaginary
/// observations: no evidence reads as no preference, not as the opposite habit.
fn preference(yes: f64, total: f64) -> f64 {
    (yes + 1.0) / (total + 2.0)
}

/// Share of the vocabulary used once, averaged over 100-word stretches. Over a
/// whole document it falls with length.
fn hapax_rate(words: &[String]) -> f64 {
    let rate = |w: &[String]| {
        let mut freq: HashMap<&str, usize> = HashMap::new();
        for w in w {
            *freq.entry(w).or_insert(0) += 1;
        }
        freq.values().filter(|c| **c == 1).count() as f64 / freq.len().max(1) as f64
    };
    if words.len() < 100 {
        return rate(words);
    }
    mean(&words.chunks_exact(100).map(rate).collect::<Vec<_>>())
}

/// Words plus the placeholders standing in for code, links and numbers.
fn sentence_lengths(doc: &Doc) -> Vec<f64> {
    doc.sentences
        .iter()
        .map(|s| (s.words + s.tokens.iter().filter(|t| is_placeholder(t)).count()) as f64)
        .collect()
}

/// Counts "a, b and c" and "a, b, and c" series: (with the final comma, all).
///
/// A comma before "and" usually joins clauses, so the items have to look alike:
/// each ends in the same kind of word, and the middle one is short and, unless
/// it is a single word, has no verb.
fn series(sent: &Sentence, tagger: &Tagger<'_>) -> (usize, usize) {
    let tag = |i: usize| sent.tags.get(i).map_or("", |t| tagger.tag_name(*t));
    let kind = |i: usize| match tag(i) {
        "NN" | "NNS" | "NNP" | "NNPS" | "JJ" | "JJR" | "JJS" | "CD" => 'n',
        "VB" | "VBD" | "VBG" | "VBN" | "VBP" | "VBZ" | "MD" => 'v',
        "RB" | "RBR" | "RBS" => 'r',
        _ => '-',
    };
    let toks = &sent.tokens;
    let is_stop = |i: usize| !toks[i].chars().any(char::is_alphanumeric);
    let (mut oxford, mut all) = (0, 0);

    for conj in 2..toks.len() {
        if !matches!(toks[conj].to_ascii_lowercase().as_str(), "and" | "or") {
            continue;
        }
        let comma = toks[conj - 1] == ",";
        let b_end = conj - comma as usize;
        let Some(first) = (b_end.saturating_sub(5)..b_end).rev().find(|i| is_stop(*i)) else {
            continue;
        };
        let b = first + 1..b_end;
        if toks[first] != "," || first == 0 || b.is_empty() {
            continue;
        }
        let want = kind(first - 1);
        if want == '-'
            || kind(b_end - 1) != want
            || (b.len() > 1 && b.clone().any(|i| kind(i) == 'v'))
            || tag(conj + 1) == "PRP"
        {
            continue;
        }
        let third = (conj + 1..toks.len().min(conj + 5))
            .take_while(|i| !is_stop(*i))
            .any(|i| kind(i) == want);

        // "In Paris, bread and cheese are cheap": an opening phrase, not an item.
        let a_start = (0..first).rev().find(|i| is_stop(*i)).map_or(0, |i| i + 1);
        let opener = a_start == 0
            && (matches!(tag(0), "IN" | "WRB" | "TO" | "CC" | "RB")
                || ((0..first).all(|i| kind(i) != 'v')
                    && TIME_NOUNS.contains(&toks[first - 1].to_lowercase().as_str())));
        if third && !opener {
            all += 1;
            oxford += comma as usize;
        }
    }
    (oxford, all)
}

pub fn scalar(doc: &Doc, tagger: &Tagger<'_>, v: &mut [f32]) {
    debug_assert_eq!(v.len(), N_SCALAR);
    let words: Vec<String> = doc
        .tokens()
        .filter(|t| crate::segment::is_word(t))
        .map(|t| t.to_lowercase())
        .collect();
    let nwords = doc.word_count.max(1) as f64;
    let per1k = 1000.0 / nwords;
    let nsent = doc.sentences.len().max(1) as f64;

    let mut set = |name: &str, val: f64| {
        if let Some(i) = SCALAR.iter().position(|f| f.name == name) {
            v[i] = if val.is_finite() { val as f32 } else { 0.0 };
        }
    };

    // --- lexical ---
    let total_chars: usize = words.iter().map(|w| w.chars().count()).sum();
    set("mean_word_len", total_chars as f64 / words.len().max(1) as f64);
    let long = words.iter().filter(|w| w.chars().count() >= 7).count();
    set("long_word_rate", long as f64 / words.len().max(1) as f64);
    set("mattr_100", mattr(&words, 100));
    let mut freq: HashMap<&str, usize> = HashMap::new();
    for w in &words {
        *freq.entry(w.as_str()).or_insert(0) += 1;
    }
    set("hapax_rate", hapax_rate(&words));
    let contractions = doc
        .tagged()
        .filter(|(t, id)| {
            t.eq_ignore_ascii_case("n't")
                || (t.starts_with('\'')
                    && t[1..].starts_with(char::is_alphabetic)
                    && tagger.tag_name(*id) != "POS")
        })
        .count();
    set("contraction_rate", contractions as f64 * per1k);

    // --- rhythm ---
    let mut lens = sentence_lengths(doc);
    set("sent_len_mean", mean(&lens));
    set("sent_len_sd", sd(&lens));
    let m = mean(&lens);
    set("burstiness", if m > 0.0 { sd(&lens) / m } else { 0.0 });
    set(
        "short_sent_rate",
        lens.iter().filter(|l| **l < 6.0).count() as f64 / nsent,
    );
    set(
        "long_sent_rate",
        lens.iter().filter(|l| **l > 25.0).count() as f64 / nsent,
    );
    lens.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    set("sent_len_median", percentile(&lens, 0.5));
    set("sent_len_p10", percentile(&lens, 0.10));
    set("sent_len_p90", percentile(&lens, 0.90));
    let paras: Vec<f64> = doc
        .para_sentence_counts
        .iter()
        .map(|c| *c as f64)
        .filter(|c| *c > 0.0)
        .collect();
    set("para_len_mean", mean(&paras));
    set(
        "single_sent_para_rate",
        paras.iter().filter(|c| **c == 1.0).count() as f64 / paras.len().max(1) as f64,
    );

    // --- punctuation ---
    let mut counts: HashMap<char, usize> = HashMap::new();
    for t in doc.tokens() {
        for c in t.chars() {
            if c.is_ascii_punctuation() {
                *counts.entry(c).or_insert(0) += 1;
            }
        }
    }
    let c = |ch: char| *counts.get(&ch).unwrap_or(&0) as f64;
    set("comma_per_1k", c(',') * per1k);
    set("semicolon_per_1k", c(';') * per1k);
    set("colon_per_1k", c(':') * per1k);
    set("exclamation_per_1k", c('!') * per1k);
    set("question_per_1k", c('?') * per1k);
    set("paren_per_1k", (c('(') + c(')')) * per1k);
    // Normalization rewrites every dash to " -- ".
    let dashes = doc.tokens().filter(|t| *t == "--").count();
    set("dash_per_1k", dashes as f64 * per1k);
    set(
        "ellipsis_per_1k",
        doc.tokens().filter(|t| t.contains("...")).count() as f64 * per1k,
    );
    set("quote_per_1k", c('"') * per1k);
    set("comma_per_sentence", c(',') / nsent);

    // --- structure (counted during normalization, before the text was cleaned) ---
    let s = &doc.signals;
    set("heading_per_1k", s.headings as f64 * per1k);
    set("list_item_per_1k", s.list_items as f64 * per1k);
    set(
        "code_per_1k",
        (s.code_blocks + s.inline_code) as f64 * per1k,
    );
    set("url_per_1k", s.urls as f64 * per1k);
    set("emphasis_per_1k", s.emphasis as f64 * per1k);
    let quotes = s.curly_quotes + s.straight_quotes;
    set("curly_quote_pref", preference(s.curly_quotes as f64, quotes as f64));
    let dashes = s.em_dashes + s.double_hyphens;
    set("em_dash_pref", preference(s.em_dashes as f64, dashes as f64));

    // --- syntax, via the M0 tagger ---
    let ntok = doc.sentences.iter().map(|s| s.tokens.len()).sum::<usize>().max(1) as f64;
    let mut tag_counts: HashMap<&str, usize> = HashMap::new();
    for (_, id) in doc.tagged() {
        *tag_counts.entry(tagger.tag_name(id)).or_insert(0) += 1;
    }
    let tc = |names: &[&str]| -> f64 {
        names
            .iter()
            .map(|n| *tag_counts.get(n).unwrap_or(&0) as f64)
            .sum()
    };
    set("noun_rate", tc(&["NN", "NNS", "NNP", "NNPS"]) / ntok);
    set("verb_rate", tc(&["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]) / ntok);
    set("adj_rate", tc(&["JJ", "JJR", "JJS"]) / ntok);
    set("adv_rate", tc(&["RB", "RBR", "RBS"]) / ntok);
    set("pron_rate", tc(&["PRP", "PRP$"]) / ntok);
    set("prep_rate", tc(&["IN"]) / ntok);
    set("conj_rate", tc(&["CC"]) / ntok);
    set("modal_per_1k", tc(&["MD"]) * per1k);

    // Passive voice: a past participle governed by a form of "be". Checking a
    // short left window rather than just the previous token catches "was
    // quietly rewritten" and "has been written".
    let mut passives = 0usize;
    let mut nominalizations = 0usize;
    for sent in &doc.sentences {
        for (i, tok) in sent.tokens.iter().enumerate() {
            let tag = sent.tags.get(i).map(|t| tagger.tag_name(*t)).unwrap_or("");
            if tag == "VBN" {
                let lo = i.saturating_sub(4);
                if sent.tokens[lo..i]
                    .iter()
                    .any(|w| BE_FORMS.contains(&w.to_lowercase().as_str()))
                {
                    passives += 1;
                }
            }
            if matches!(tag, "NN" | "NNS") {
                let w = tok.to_lowercase();
                if w.ends_with("tion")
                    || w.ends_with("tions")
                    || w.ends_with("ment")
                    || w.ends_with("ments")
                    || w.ends_with("ness")
                    || w.ends_with("ity")
                    || w.ends_with("ities")
                {
                    nominalizations += 1;
                }
            }
        }
    }
    set("passive_per_1k", passives as f64 * per1k);
    set("nominalization_per_1k", nominalizations as f64 * per1k);

    let count_in = |set: &[&str]| {
        words.iter().filter(|w| set.contains(&w.as_str())).count() as f64
    };
    set("pron_1sg_per_1k", count_in(FIRST_SINGULAR) * per1k);
    set("pron_1pl_per_1k", count_in(FIRST_PLURAL) * per1k);
    set("pron_2nd_per_1k", count_in(SECOND_PERSON) * per1k);

    let mut open_conj = 0usize;
    let mut open_subj = 0usize;
    for sent in &doc.sentences {
        match sent.tags.first().map(|t| tagger.tag_name(*t)) {
            Some("CC") => open_conj += 1,
            Some("PRP") | Some("DT") | Some("NN") | Some("NNP") | Some("NNS") => open_subj += 1,
            _ => {}
        }
    }
    set("sent_open_conj_rate", open_conj as f64 / nsent);
    set("sent_open_subject_rate", open_subj as f64 / nsent);

    // --- lexical, completed ---
    set("mtld", mtld(&words));
    set("yules_k", yules_k(&freq));
    let latinate = words
        .iter()
        .filter(|w| LATINATE_SUFFIXES.iter().any(|s| w.ends_with(s)))
        .count();
    set("latinate_per_1k", latinate as f64 * per1k);
    let syls: usize = words.iter().map(|w| syllables(w)).sum();
    set(
        "syllables_per_word",
        syls as f64 / words.len().max(1) as f64,
    );
    set(
        "polysyllable_rate",
        words.iter().filter(|w| syllables(w) >= 3).count() as f64 / words.len().max(1) as f64,
    );

    // --- rhythm, completed ---
    set("sent_len_iqr", percentile(&lens, 0.75) - percentile(&lens, 0.25));
    // A short sentence landing right after a long one is the most audible
    // rhythmic move there is, and the one uncalibrated prose never makes.
    let raw_lens = sentence_lengths(doc);
    let mut swings = 0usize;
    for w in raw_lens.windows(2) {
        if w[0] > 25.0 && w[1] < 8.0 {
            swings += 1;
        }
    }
    set(
        "short_after_long_rate",
        swings as f64 / (raw_lens.len().saturating_sub(1)).max(1) as f64,
    );

    // --- punctuation, completed ---
    let (oxford, all) = doc
        .sentences
        .iter()
        .map(|s| series(s, tagger))
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    set("oxford_comma_rate", preference(oxford as f64, all as f64));
    // Possessives only, identified by the POS tag rather than by counting
    // apostrophes: an apostrophe count is dominated by contractions and would
    // just restate contraction_rate, double-weighting one habit in §8.2.
    let possessives = doc
        .tagged()
        .filter(|(_, id)| tagger.tag_name(*id) == "POS")
        .count();
    set("possessive_per_1k", possessives as f64 * per1k);
    let allcaps = doc
        .tokens()
        .filter(|t| {
            !is_placeholder(t)
                && t.chars().count() > 1
                && t.chars().all(|ch| !ch.is_alphabetic() || ch.is_uppercase())
                && t.chars().any(char::is_alphabetic)
        })
        .count();
    set("allcaps_per_1k", allcaps as f64 * per1k);
    let digit_nums = doc
        .tokens()
        .filter(|t| *t == NUM_SENTINEL || t.starts_with(|c: char| c.is_ascii_digit()))
        .count();
    let word_nums = words
        .iter()
        .filter(|w| NUMBER_WORDS.contains(&w.as_str()))
        .count();
    set(
        "numeral_rate",
        preference(digit_nums as f64, (digit_nums + word_nums) as f64),
    );

    // --- syntax, completed ---
    let subordinators = tc(&["WDT", "WRB", "WP"])
        + doc
            .tagged()
            .filter(|(t, id)| {
                tagger.tag_name(*id) == "IN" && SUBORDINATORS.contains(&t.to_lowercase().as_str())
            })
            .count() as f64;
    set("subordinator_per_sentence", subordinators / nsent);
    let expletives = tc(&["EX"])
        + doc
            .sentences
            .iter()
            .flat_map(|s| s.tokens.windows(2))
            .filter(|w| {
                w[0].eq_ignore_ascii_case("it")
                    && matches!(w[1].to_lowercase().as_str(), "is" | "was" | "'s")
            })
            .count() as f64;
    set("expletive_per_1k", expletives * per1k);
    let verbless = doc
        .sentences
        .iter()
        .filter(|s| {
            !s.tags.iter().any(|t| {
                matches!(
                    tagger.tag_name(*t),
                    "VB" | "VBD" | "VBG" | "VBN" | "VBP" | "VBZ" | "MD"
                )
            })
        })
        .count();
    set("fragment_rate", verbless as f64 / nsent);

    // --- discourse and stance ---
    let q_sents = doc
        .sentences
        .iter()
        .filter(|s| s.tokens.last().map(|t| t == "?").unwrap_or(false))
        .count();
    set("question_sent_rate", q_sents as f64 / nsent);
    let imperatives = doc
        .sentences
        .iter()
        .filter(|s| s.tags.first().map(|t| tagger.tag_name(*t)) == Some("VB"))
        .count();
    set("imperative_sent_rate", imperatives as f64 / nsent);
    let lookup = |list: &[&str]| {
        words.iter().filter(|w| list.contains(&w.as_str())).count() as f64
    };
    set("transition_per_1k", lookup(TRANSITIONS) * per1k);
    let openers = doc
        .sentences
        .iter()
        .filter(|s| {
            s.tokens
                .first()
                .map(|t| DISCOURSE_OPENERS.contains(&t.to_lowercase().as_str()))
                .unwrap_or(false)
        })
        .count();
    set("discourse_opener_rate", openers as f64 / nsent);
    let hedges = lookup(HEDGES);
    let boosters = lookup(BOOSTERS);
    set("hedge_per_1k", hedges * per1k);
    set("booster_per_1k", boosters * per1k);
    set("hedge_booster_ratio", preference(hedges, hedges + boosters));
    set("pron_3rd_per_1k", lookup(THIRD_PERSON) * per1k);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::Options;

    #[cfg(feature = "embedded-model")]
    fn vec_for(text: &str) -> Vec<f32> {
        let t = crate::tagger::embedded();
        let d = Doc::from_raw(text, &Options::default(), &t);
        super::super::extract(&d, &t)
    }

    #[test]
    fn stats_helpers() {
        assert_eq!(mean(&[1.0, 2.0, 3.0]), 2.0);
        assert!((sd(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) - 2.138).abs() < 0.01);
        assert_eq!(sd(&[]), 0.0);
        assert_eq!(sd(&[5.0]), 0.0);
        let s = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&s, 0.5), 2.5);
        assert_eq!(percentile(&[], 0.5), 0.0);
    }

    #[test]
    fn mattr_is_length_stable() {
        // The property that makes MATTR usable where raw TTR is not: repeating a
        // varied passage must not collapse the score the way TTR would.
        let base: Vec<String> = (0..300).map(|i| format!("w{}", i % 120)).collect();
        let doubled: Vec<String> = base.iter().chain(base.iter()).cloned().collect();
        let a = mattr(&base, 100);
        let b = mattr(&doubled, 100);
        assert!((a - b).abs() < 0.05, "mattr drifted with length: {a} vs {b}");
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn vector_is_finite_and_sized() {
        let v = vec_for("This is a test. It has two sentences, and a comma.");
        assert_eq!(v.len(), super::super::N_FEATURES);
        assert!(v.iter().all(|x| x.is_finite()), "non-finite feature");
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn empty_document_does_not_divide_by_zero() {
        let v = vec_for("");
        assert_eq!(v.len(), super::super::N_FEATURES);
        assert!(v.iter().all(|x| x.is_finite()));
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn rhythm_separates_uniform_from_varied_prose() {
        let uniform = "The cat sat on the mat today. The dog ran in the park today. \
                       The bird flew to the tree today. The fish swam in the bowl today.";
        let varied = "Stop. The whole argument, which had been rehearsed for weeks by people \
                      who should have known better, collapsed the moment anyone asked what it \
                      was actually for. Nobody spoke. It was over.";
        let i = super::super::index_of("burstiness").unwrap();
        assert!(
            vec_for(varied)[i] > vec_for(uniform)[i] * 2.0,
            "burstiness should separate these clearly"
        );
    }

    #[cfg(feature = "embedded-model")]
    #[test]
    fn passive_voice_is_detected() {
        let i = super::super::index_of("passive_per_1k").unwrap();
        let active = vec_for("She wrote the report. She sent it. She filed it.");
        let passive = vec_for(
            "The report was written by her. It was sent yesterday. It has been filed since.",
        );
        assert!(passive[i] > active[i], "passive {} vs active {}", passive[i], active[i]);
    }
}

#[cfg(all(test, feature = "embedded-model"))]
mod m2_tests {
    use super::*;
    use crate::features::index_of;
    use crate::normalize::Options;

    fn v(text: &str) -> Vec<f32> {
        let t = crate::tagger::embedded();
        let d = Doc::from_raw(text, &Options::default(), &t);
        crate::features::extract(&d, &t)
    }

    fn at(text: &str, feature: &str) -> f32 {
        v(text)[index_of(feature).expect("feature exists")]
    }

    #[test]
    fn hedging_separates_from_boosting() {
        let hedged = "This might possibly work, though it seems somewhat unclear and is \
                      probably rather more complicated than it usually appears to be.";
        let assertive = "This absolutely works. It is clearly and definitely the right answer, \
                         and everyone must obviously accept that it is entirely correct.";
        assert!(at(hedged, "hedge_per_1k") > at(assertive, "hedge_per_1k"));
        assert!(at(assertive, "booster_per_1k") > at(hedged, "booster_per_1k"));
        assert!(at(hedged, "hedge_booster_ratio") > at(assertive, "hedge_booster_ratio"));
    }

    #[test]
    fn register_shows_up_in_latinate_and_syllables() {
        let formal = "The implementation of the organisation's documentation requires \
                      consideration of the qualification and certification requirements.";
        let plain = "We need to write down how it works, and then check that it still works \
                     when we change it.";
        assert!(at(formal, "latinate_per_1k") > at(plain, "latinate_per_1k"));
        assert!(at(formal, "syllables_per_word") > at(plain, "syllables_per_word"));
        assert!(at(formal, "polysyllable_rate") > at(plain, "polysyllable_rate"));
    }

    #[test]
    fn fragments_and_questions_are_detected() {
        let fragments = "Not good. Never was. A mistake from the start. Obviously.";
        let full = "This was not good. It never was good. It was a mistake from the start.";
        assert!(at(fragments, "fragment_rate") > at(full, "fragment_rate"));
        let asking = "Why does this matter? What is it for? Who decided that?";
        assert!(at(asking, "question_sent_rate") > 0.9);
        assert_eq!(at(full, "question_sent_rate"), 0.0);
    }

    #[test]
    fn oxford_comma_is_a_preference_not_a_count() {
        let with = "We brought bread, cheese, and wine. She likes red, white, and rose.";
        let without = "We brought bread, cheese and wine. She likes red, white and rose.";
        assert!(at(with, "oxford_comma_rate") > at(without, "oxford_comma_rate"));
    }

    #[test]
    fn possessives_are_not_just_contractions() {
        // The bug this guards: counting apostrophes makes this feature a
        // restatement of contraction_rate.
        let contractions = "I don't think it's working and we can't tell why it isn't.";
        let possessives = "The dog's collar and the author's voice and Anna's book.";
        assert!(
            at(possessives, "possessive_per_1k") > at(contractions, "possessive_per_1k"),
            "possessive {} vs contraction-heavy {}",
            at(possessives, "possessive_per_1k"),
            at(contractions, "possessive_per_1k")
        );
        assert!(at(contractions, "contraction_rate") > at(possessives, "contraction_rate"));
    }

    #[test]
    fn lexical_diversity_separates_repetitive_from_varied() {
        let repetitive = "The thing is the thing. The thing does the thing to the thing. \
                          The thing was the thing that the thing did to the thing again."
            .repeat(3);
        let varied = "Curious travellers wandered beneath enormous granite arches, sketching \
                      unfamiliar birds while distant thunder rolled across the valley floor \
                      and lanterns flickered against the gathering dusk."
            .repeat(3);
        assert!(at(&varied, "mtld") > at(&repetitive, "mtld"));
        assert!(at(&repetitive, "yules_k") > at(&varied, "yules_k"));
    }

    #[test]
    fn discourse_openers_mark_conversational_register() {
        let casual = "Look, this is fine. Honestly, nobody cares. Anyway, we shipped it.";
        let formal = "This is acceptable. Nobody has raised an objection. The release proceeded.";
        assert!(at(casual, "discourse_opener_rate") > at(formal, "discourse_opener_rate"));
    }

    #[test]
    fn all_features_finite_on_adversarial_inputs() {
        for text in [
            "",
            " ",
            "a",
            "...",
            "?!?!",
            "\u{1F600}\u{1F600}",
            "one two three",
            "```\ncode only\n```",
            "> quoted only\n> more quoted",
        ] {
            let out = v(text);
            assert_eq!(out.len(), crate::features::N_FEATURES);
            assert!(
                out.iter().all(|x| x.is_finite()),
                "non-finite feature for input {text:?}"
            );
        }
    }
}
