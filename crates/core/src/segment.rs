//! Paragraphs, sentences, tokens.
//!
//! Sentence boundaries matter more here than in most text pipelines: §6.5's
//! rhythm features — mean length, standard deviation, burstiness — are computed
//! directly from them and are among the most diagnostic features in the whole
//! profile. A splitter that breaks on "Dr. Smith" inflates the short-sentence
//! count and flattens burstiness toward zero.

use crate::features::wordlists::FUNCTION_WORDS;
use crate::normalize::{BREAK, CODE_SENTINEL, EMAIL_SENTINEL, NUM_SENTINEL, URL_SENTINEL};
use unicode_segmentation::UnicodeSegmentation;

/// Never end a sentence, whatever follows.
const ALWAYS_ABBREVIATED: &[&str] = &["mr", "mrs", "ms", "dr", "prof", "vs", "e.g", "i.e", "cf"];

/// Titles, written with a capital and followed by a name. Lowercase, most of
/// these are ordinary words ("a sales rep.").
const TITLES: &[&str] = &[
    "rev", "hon", "gen", "col", "lt", "sgt", "capt", "cmdr", "adm", "gov", "sen", "rep", "pres",
    "supt", "det", "insp", "atty", "mt", "messrs", "mme",
];

/// Abbreviations only in front of a number ("No. 5", "pp. 3").
const BEFORE_NUMBER: &[&str] = &["no", "nos", "fig", "figs", "vol", "vols", "pp", "apt"];

/// Dates that are also words: abbreviations only beside the rest of a date.
const WORDLIKE_DATES: &[&str] = &["mar", "mon", "wed", "sat", "sun"];
const DATES: &[&str] = &[
    "jan", "feb", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "tue", "tues",
    "thu", "thur", "thurs", "fri",
];

/// Can close a sentence as well as sit inside one ("Acme Inc. The pay is good").
const MAYBE_FINAL: &[&str] = &[
    "sr", "jr", "st", "etc", "al", "approx", "appt", "dept", "est", "ed", "eds", "trans", "univ",
    "inc", "ltd", "co", "corp", "assn", "bros", "a.m", "p.m", "u.s", "u.k", "d.c", "ph.d",
];

/// Words that really do begin with an apostrophe, so the mark is not a quote.
const APOSTROPHE_FIRST: &[&str] = &[
    "tis", "twas", "twere", "twill", "twould", "em", "cause", "til", "till", "round", "bout", "n",
    "im", "er", "e", "s", "re", "ve", "ll", "d", "m",
];
/// Words that end in one, beyond the dropped g of "goin'".
const APOSTROPHE_LAST: &[&str] = &["o", "th", "an", "ol", "lil", "li", "wi", "'n"];

/// Every list that decides where tokens and sentences end, for `schema_version`.
pub(crate) const LEXICONS: &[&[&str]] = &[
    ALWAYS_ABBREVIATED,
    TITLES,
    BEFORE_NUMBER,
    WORDLIKE_DATES,
    DATES,
    MAYBE_FINAL,
    APOSTROPHE_FIRST,
    APOSTROPHE_LAST,
];

const OPENERS: &[char] = &['(', '[', '{', '"', '\'', '\u{201C}', '\u{2018}'];

pub fn paragraphs(text: &str) -> Vec<&str> {
    text.split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect()
}

/// A lone letter and its period, as in "J. Smith".
fn is_initial(word: &str) -> bool {
    let mut c = word.chars();
    c.next().is_some_and(char::is_uppercase) && c.next() == Some('.') && c.next().is_none()
}

/// Whether the period closing `word` abbreviates it, judged by the word before
/// and the word after, which is empty at the end of the text.
fn is_abbreviation(prev: &str, word: &str, next: &str) -> bool {
    let word = word.trim_start_matches(OPENERS).trim_end_matches('.');
    let next = next.trim_start_matches(OPENERS);
    let w = word.to_lowercase();
    let is = |list: &[&str]| list.contains(&w.as_str());
    let capital = word.starts_with(char::is_uppercase);
    let before_number = next.starts_with(|c: char| c.is_ascii_digit());

    if is(ALWAYS_ABBREVIATED) {
        return true;
    }
    if is(TITLES) {
        return capital && next.starts_with(char::is_uppercase);
    }
    if is(BEFORE_NUMBER) {
        // "Vol. II", "Fig. B"; never "No. I disagree".
        let label = next.trim_end_matches(|c: char| !c.is_alphanumeric());
        let lettered = capital
            && !w.starts_with("no")
            && !label.is_empty()
            && (label.chars().all(|c| "IVXLC".contains(c))
                || (label.len() == 1 && label.chars().all(|c| c.is_ascii_uppercase())));
        return before_number || lettered;
    }
    if is(WORDLIKE_DATES) || is(DATES) {
        let n: String = next.chars().take_while(|c| c.is_alphabetic()).collect();
        let month_or_day = [
            "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        ]
        .iter()
        .any(|m| n.to_lowercase().starts_with(m) && n.starts_with(char::is_uppercase));
        if is(WORDLIKE_DATES) {
            return capital && (before_number || month_or_day);
        }
        return capital && (before_number || month_or_day || !opens_a_sentence(next));
    }
    let letter = word.chars().count() == 1 && word.chars().all(char::is_alphabetic);
    if w == "i" {
        // The pronoun, unless it stands in a run of initials.
        return is_initial(next) || is_initial(prev.trim_start_matches(OPENERS));
    }
    if letter {
        return !next.is_empty() && !opens_a_sentence(next);
    }
    let initials = w.contains('.') && w.split('.').all(|p| p.chars().count() == 1 && p.chars().all(char::is_alphabetic));
    (is(MAYBE_FINAL) || initials) && !opens_a_sentence(next)
}

/// A capitalized function word is far more often a new sentence than a name.
fn opens_a_sentence(next: &str) -> bool {
    let n: String = next.chars().take_while(|c| c.is_alphabetic()).collect();
    let l = n.to_lowercase();
    n.starts_with(char::is_uppercase)
        && !is_initial(next)
        && !matches!(l.as_str(), "will" | "may")
        && FUNCTION_WORDS.binary_search(&l.as_str()).is_ok()
}

/// Splits into sentences. Conservative by design: when the evidence for a
/// boundary is ambiguous, it does not split, because a missed boundary distorts
/// the rhythm statistics less than a spurious one.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        if c == BREAK {
            let s = cur.trim();
            if !s.is_empty() {
                out.push(s.to_string());
            }
            cur.clear();
            i += 1;
            continue;
        }
        cur.push(c);

        if matches!(c, '.' | '!' | '?') {
            // Consume any run of terminators and trailing closers.
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j], '.' | '!' | '?') {
                cur.push(chars[j]);
                j += 1;
            }
            while j < chars.len() && matches!(chars[j], '"' | '\'' | ')' | ']' | '\u{201D}') {
                cur.push(chars[j]);
                j += 1;
            }

            let at_end = j >= chars.len();
            let followed_by_space = !at_end && chars[j].is_whitespace();
            let next: String = chars[j..]
                .iter()
                .skip_while(|c| c.is_whitespace())
                .take_while(|c| !c.is_whitespace())
                .collect();
            let next_starts_sentence = next.starts_with(['"', '\u{201C}'])
                || next
                    .trim_start_matches(OPENERS)
                    .starts_with(|c: char| c.is_uppercase() || c.is_numeric() || c == '\u{2766}');
            // Lowercase writers: a lone period that ends a line ends a sentence.
            // After a quote or "?" the line may just be wrapped: "What?"\nshe said.
            let line_end = c == '.' && j == i + 1 && chars.get(j) == Some(&'\n');

            let mut before = cur
                .trim_end_matches(['"', '\'', ')', ']'])
                .rsplit(char::is_whitespace);
            let last_word = before.next().unwrap_or("");
            let single_period = c == '.' && last_word.ends_with('.') && !last_word.ends_with("..");
            let abbrev = single_period
                && is_abbreviation(
                    before.find(|w| !w.is_empty()).unwrap_or(""),
                    last_word,
                    &next,
                );

            if at_end
                || (followed_by_space && (next_starts_sentence || line_end) && !abbrev)
            {
                let s = cur.trim();
                if !s.is_empty() {
                    out.push(s.to_string());
                }
                cur.clear();
            }
            i = j;
            continue;
        }
        i += 1;
    }

    let s = cur.trim();
    if !s.is_empty() {
        out.push(s.to_string());
    }
    out
}

/// PTB-style tokenization: punctuation separated, contractions split.
///
/// The split has to match the treebank the tagger was trained on (§13.2) or
/// tagging accuracy degrades on exactly the informal text this tool cares about
/// — UD splits "don't" into "do" + "n't", and a tagger that never saw "don't"
/// as one token has no idea what to do with it.
pub fn tokenize(sentence: &str) -> Vec<String> {
    let mut out = Vec::new();
    let spaced = space_ellipses(sentence);
    let chunks: Vec<&str> = spaced.split_whitespace().collect();
    // Inside an open single quotation, a closing "'" is a quote mark even on a
    // word that could drop a letter.
    let mut open_single = false;

    for (i, raw) in chunks.iter().enumerate() {
        let mut word = *raw;
        if word.starts_with("..") && word.trim_start_matches('.').is_empty() {
            out.push(word.to_string());
            continue;
        }
        let mut trailing: Vec<String> = Vec::new();

        // Leading punctuation.
        while let Some(c) = word.chars().next() {
            let opens = match c {
                '\'' => !leading_apostrophe(&word[1..]),
                _ => OPENERS.contains(&c),
            };
            if !opens {
                break;
            }
            open_single |= c == '\'' && word.len() > 1;
            out.push(c.to_string());
            word = &word[c.len_utf8()..];
        }
        // Trailing punctuation, collected in reverse then re-ordered.
        while let Some(c) = word.chars().last() {
            if !matches!(
                c,
                '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\'' | '\u{201D}' | '\u{2019}'
            ) {
                break;
            }
            // Keep the period on a known abbreviation or an initial.
            if c == '.' {
                let prev = if i > 0 { chunks[i - 1] } else { "" };
                let next = chunks.get(i + 1).copied().unwrap_or("");
                if is_abbreviation(prev, word, next) {
                    break;
                }
            }
            if c == '\'' {
                if !open_single && trailing_apostrophe(&word[..word.len() - 1]) {
                    break;
                }
                open_single = false;
            }
            trailing.push(c.to_string());
            word = &word[..word.len() - c.len_utf8()];
        }

        push_word(word, &mut out);
        trailing.reverse();
        out.extend(trailing);
    }
    out
}

/// Sets runs of three or more dots apart from the words around them.
fn space_ellipses(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find("...") {
        let run = rest.len() - at - rest[at..].trim_start_matches('.').len();
        out.push_str(&rest[..at]);
        out.push(' ');
        out.push_str(&rest[at..at + run]);
        out.push(' ');
        rest = &rest[at + run..];
    }
    out.push_str(rest);
    out
}

fn leading_apostrophe(rest: &str) -> bool {
    let w: String = rest.chars().take_while(|c| c.is_alphabetic()).collect();
    rest.starts_with(|c: char| c.is_ascii_digit())
        || APOSTROPHE_FIRST.contains(&w.to_lowercase().as_str())
}

fn trailing_apostrophe(word: &str) -> bool {
    let w = word.to_lowercase();
    (w.ends_with("in") && w.len() > 3) || APOSTROPHE_LAST.contains(&w.as_str())
}

fn push_word(word: &str, out: &mut Vec<String>) {
    const CLITICS: &[&str] = &["'s", "'re", "'ve", "'ll", "'d", "'m", "'em"];
    if word.is_empty() {
        return;
    }
    // ASCII-only, so offsets into it are offsets into `word`.
    let lower = word.to_ascii_lowercase();
    let split = lower.find("n't").filter(|i| *i > 0).or_else(|| {
        CLITICS
            .iter()
            .find(|cl| lower.len() > cl.len() && lower.ends_with(*cl))
            .map(|cl| word.len() - cl.len())
    });
    let (stem, clitic) = word.split_at(split.unwrap_or(word.len()));
    // Whatever is glued to a placeholder ("`foo`-style") is part of the thing it
    // stands for.
    let placeholder = PLACEHOLDERS.iter().find(|p| stem.contains(**p));
    out.push(placeholder.map_or(stem, |p| *p).to_string());
    if !clitic.is_empty() {
        out.push(clitic.to_string());
    }
}

const PLACEHOLDERS: &[&str] = &[CODE_SENTINEL, URL_SENTINEL, EMAIL_SENTINEL, NUM_SENTINEL];

/// A stand-in for code, a URL, an email address or a long number. It takes up a
/// word's place in a sentence but is nobody's vocabulary.
pub fn is_placeholder(tok: &str) -> bool {
    PLACEHOLDERS.contains(&tok)
}

/// Tokens that count as words for rate denominators: at least one letter.
pub fn is_word(tok: &str) -> bool {
    tok.chars().any(char::is_alphabetic) && !is_placeholder(tok)
}

pub fn word_count(text: &str) -> u64 {
    text.unicode_words().count() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_paragraphs() {
        assert_eq!(paragraphs("a\n\nb\n\n\n\nc"), vec!["a", "b", "c"]);
        assert!(paragraphs("").is_empty());
    }

    #[test]
    fn splits_plain_sentences() {
        let s = sentences("One thing. Two things! Three? Yes.");
        assert_eq!(s.len(), 4);
        assert_eq!(s[0], "One thing.");
        assert_eq!(s[2], "Three?");
    }

    #[test]
    fn does_not_split_on_abbreviations() {
        let s = sentences("Dr. Smith went to Washington. He liked it.");
        assert_eq!(s.len(), 2, "got {s:?}");
        assert!(s[0].starts_with("Dr. Smith"));
    }

    #[test]
    fn does_not_split_on_initials() {
        let s = sentences("J. R. R. Tolkien wrote books. Many books.");
        assert_eq!(s.len(), 2, "got {s:?}");
    }

    #[test]
    fn handles_quotes_and_terminator_runs() {
        let s = sentences("\"Stop!\" she said. Then silence...");
        assert_eq!(s.len(), 2, "got {s:?}");
    }

    #[test]
    fn tokenizes_ptb_style() {
        assert_eq!(tokenize("Hello, world."), vec!["Hello", ",", "world", "."]);
        assert_eq!(tokenize("don't"), vec!["do", "n't"]);
        assert_eq!(tokenize("it's"), vec!["it", "'s"]);
        assert_eq!(tokenize("(yes)"), vec!["(", "yes", ")"]);
        assert_eq!(tokenize("Dr. Smith"), vec!["Dr.", "Smith"]);
    }

    #[test]
    fn tokenizer_is_total() {
        for s in ["", "   ", "...", "\u{2014}", "a", "'", "\u{1F600}"] {
            let _ = tokenize(s);
        }
    }
}
