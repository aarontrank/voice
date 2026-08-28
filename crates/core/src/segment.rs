//! Paragraphs, sentences, tokens.
//!
//! Sentence boundaries matter more here than in most text pipelines: §6.5's
//! rhythm features — mean length, standard deviation, burstiness — are computed
//! directly from them and are among the most diagnostic features in the whole
//! profile. A splitter that breaks on "Dr. Smith" inflates the short-sentence
//! count and flattens burstiness toward zero.

use unicode_segmentation::UnicodeSegmentation;

/// Words that legitimately end in a period mid-sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "rev", "hon", "gen", "col", "lt",
    "sgt", "capt", "cmdr", "adm", "gov", "sen", "rep", "pres", "supt", "det", "insp", "atty",
    "vs", "etc", "e.g", "i.e", "al", "cf", "approx", "appt", "apt", "dept", "est", "fig", "no",
    "vol", "pp", "ed", "eds", "trans", "univ", "inc", "ltd", "co", "corp", "assn", "bros",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "mon", "tue", "wed", "thu", "fri", "sat", "sun", "a.m", "p.m", "u.s", "u.k", "d.c",
];

pub fn paragraphs(text: &str) -> Vec<&str> {
    text.split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect()
}

fn is_abbreviation(word: &str) -> bool {
    let w = word.trim_end_matches('.').to_lowercase();
    if w.is_empty() {
        return false;
    }
    // A single letter followed by a period is an initial ("J. R. R. Tolkien").
    if w.chars().count() == 1 && w.chars().all(|c| c.is_alphabetic()) {
        return true;
    }
    ABBREVIATIONS.contains(&w.as_str())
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

            let ends_para = j >= chars.len() || chars[j] == '\n';
            let followed_by_space = j < chars.len() && chars[j].is_whitespace();

            let next_starts_sentence = chars[j..]
                .iter()
                .find(|c| !c.is_whitespace())
                .map(|c| c.is_uppercase() || c.is_numeric() || *c == '"' || *c == '\u{201C}')
                .unwrap_or(true);

            let last_word = cur
                .trim_end_matches(['"', '\'', ')', ']'])
                .trim_end_matches(['.', '!', '?'])
                .rsplit([' ', '\n', '\t'])
                .next()
                .unwrap_or("");
            let abbrev = c == '.' && is_abbreviation(last_word);

            if ends_para || (followed_by_space && next_starts_sentence && !abbrev) {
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
    const CLITICS: &[&str] = &["'s", "'re", "'ve", "'ll", "'d", "'m", "'em"];
    let mut out = Vec::new();

    for raw in sentence.split_whitespace() {
        let mut word = raw;
        let mut trailing: Vec<String> = Vec::new();

        // Leading punctuation.
        while let Some(c) = word.chars().next() {
            if matches!(c, '(' | '[' | '{' | '"' | '\u{201C}' | '\u{2018}') {
                out.push(c.to_string());
                word = &word[c.len_utf8()..];
            } else {
                break;
            }
        }
        // Trailing punctuation, collected in reverse then re-ordered.
        while let Some(c) = word.chars().last() {
            if matches!(
                c,
                '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\u{201D}' | '\u{2019}'
            ) {
                // Keep the period on a known abbreviation or an initial.
                if c == '.' && is_abbreviation(word) {
                    break;
                }
                trailing.push(c.to_string());
                word = &word[..word.len() - c.len_utf8()];
            } else {
                break;
            }
        }

        if !word.is_empty() {
            let lower = word.to_lowercase();
            if let Some(idx) = lower.find("n't") {
                if idx > 0 {
                    out.push(word[..idx].to_string());
                    out.push(word[idx..].to_string());
                    word = "";
                }
            }
            if !word.is_empty() {
                let mut split = None;
                for cl in CLITICS {
                    if lower.len() > cl.len() && lower.ends_with(cl) {
                        split = Some(word.len() - cl.len());
                        break;
                    }
                }
                match split {
                    Some(i) => {
                        out.push(word[..i].to_string());
                        out.push(word[i..].to_string());
                    }
                    None => out.push(word.to_string()),
                }
            }
        }

        trailing.reverse();
        out.extend(trailing);
    }
    out
}

/// Tokens that count as words for rate denominators: at least one letter.
pub fn is_word(tok: &str) -> bool {
    tok.chars().any(char::is_alphabetic)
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
