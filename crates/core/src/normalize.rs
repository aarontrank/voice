//! Turning a file into the prose that actually gets analyzed.
//!
//! This is the least glamorous module and one of the most consequential. §5
//! calls quoted text "the single biggest contaminant": an email archive that
//! keeps reply chains, or a blog that keeps pull-quotes, trains the profile on
//! other people's voices and there is no downstream signal that anything went
//! wrong — the scores just quietly describe someone else.
//!
//! Everything removed is *counted* first. Code density, link density and
//! heading rate are real stylistic signals (§6.6); it is only their contents
//! that would pollute the lexical statistics.

use regex::{Captures, Regex};
use std::borrow::Cow;
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

/// Structural facts observed while cleaning, kept as features even though the
/// underlying text is gone.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Signals {
    pub code_blocks: u32,
    pub inline_code: u32,
    pub quoted_lines: u32,
    pub urls: u32,
    pub emails: u32,
    pub headings: u32,
    pub list_items: u32,
    pub emphasis: u32,
    /// Glyph habits in the author's prose, counted before canonicalization: which
    /// dash and which quote mark someone reaches for is a strong idiolect tell
    /// (§6.6).
    pub curly_quotes: u32,
    pub straight_quotes: u32,
    pub em_dashes: u32,
    pub double_hyphens: u32,
    pub ellipsis_char: u32,
    pub ellipsis_dots: u32,
}

#[derive(Debug, Clone)]
pub struct Normalized {
    pub text: String,
    pub signals: Signals,
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        fn $name() -> &'static Regex {
            static R: OnceLock<Regex> = OnceLock::new();
            R.get_or_init(|| Regex::new($pat).expect("static regex"))
        }
    };
}

// The first line has to look like metadata: a document may simply open with a
// horizontal rule and use another one later.
re!(
    front_matter,
    r#"\A(?s:---[ \t]*\n(?:#[^\n]*\n)*[\w"'. -]{1,40}:\s.*?\n---|\+\+\+[ \t]*\n(?:#[^\n]*\n)*(?:\[|[\w"'-]+[ \t]*=).*?\n\+\+\+)[ \t]*(?:\n|\z)"#
);
re!(fence, r"^[ \t]*(?:(?:[-*+]|\d{1,3}[.)])[ \t]+)?(`{3,}|~{3,})[^`]*$");
re!(inline_code, r"```[^`\n]+```|``[^`\n]+``|`[^`\n]+`");
re!(html_comment, r"(?s)<!--.*?-->");
re!(reply_header, r"(?mi)^\s*On .{0,120}\bwrote:\s*$");
re!(quote_marker, r"^[ \t]*>[> \t]*");
re!(url, r"(?i)\b(?:https?://|www\.)[^\s\u{2766}]+");
re!(email, r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b");
re!(long_number, r"\b\d[\d,]{4,}(?:\.\d+)?\b");
re!(heading, r"^[ \t]*#{1,6}[ \t]+\S");
re!(underline, r"^[ \t]*(?:={3,}|-{3,})[ \t]*$");
re!(
    rule,
    r"^[ \t]*(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,}|(?:=[ \t]*){3,}|(?:~[ \t]*){3,})$"
);
re!(table_rule, r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$");
re!(table_row, r"^[ \t]*\|.*\|[ \t]*$");
re!(
    list_item,
    r"^[ \t]*(?:[-*+\u{2022}]|(?P<n>\d{1,3})[.)])[ \t]+(?:\[[ xX]\][ \t]+)?(?P<text>\S.*)$"
);
// Emphasis may run over one line wrap, never over a list item or a paragraph.
// No backreferences in the `regex` crate (that is what buys the linear-time
// guarantee), so each delimiter is spelled out.
re!(
    emphasis,
    r"(?x)
    \*{1,3} (?P<a> [^*\s] (?: [^*\n\u{2028}]* (?:\n[^*\n\u{2028}]+)? [^*\s] )? ) \*{1,3}
    | _{1,3} (?P<b> [^_\s] (?: [^_\n\u{2028}]* (?:\n[^_\n\u{2028}]+)? [^_\s] )? ) _{1,3}"
);
re!(image, r"!\[[^\]\n]*\]\((?:[^()\n]|\([^()\n]*\))*\)");
re!(
    link,
    r"\[(?P<text>[^\]\n]*)\](?:\((?:[^()\n]|\([^()\n]*\))*\)|\[[^\]\n]*\])"
);
re!(ref_def, r"(?m)^\[[^\]\n]+\]:[ \t]*\S+.*$");
re!(
    dash,
    r"(?P<l>\s*)(?:(?P<em>[\u{2014}\u{2015}]+)|(?P<hh>-{2,})|(?P<en>[\u{2013}-]))(?P<r>\s*)"
);
re!(spaced_dots, r"\.(?:[ \u{A0}]\.){2,}");
re!(blank_runs, r"\n{3,}");
re!(spaces, r"[ \t]{2,}");

pub struct Options {
    /// §5: on by default. Quoted material is someone else's voice.
    pub strip_quotes: bool,
    pub keep_code: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            strip_quotes: true,
            keep_code: false,
        }
    }
}

/// Sentinels stand in for removed spans so that *rates* survive even though the
/// content does not, and so sentence and token counts stay honest. They keep
/// their letters because the tagger reads them as nouns; `segment::is_word`
/// is what keeps them out of the word statistics.
pub const CODE_SENTINEL: &str = "\u{2766}CODE\u{2766}";
pub const URL_SENTINEL: &str = "\u{2766}URL\u{2766}";
pub const EMAIL_SENTINEL: &str = "\u{2766}EMAIL\u{2766}";
pub const NUM_SENTINEL: &str = "\u{2766}NUM\u{2766}";

/// Ends a sentence where the author used layout instead of punctuation. The
/// segmenter splits on it and never emits it. It counts as whitespace, so code
/// that ignores it still sees separate words.
pub const BREAK: char = '\u{2028}';

pub fn normalize(raw: &str, opts: &Options) -> Normalized {
    let mut sig = Signals::default();

    let mut t: String = raw.trim_start_matches('\u{FEFF}').nfc().collect();
    t = t
        .replace("\r\n", "\n")
        .replace(BREAK, "\n")
        .replace('\u{2029}', "\n\n");

    t = front_matter().replace(&t, "").into_owned();
    t = html_comment().replace_all(&t, "").into_owned();
    t = ref_def().replace_all(&t, "").into_owned();
    if opts.strip_quotes {
        t = reply_header().replace_all(&t, "").into_owned();
    }
    t = blocks(&t, opts, &mut sig);

    sig.inline_code = inline_code().find_iter(&t).count() as u32;
    if !opts.keep_code {
        t = inline_code().replace_all(&t, CODE_SENTINEL).into_owned();
    }

    // Link text is the author's own writing; the target is not.
    t = image().replace_all(&t, "").into_owned();
    t = link()
        .replace_all(&t, |c: &Captures| {
            // A bare URL used as its own link text is counted below.
            sig.urls += !url().is_match(&c["text"]) as u32;
            c["text"].to_string()
        })
        .into_owned();
    sig.emails = email().find_iter(&t).count() as u32;
    t = email().replace_all(&t, EMAIL_SENTINEL).into_owned();
    t = url()
        .replace_all(&t, |c: &Captures| {
            sig.urls += 1;
            // Punctuation after a URL belongs to the sentence around it.
            let closers: &[char] = if c[0].contains('(') {
                &['.', ',', ';', ':', '!', '?', '"', '\'', '\u{201D}', '\u{2019}']
            } else {
                &['.', ',', ';', ':', '!', '?', '"', '\'', '\u{201D}', '\u{2019}', ')', ']']
            };
            format!("{URL_SENTINEL}{}", &c[0][c[0].trim_end_matches(closers).len()..])
        })
        .into_owned();

    // Twice, so that emphasis inside emphasis is unwrapped too.
    for _ in 0..2 {
        t = strip_emphasis(&t, &mut sig);
    }

    // Which dash and which quote mark someone reaches for is counted here: only
    // their prose is left, and nothing has been canonicalized yet.
    sig.curly_quotes = t
        .matches(['\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}'])
        .count() as u32;
    sig.straight_quotes = t.matches(['"', '\'']).count() as u32;
    sig.ellipsis_char = t.matches('\u{2026}').count() as u32;
    t = spaced_dots().replace_all(&t, "...").into_owned();
    sig.ellipsis_dots = t.matches("...").count() as u32;
    t = t
        .replace(['\u{2018}', '\u{2019}'], "'")
        .replace(['\u{201C}', '\u{201D}'], "\"")
        .replace('\u{2026}', "...")
        .replace('\u{00A0}', " ");
    t = canonical_dashes(&t, &mut sig);
    t = long_number().replace_all(&t, NUM_SENTINEL).into_owned();

    t = spaces().replace_all(&t, " ").into_owned();
    t = blank_runs().replace_all(&t, "\n\n").into_owned();

    Normalized {
        text: t.trim().to_string(),
        signals: sig,
    }
}

/// Drops fenced code, tables, headings, rules and quoted lines, and turns each
/// list item into a sentence of its own.
fn blocks(text: &str, opts: &Options, sig: &mut Signals) -> String {
    let lines: Vec<Cow<str>> = text
        .split('\n')
        .map(|l| {
            if opts.strip_quotes {
                Cow::Borrowed(l)
            } else {
                quote_marker().replace(l, "")
            }
        })
        .collect();
    let blank = |i: usize| lines.get(i).is_none_or(|l| l.trim().is_empty());
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut in_list = false;
    let mut i = 0;

    while i < lines.len() {
        let line = &*lines[i];
        let after_blank = out.last().is_none_or(|l| l.is_empty());
        i += 1;

        if let Some(open) = fence().captures(line) {
            let closes = |l: &Cow<str>| {
                let l = l.trim();
                l.starts_with(&open[1]) && l.trim_start_matches(&open[1][..1]).is_empty()
            };
            // An opening with no close is a typo, not the rest of the document.
            if let Some(n) = lines[i..].iter().position(closes) {
                sig.code_blocks += 1;
                if opts.keep_code {
                    out.extend(lines[i..i + n].iter().map(|l| l.to_string()));
                }
                i += n + 1;
            }
            out.push(String::new());
        } else if opts.strip_quotes && quote_marker().is_match(line) {
            sig.quoted_lines += 1;
            out.push(String::new());
        } else if line.contains('|')
            && lines
                .get(i)
                .is_some_and(|l| l.contains('|') && table_rule().is_match(l))
        {
            while i < lines.len() && lines[i].contains('|') {
                i += 1;
            }
            out.push(String::new());
        } else if line.trim().is_empty() || rule().is_match(line) || table_row().is_match(line) {
            out.push(String::new());
        } else if heading().is_match(line) {
            sig.headings += 1;
            out.push(String::new());
        } else if after_blank
            && !blank(i)
            && underline().is_match(&lines[i])
            && !line
                .trim_end_matches([' ', '\t', ')', ']', '*', '_', '"', '\'', '\u{201D}', '\u{2019}'])
                .ends_with(['.', ',', ';', ':', '!', '?', '\u{2026}'])
            && !list_item().is_match(line)
        {
            sig.headings += 1;
            i += 1;
            out.push(String::new());
        } else {
            // A number at a line wrap ("in chapter\n12. Then") is prose: only
            // "1." can start a numbered list in the middle of a paragraph.
            let item = list_item().captures(line).filter(|c| {
                in_list || after_blank || c.name("n").is_none_or(|n| n.as_str() == "1")
            });
            if let Some(c) = item {
                sig.list_items += 1;
                in_list = true;
                out.push(format!("{BREAK}{}", c["text"].trim_end()));
                continue;
            }
            let indented = line.starts_with([' ', '\t']);
            // A long or lowercase line under an item is the item, wrapped.
            let new_sentence = in_list
                && !after_blank
                && !indented
                && line.starts_with(char::is_uppercase)
                && out.last().is_some_and(|l| l.chars().count() < 50);
            if new_sentence || (after_blank && !indented) {
                in_list = false;
            }
            let line = line.trim();
            out.push(if new_sentence {
                format!("{BREAK}{line}")
            } else {
                line.to_string()
            });
        }
    }
    out.join("\n")
}

fn strip_emphasis(t: &str, sig: &mut Signals) -> String {
    emphasis()
        .replace_all(t, |c: &Captures| {
            let m = c.get(0).expect("whole match");
            let inside_word = |ch: Option<char>| ch.is_some_and(char::is_alphanumeric);
            if c.name("b").is_some()
                && (inside_word(t[..m.start()].chars().next_back())
                    || inside_word(t[m.end()..].chars().next()))
            {
                return m.as_str().to_string();
            }
            sig.emphasis += 1;
            c.name("a").or(c.name("b")).expect("one side matched").as_str().to_string()
        })
        .into_owned()
}

/// Rewrites every dash to " -- " and every number range to a plain hyphen,
/// counting which glyph the author chose for the dashes.
fn canonical_dashes(t: &str, sig: &mut Signals) -> String {
    dash()
        .replace_all(t, |c: &Captures| {
            let m = c.get(0).expect("whole match");
            let (l, r) = (&c["l"], &c["r"]);
            let before = &t[..m.start()];
            let after = &t[m.end()..];
            let has_glyph = |g: &str| c.name(g).is_some();
            let spaced = !l.is_empty() || !r.is_empty();
            let one_line = !m.as_str().contains(['\n', BREAK]);

            let left_number = before
                .rsplit(|ch: char| ch.is_whitespace() || "-\u{2013}\u{2014}".contains(ch))
                .next()
                .is_some_and(|w| w.contains(|ch: char| ch.is_ascii_digit()));
            let right_number = after
                .trim_start_matches(['$', '\u{A3}', '\u{20AC}'])
                .starts_with(|ch: char| ch.is_ascii_digit());
            if left_number && right_number && one_line && (!spaced || has_glyph("en")) {
                return "-".to_string();
            }
            // A hyphen is a dash only when it stands alone between words.
            if has_glyph("en")
                && m.as_str().contains('-')
                && (l.is_empty() || r.is_empty() || before.is_empty() || after.is_empty())
            {
                return m.as_str().to_string();
            }
            if has_glyph("hh") {
                // "--force" is a flag; "word\n--word" is a wrapped dash.
                if (l.ends_with([' ', '\t']) || before.is_empty())
                    && r.is_empty()
                    && after.starts_with(char::is_alphanumeric)
                {
                    return m.as_str().to_string();
                }
                sig.double_hyphens += 1;
            } else if has_glyph("em") {
                sig.em_dashes += 1;
            }
            // Keep paragraph and item breaks that sit beside the dash.
            let keep = |s: &str| match s.contains(['\n', BREAK]) {
                true => s.to_string(),
                false => " ".to_string(),
            };
            format!("{} -- {}", keep(l), keep(r))
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(s: &str) -> Normalized {
        normalize(s, &Options::default())
    }

    #[test]
    fn strips_front_matter() {
        let n = norm("---\ntitle: Hi\n---\nReal text here.");
        assert_eq!(n.text, "Real text here.");
    }

    #[test]
    fn quoted_replies_are_removed_and_counted() {
        let n = norm("On Tue, someone wrote:\n> their words\n> more of theirs\n\nMy reply.");
        assert!(!n.text.contains("their words"), "got: {:?}", n.text);
        assert!(n.text.contains("My reply."));
        assert_eq!(n.signals.quoted_lines, 2);
    }

    #[test]
    fn inline_code_becomes_a_sentinel_and_all_code_is_counted() {
        let n = norm("Before.\n\n```rust\nfn main() {}\n```\n\nAfter with `inline` too.");
        assert!(!n.text.contains("fn main"));
        assert!(n.text.contains(CODE_SENTINEL));
        assert_eq!(n.signals.code_blocks, 1);
        assert_eq!(n.signals.inline_code, 1);
    }

    #[test]
    fn glyph_habits_survive_canonicalization() {
        let n = norm("She said \u{201C}hello\u{201D} \u{2014} then left\u{2026}");
        assert_eq!(n.signals.curly_quotes, 2);
        assert_eq!(n.signals.em_dashes, 1);
        assert_eq!(n.signals.ellipsis_char, 1);
        // ...while the text itself is canonical.
        assert!(n.text.contains('"'));
        assert!(!n.text.contains('\u{201C}'));
    }

    #[test]
    fn link_text_is_kept_target_is_not() {
        let n = norm("See [my earlier post](https://example.com/x) for details.");
        assert!(n.text.contains("my earlier post"));
        assert!(!n.text.contains("example.com"));
    }

    #[test]
    fn structure_is_counted_then_flattened() {
        let n = norm("# Heading\n\n- one\n- two\n\nBody **bold** text.");
        assert_eq!(n.signals.headings, 1);
        assert_eq!(n.signals.list_items, 2);
        assert_eq!(n.signals.emphasis, 1);
        assert!(n.text.contains("bold"));
        assert!(!n.text.contains('#'));
    }

    #[test]
    fn empty_and_whitespace_inputs_are_safe() {
        assert_eq!(norm("").text, "");
        assert_eq!(norm("   \n\n  ").text, "");
    }
}
