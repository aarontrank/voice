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

use regex::Regex;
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
    /// Raw glyph habits, counted before canonicalization: which dash and which
    /// quote mark someone reaches for is a strong idiolect tell (§6.6).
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

re!(
    front_matter,
    r"(?s)\A(?:---|\+\+\+)\r?\n.*?\r?\n(?:---|\+\+\+)\r?\n"
);
re!(fenced_code, r"(?sm)^[ \t]*(?:```|~~~).*?(?:```|~~~)[ \t]*$");
re!(inline_code, r"`[^`\n]+`");
re!(html_comment, r"(?s)<!--.*?-->");
re!(reply_header, r"(?mi)^\s*On .{0,120}\bwrote:\s*$");
re!(quote_line, r"(?m)^\s*>.*$");
re!(url, r"(?i)\b(?:https?://|www\.)\S+");
re!(email, r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b");
re!(long_number, r"\b\d[\d,]{4,}(?:\.\d+)?\b");
re!(heading, r"(?m)^[ \t]*#{1,6}[ \t]+");
re!(list_item, r"(?m)^[ \t]*(?:[-*+]|\d+[.)])[ \t]+");
// No backreferences in the `regex` crate (that is what buys the linear-time
// guarantee), so each delimiter pair is spelled out. Exactly one group can
// match, so the replacement concatenates all four.
re!(
    emphasis,
    r"(?:\*\*(?P<a>[^*\n]+)\*\*|__(?P<b>[^_\n]+)__|\*(?P<c>[^*\n]+)\*|_(?P<d>[^_\n]+)_)"
);
re!(link, r"\[(?P<text>[^\]\n]*)\]\([^)\n]*\)");
re!(ref_def, r"(?m)^\[[^\]]+\]:\s*\S+.*$");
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
/// content does not, and so sentence and token counts stay honest.
pub const CODE_SENTINEL: &str = "\u{2766}CODE\u{2766}";
pub const URL_SENTINEL: &str = "\u{2766}URL\u{2766}";
pub const EMAIL_SENTINEL: &str = "\u{2766}EMAIL\u{2766}";
pub const NUM_SENTINEL: &str = "\u{2766}NUM\u{2766}";

pub fn normalize(raw: &str, opts: &Options) -> Normalized {
    let mut sig = Signals::default();

    // Glyph habits are counted on the untouched input: canonicalization below
    // would erase exactly the distinction being measured.
    sig.curly_quotes = raw
        .matches(['\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}'])
        .count() as u32;
    sig.straight_quotes = raw.matches(['"', '\'']).count() as u32;
    sig.em_dashes = raw.matches('\u{2014}').count() as u32;
    sig.double_hyphens = raw.matches("--").count() as u32;
    sig.ellipsis_char = raw.matches('\u{2026}').count() as u32;
    sig.ellipsis_dots = raw.matches("...").count() as u32;

    let mut t: String = raw.nfc().collect();
    t = t.replace("\r\n", "\n");

    t = front_matter().replace(&t, "").into_owned();
    t = html_comment().replace_all(&t, "").into_owned();
    t = ref_def().replace_all(&t, "").into_owned();

    sig.code_blocks = fenced_code().find_iter(&t).count() as u32;
    sig.inline_code = inline_code().find_iter(&t).count() as u32;
    if !opts.keep_code {
        t = fenced_code()
            .replace_all(&t, format!("\n{CODE_SENTINEL}\n").as_str())
            .into_owned();
        t = inline_code().replace_all(&t, CODE_SENTINEL).into_owned();
    }

    if opts.strip_quotes {
        sig.quoted_lines = quote_line().find_iter(&t).count() as u32;
        t = reply_header().replace_all(&t, "").into_owned();
        t = quote_line().replace_all(&t, "").into_owned();
    }

    // Link text is the author's own writing; the target is not.
    t = link().replace_all(&t, "$text").into_owned();

    sig.headings = heading().find_iter(&t).count() as u32;
    sig.list_items = list_item().find_iter(&t).count() as u32;
    sig.emphasis = emphasis().find_iter(&t).count() as u32;
    t = heading().replace_all(&t, "").into_owned();
    t = list_item().replace_all(&t, "").into_owned();
    t = emphasis().replace_all(&t, "$a$b$c$d").into_owned();

    sig.urls = url().find_iter(&t).count() as u32;
    sig.emails = email().find_iter(&t).count() as u32;
    t = email().replace_all(&t, EMAIL_SENTINEL).into_owned();
    t = url().replace_all(&t, URL_SENTINEL).into_owned();
    t = long_number().replace_all(&t, NUM_SENTINEL).into_owned();

    // Canonicalize glyphs only now that their variants have been counted.
    t = t
        .replace(['\u{2018}', '\u{2019}'], "'")
        .replace(['\u{201C}', '\u{201D}'], "\"")
        .replace('\u{2026}', "...")
        .replace(['\u{2013}', '\u{2014}'], " -- ")
        .replace('\u{00A0}', " ");

    t = blank_runs().replace_all(&t, "\n\n").into_owned();
    t = spaces().replace_all(&t, " ").into_owned();

    Normalized {
        text: t.trim().to_string(),
        signals: sig,
    }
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
    fn code_becomes_a_sentinel_but_is_counted() {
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
