//! Feature extraction for the averaged-perceptron tagger.
//!
//! This module is shared verbatim by training (`train.rs`) and inference
//! (`model.rs`). That sharing is the point: a tagger whose trainer and runtime
//! disagree about how to build a feature key degrades silently, with no failing
//! test and no error — just quietly worse tags feeding §6.4. Keeping one
//! implementation makes that class of bug unrepresentable.

use super::hash::Fnv;
use std::borrow::Cow;

pub type TagId = u16;

/// Sentinel used for the two positions before the start of a sentence.
pub const NO_TAG: TagId = u16::MAX;

/// Number of feature templates emitted per token.
pub const N_TEMPLATES: usize = 17;

/// Words are normalized before hashing so that rare surface forms collapse onto
/// shared, learnable keys. Digits and hyphenation carry part-of-speech signal as
/// *shapes*, not as literal strings: "1997" and "2024" behave identically.
pub fn normalize(word: &str) -> Cow<'_, str> {
    let first = match word.chars().next() {
        Some(c) => c,
        None => return Cow::Borrowed(word),
    };
    if first != '-' && word.contains('-') {
        Cow::Borrowed("!HYPHEN")
    } else if first.is_ascii_digit() {
        if word.len() == 4 && word.bytes().all(|b| b.is_ascii_digit()) {
            Cow::Borrowed("!YEAR")
        } else {
            Cow::Borrowed("!DIGITS")
        }
    } else if word.chars().any(char::is_uppercase) {
        Cow::Owned(word.to_lowercase())
    } else {
        Cow::Borrowed(word)
    }
}

/// Last up-to-3 characters, on a char boundary. Suffixes carry most of the
/// morphological signal for unknown words (-ing, -ed, -ly, -ion).
pub fn suffix3(s: &str) -> &str {
    suffix(s, 3)
}

/// First `n` characters, on a char boundary.
pub fn prefix(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// First character. Capitalization is the strongest single cue for proper nouns.
pub fn prefix1(s: &str) -> &str {
    prefix(s, 1)
}

/// Last up-to-`n` characters, on a char boundary.
pub fn suffix(s: &str, n: usize) -> &str {
    let mut start = s.len();
    for (k, (bi, _)) in s.char_indices().rev().enumerate() {
        start = bi;
        if k + 1 == n {
            break;
        }
    }
    if start == s.len() {
        ""
    } else {
        &s[start..]
    }
}

/// Orthographic shape with runs collapsed: "Apple" -> "Xx", "IBM" -> "X",
/// "2024" -> "d", "well-known" -> "x-x".
///
/// Shape generalizes where the raw word cannot. An unseen capitalized token is
/// probably a proper noun; an unseen all-caps token is probably an acronym; a
/// token mixing digits and letters is probably a code. None of that is
/// recoverable from a suffix.
pub fn shape(s: &str) -> String {
    let mut out = String::with_capacity(8);
    shape_chars(s, |c| out.push(c));
    out
}

#[inline]
fn shape_chars<F: FnMut(char)>(s: &str, mut emit: F) {
    let mut last = '\0';
    for c in s.chars() {
        let m = if c.is_uppercase() {
            'X'
        } else if c.is_lowercase() {
            'x'
        } else if c.is_numeric() {
            'd'
        } else {
            c
        };
        if m != last {
            emit(m);
            last = m;
        }
    }
}

/// Folds a token's shape into a hash without materializing it. `shape()` exists
/// for tests and diagnostics; the hot path must not allocate once per token.
#[inline]
fn hash_shape(seed: Fnv, s: &str) -> Fnv {
    let mut h = seed;
    let mut buf = [0u8; 4];
    shape_chars(s, |c| {
        h = h.bytes(c.encode_utf8(&mut buf).as_bytes());
    });
    h
}

/// Pads a sentence with two sentinels on each side so every token has a full
/// window without bounds checks. Real tokens occupy indices `2..2+n`.
pub fn build_context<'a, I>(words: I) -> Vec<Cow<'a, str>>
where
    I: IntoIterator<Item = &'a str>,
{
    let iter = words.into_iter();
    let mut ctx = Vec::with_capacity(iter.size_hint().0 + 4);
    ctx.push(Cow::Borrowed("-START-"));
    ctx.push(Cow::Borrowed("-START2-"));
    ctx.extend(iter.map(normalize));
    ctx.push(Cow::Borrowed("-END-"));
    ctx.push(Cow::Borrowed("-END2-"));
    ctx
}

/// Emits the feature keys for the token at padded index `i`.
///
/// `raw` is the token as it appeared in the text; `ctx` holds the normalized
/// forms. The split matters: word *identity* features want the normalized form
/// so that "The" and "the" share evidence, but the current token's suffix and
/// prefix must come from the raw form, because capitalization is the single
/// strongest cue for proper nouns. Normalizing before taking prefix1 silently
/// destroys that signal — measured at a 19-point NNP accuracy loss.
///
/// The leading discriminant byte namespaces each template, so template 6's
/// "the" and template 8's "the" are different keys.
pub fn extract(
    i: usize,
    raw: &str,
    ctx: &[Cow<'_, str>],
    prev: TagId,
    prev2: TagId,
    out: &mut Vec<u64>,
) {
    out.clear();
    let w: &str = ctx[i].as_ref();
    let prev_w: &str = ctx[i - 1].as_ref();
    let prev2_w: &str = ctx[i - 2].as_ref();
    let next_w: &str = ctx[i + 1].as_ref();
    let next2_w: &str = ctx[i + 2].as_ref();

    out.push(Fnv::new().byte(0).get());
    out.push(Fnv::new().byte(1).text(suffix3(raw)).get());
    out.push(Fnv::new().byte(2).text(prefix1(raw)).get());
    out.push(Fnv::new().byte(3).u16v(prev).get());
    out.push(Fnv::new().byte(4).u16v(prev2).get());
    out.push(Fnv::new().byte(5).u16v(prev).u16v(prev2).get());
    out.push(Fnv::new().byte(6).text(w).get());
    out.push(Fnv::new().byte(7).u16v(prev).text(w).get());
    out.push(Fnv::new().byte(8).text(prev_w).get());
    out.push(Fnv::new().byte(9).text(suffix3(prev_w)).get());
    out.push(Fnv::new().byte(10).text(prev2_w).get());
    out.push(Fnv::new().byte(11).text(next_w).get());
    out.push(Fnv::new().byte(12).text(suffix3(next_w)).get());
    out.push(Fnv::new().byte(13).text(next2_w).get());
    // Orthography of the raw token: shape, a longer suffix, and a two-char
    // prefix. These carry most of the signal for words the model has never
    // seen, which is where the remaining errors concentrate.
    out.push(hash_shape(Fnv::new().byte(14), raw).get());
    out.push(Fnv::new().byte(15).text(suffix(raw, 4)).get());
    out.push(Fnv::new().byte(16).text(prefix(raw, 2)).get());
    debug_assert_eq!(out.len(), N_TEMPLATES);
}

/// Key for the unambiguous-word shortcut table, on the raw surface form —
/// "US" and "us" are different words with different tags.
pub fn tagdict_key(raw: &str) -> u64 {
    Fnv::new().byte(200).text(raw).get()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_shapes() {
        assert_eq!(normalize("1997"), "!YEAR");
        assert_eq!(normalize("12"), "!DIGITS");
        assert_eq!(normalize("well-known"), "!HYPHEN");
        assert_eq!(normalize("-"), "-");
        assert_eq!(normalize("The"), "the");
        assert_eq!(normalize(""), "");
    }

    #[test]
    fn suffix_and_prefix_are_char_safe() {
        assert_eq!(suffix3("running"), "ing");
        assert_eq!(suffix3("at"), "at");
        assert_eq!(suffix3(""), "");
        assert_eq!(suffix3("naïve"), "ïve");
        assert_eq!(prefix1("naïve"), "n");
        assert_eq!(prefix1("émile"), "é");
        assert_eq!(prefix1(""), "");
    }

    #[test]
    fn shapes() {
        assert_eq!(shape("Apple"), "Xx");
        assert_eq!(shape("IBM"), "X");
        assert_eq!(shape("2024"), "d");
        assert_eq!(shape("well-known"), "x-x");
        assert_eq!(shape("iPhone14"), "xXxd");
        assert_eq!(shape(""), "");
        assert_eq!(suffix("running", 4), "ning");
        assert_eq!(suffix("at", 4), "at");
        assert_eq!(prefix("naïve", 2), "na");
        assert_eq!(prefix("a", 2), "a");
    }

    #[test]
    fn case_survives_into_features() {
        // Regression guard: the prefix feature must see the raw word, or proper
        // nouns lose their only reliable cue.
        let ctx = build_context(["Apple", "fell"]);
        let mut upper = Vec::new();
        let mut lower = Vec::new();
        extract(2, "Apple", &ctx, NO_TAG, NO_TAG, &mut upper);
        extract(2, "apple", &ctx, NO_TAG, NO_TAG, &mut lower);
        assert_ne!(upper, lower, "capitalization must change the feature keys");
    }

    #[test]
    fn templates_are_namespaced() {
        // Same string under different templates must not collide.
        let a = Fnv::new().byte(6).text("the").get();
        let b = Fnv::new().byte(8).text("the").get();
        assert_ne!(a, b);
    }

    #[test]
    fn context_padding() {
        let ctx = build_context(["Hello", "world"]);
        assert_eq!(ctx.len(), 6);
        assert_eq!(ctx[2], "hello");
        let mut out = Vec::new();
        extract(2, "Hello", &ctx, NO_TAG, NO_TAG, &mut out);
        assert_eq!(out.len(), N_TEMPLATES);
    }
}
