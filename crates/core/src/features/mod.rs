//! The feature registry.
//!
//! `FEATURES` is the single source of truth for what a vector contains and in
//! what order. `schema_version()` hashes the registry, so adding, removing or
//! reordering a feature automatically invalidates every stored vector and the
//! CLI reports exit 4 with a `--rebuild` prompt (§4). There is no way to change
//! the registry and silently compare incomparable numbers, which is the failure
//! this design is guarding against.
//!
//! M1 implements a real but partial set. M2 extends it to all of §6.1-6.7; the
//! machinery does not change, only the table.

use crate::doc::Doc;
use crate::tagger::hash::Fnv;
use crate::tagger::Tagger;
use std::sync::OnceLock;

pub mod blocks;
pub mod extract;
pub mod wordlists;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Lexical,
    Rhythm,
    Punctuation,
    Structure,
    Syntax,
    Discourse,
    FunctionWords,
    CharGrams,
    PosGrams,
}

impl Family {
    pub fn as_str(&self) -> &'static str {
        match self {
            Family::Lexical => "lexical",
            Family::Rhythm => "rhythm",
            Family::Punctuation => "punctuation",
            Family::Structure => "structure",
            Family::Syntax => "syntax",
            Family::Discourse => "discourse",
            Family::FunctionWords => "function_words",
            Family::CharGrams => "char_grams",
            Family::PosGrams => "pos_grams",
        }
    }

    /// Families whose individual columns are meant to be read by a person and
    /// acted on (§9). The wide blocks are for comparison, not explanation.
    pub fn is_interpretable(&self) -> bool {
        !matches!(
            self,
            Family::FunctionWords | Family::CharGrams | Family::PosGrams
        )
    }

    pub const INTERPRETABLE: &'static [Family] = &[
        Family::Lexical,
        Family::Rhythm,
        Family::Punctuation,
        Family::Structure,
        Family::Syntax,
        Family::Discourse,
    ];
}

#[derive(Debug, Clone, Copy)]
pub struct FeatureDef {
    pub name: &'static str,
    pub family: Family,
    /// Human-readable unit, used by the report (§9) so a deviation can be shown
    /// in terms someone can act on.
    pub unit: &'static str,
}

macro_rules! f {
    ($name:expr, $fam:ident, $unit:expr) => {
        FeatureDef {
            name: $name,
            family: Family::$fam,
            unit: $unit,
        }
    };
}

pub const SCALAR: &[FeatureDef] = &[
    // 6.1 lexical
    f!("mean_word_len", Lexical, "chars"),
    f!("long_word_rate", Lexical, "share of words >= 7 chars"),
    f!("mattr_100", Lexical, "moving-average type-token ratio"),
    f!("hapax_rate", Lexical, "share of words used once"),
    f!("contraction_rate", Lexical, "per 1k words"),
    // 6.5 rhythm
    f!("sent_len_mean", Rhythm, "words"),
    f!("sent_len_sd", Rhythm, "words"),
    f!("sent_len_median", Rhythm, "words"),
    f!("sent_len_p10", Rhythm, "words"),
    f!("sent_len_p90", Rhythm, "words"),
    f!("burstiness", Rhythm, "sd / mean"),
    f!("short_sent_rate", Rhythm, "share under 6 words"),
    f!("long_sent_rate", Rhythm, "share over 25 words"),
    f!("para_len_mean", Rhythm, "sentences"),
    f!("single_sent_para_rate", Rhythm, "share of paragraphs"),
    // 6.6 punctuation
    f!("comma_per_1k", Punctuation, "per 1k words"),
    f!("semicolon_per_1k", Punctuation, "per 1k words"),
    f!("colon_per_1k", Punctuation, "per 1k words"),
    f!("exclamation_per_1k", Punctuation, "per 1k words"),
    f!("question_per_1k", Punctuation, "per 1k words"),
    f!("paren_per_1k", Punctuation, "per 1k words"),
    f!("dash_per_1k", Punctuation, "per 1k words"),
    f!("ellipsis_per_1k", Punctuation, "per 1k words"),
    f!("quote_per_1k", Punctuation, "per 1k words"),
    f!("comma_per_sentence", Punctuation, "commas"),
    // structure, from normalization signals
    f!("heading_per_1k", Structure, "per 1k words"),
    f!("list_item_per_1k", Structure, "per 1k words"),
    f!("code_per_1k", Structure, "per 1k words"),
    f!("url_per_1k", Structure, "per 1k words"),
    f!("emphasis_per_1k", Structure, "per 1k words"),
    f!("curly_quote_pref", Structure, "share of quote glyphs"),
    f!("em_dash_pref", Structure, "share of dash glyphs"),
    // 6.4 syntax, from the M0 tagger
    f!("noun_rate", Syntax, "share of tokens"),
    f!("verb_rate", Syntax, "share of tokens"),
    f!("adj_rate", Syntax, "share of tokens"),
    f!("adv_rate", Syntax, "share of tokens"),
    f!("pron_rate", Syntax, "share of tokens"),
    f!("prep_rate", Syntax, "share of tokens"),
    f!("conj_rate", Syntax, "share of tokens"),
    f!("modal_per_1k", Syntax, "per 1k words"),
    f!("passive_per_1k", Syntax, "per 1k words"),
    f!("nominalization_per_1k", Syntax, "per 1k words"),
    f!("pron_1sg_per_1k", Syntax, "per 1k words"),
    f!("pron_1pl_per_1k", Syntax, "per 1k words"),
    f!("pron_2nd_per_1k", Syntax, "per 1k words"),
    f!("sent_open_conj_rate", Syntax, "share of sentences"),
    f!("sent_open_subject_rate", Syntax, "share of sentences"),
    f!("subordinator_per_sentence", Syntax, "subordinators"),
    f!("expletive_per_1k", Syntax, "per 1k words"),
    f!("fragment_rate", Syntax, "share of sentences with no verb"),
    // 6.1 lexical, completed
    f!("mtld", Lexical, "measure of textual lexical diversity"),
    f!("yules_k", Lexical, "vocabulary concentration"),
    f!("latinate_per_1k", Lexical, "per 1k words"),
    f!("syllables_per_word", Lexical, "syllables"),
    f!("polysyllable_rate", Lexical, "share of words >= 3 syllables"),
    // 6.5 rhythm, completed
    f!("sent_len_iqr", Rhythm, "words"),
    f!("short_after_long_rate", Rhythm, "share of sentence pairs"),
    // 6.6 punctuation, completed
    f!("oxford_comma_rate", Punctuation, "share of series"),
    f!("possessive_per_1k", Punctuation, "per 1k words"),
    f!("allcaps_per_1k", Punctuation, "per 1k words"),
    f!("numeral_rate", Punctuation, "share of numbers written as digits"),
    // 6.7 discourse and stance
    f!("question_sent_rate", Discourse, "share of sentences"),
    f!("imperative_sent_rate", Discourse, "share of sentences"),
    f!("transition_per_1k", Discourse, "per 1k words"),
    f!("discourse_opener_rate", Discourse, "share of sentences"),
    f!("hedge_per_1k", Discourse, "per 1k words"),
    f!("booster_per_1k", Discourse, "per 1k words"),
    f!("hedge_booster_ratio", Discourse, "hedges / (hedges + boosters)"),
    f!("pron_3rd_per_1k", Discourse, "per 1k words"),
];

pub const N_SCALAR: usize = SCALAR.len();

/// Column layout. The scalar features come first so that a human-facing report
/// can slice the front of the vector and ignore the blocks entirely.
pub const OFF_SCALAR: usize = 0;
pub const OFF_FUNCWORDS: usize = OFF_SCALAR + N_SCALAR;
pub const OFF_POS: usize = OFF_FUNCWORDS + blocks::N_FUNCWORDS;
pub const OFF_POS_BIGRAMS: usize = OFF_POS + blocks::N_POS;
pub const OFF_CHARGRAMS: usize = OFF_POS_BIGRAMS + blocks::N_POS_BIGRAMS;
pub const N_FEATURES: usize = OFF_CHARGRAMS + blocks::N_CHARGRAMS;

#[derive(Debug, Clone)]
pub struct Column {
    pub name: String,
    pub family: Family,
    pub unit: &'static str,
}

/// The full column list, scalar names plus generated block names. Built once.
pub fn registry() -> &'static Vec<Column> {
    static R: OnceLock<Vec<Column>> = OnceLock::new();
    R.get_or_init(|| {
        let mut cols = Vec::with_capacity(N_FEATURES);
        for f in SCALAR {
            cols.push(Column {
                name: f.name.to_string(),
                family: f.family,
                unit: f.unit,
            });
        }
        for w in wordlists::FUNCTION_WORDS {
            cols.push(Column {
                name: format!("fw:{w}"),
                family: Family::FunctionWords,
                unit: "per 1k words",
            });
        }
        for t in wordlists::PTB_TAGS {
            cols.push(Column {
                name: format!("pos:{t}"),
                family: Family::PosGrams,
                unit: "share of tokens",
            });
        }
        for i in 0..blocks::N_POS_BIGRAMS {
            cols.push(Column {
                name: format!("posbi:{i:03}"),
                family: Family::PosGrams,
                unit: "share of bigrams",
            });
        }
        for i in 0..blocks::N_CHARGRAMS {
            cols.push(Column {
                name: format!("cg:{i:03}"),
                family: Family::CharGrams,
                unit: "per 1k n-grams",
            });
        }
        debug_assert_eq!(cols.len(), N_FEATURES);
        cols
    })
}

/// Raise this whenever the same text would give a column a different value:
/// normalization, segmentation, tokenization or a formula. Nothing else detects
/// such a change, and old vectors would be compared with new ones.
pub const EXTRACTOR_VERSION: u32 = 2;

/// Identity of the registry and of how it is computed. Any change to names,
/// order, block sizes, word lists or `EXTRACTOR_VERSION` changes this, which
/// invalidates stored vectors by design.
pub fn schema_version() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        let mut h = Fnv::new();
        for c in registry() {
            h = h.text(&c.name).byte(0xff);
        }
        for list in wordlists::LEXICONS.iter().chain(crate::segment::LEXICONS) {
            for w in *list {
                h = h.text(w).byte(0xff);
            }
            h = h.byte(0xfe);
        }
        h.bytes(&EXTRACTOR_VERSION.to_le_bytes()).get()
    })
}

pub fn index_of(name: &str) -> Option<usize> {
    registry().iter().position(|c| c.name == name)
}

/// Scalar columns only — what §9's deviation table and `--stats` display.
pub fn interpretable() -> impl Iterator<Item = (usize, &'static Column)> {
    registry()
        .iter()
        .enumerate()
        .filter(|(_, c)| c.family.is_interpretable())
}

pub fn extract(doc: &Doc, tagger: &Tagger<'_>) -> Vec<f32> {
    let mut v = vec![0.0f32; N_FEATURES];
    extract::scalar(doc, tagger, &mut v[OFF_SCALAR..OFF_FUNCWORDS]);
    blocks::funcwords(doc, &mut v[OFF_FUNCWORDS..OFF_POS]);
    blocks::pos_unigrams(doc, tagger, &mut v[OFF_POS..OFF_POS_BIGRAMS]);
    blocks::pos_bigrams(doc, tagger, &mut v[OFF_POS_BIGRAMS..OFF_CHARGRAMS]);
    blocks::chargrams(doc, &mut v[OFF_CHARGRAMS..]);
    for x in v.iter_mut() {
        if !x.is_finite() {
            *x = 0.0;
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_well_formed() {
        let cols = registry();
        assert_eq!(cols.len(), N_FEATURES);
        let mut names: Vec<&str> = cols.iter().map(|c| c.name.as_str()).collect();
        let before = names.len();
        names.sort();
        names.dedup();
        assert_eq!(before, names.len(), "duplicate column name in registry");
    }

    #[test]
    fn layout_offsets_are_consistent() {
        assert_eq!(registry()[OFF_SCALAR].family, SCALAR[0].family);
        assert!(registry()[OFF_FUNCWORDS].name.starts_with("fw:"));
        assert!(registry()[OFF_POS].name.starts_with("pos:"));
        assert!(registry()[OFF_POS_BIGRAMS].name.starts_with("posbi:"));
        assert!(registry()[OFF_CHARGRAMS].name.starts_with("cg:"));
        assert_eq!(registry()[N_FEATURES - 1].family, Family::CharGrams);
    }

    #[test]
    fn schema_version_is_stable_and_order_sensitive() {
        assert_eq!(schema_version(), schema_version());
        let mut h = Fnv::new();
        for c in registry().iter().rev() {
            h = h.text(&c.name).byte(0xff);
        }
        assert_ne!(schema_version(), h.get(), "order must matter");
    }

    #[test]
    fn only_scalar_families_are_interpretable() {
        let n = interpretable().count();
        assert_eq!(n, N_SCALAR);
        assert!(!Family::CharGrams.is_interpretable());
        assert!(Family::Rhythm.is_interpretable());
    }
}
