//! Part-of-speech tagging.
//!
//! An averaged perceptron trained on UD English EWT + GUM (D3), predicting PTB
//! XPOS tags rather than UPOS. That choice is load-bearing: §6.4 needs VBN to
//! detect passive voice, MD for modal density, and JJR/JJS/RBR/RBS for
//! comparatives — all of which UPOS collapses away. UPOS is recoverable from
//! XPOS by table (`upos`); the reverse is not.

pub mod features;
pub mod hash;
pub mod model;
#[cfg(feature = "train")]
pub mod train;

pub use features::{normalize, TagId};
pub use model::{ModelError, TagScratch, Tagger, TAGGER_VERSION};

#[cfg(feature = "embedded-model")]
static MODEL_BYTES: &[u8] = include_bytes!("../../../../assets/tagger.bin");

/// The tagger embedded in this binary.
#[cfg(feature = "embedded-model")]
pub fn embedded() -> Tagger<'static> {
    // The model ships inside the executable and is validated by the M0 test
    // suite before it is committed, so a failure here is a build defect, not a
    // runtime condition a user can provoke.
    Tagger::load(MODEL_BYTES).expect("embedded tagger model is valid")
}

/// Lets the crate compile for `train-tagger`, which produces the model.
#[cfg(not(feature = "embedded-model"))]
pub fn embedded() -> Tagger<'static> {
    panic!("this build has no embedded tagger")
}

/// Coarse UPOS for a PTB tag, for the feature families that want the coarse view.
pub fn upos(ptb: &str) -> &'static str {
    match ptb {
        "NN" | "NNS" => "NOUN",
        "NNP" | "NNPS" => "PROPN",
        "VB" | "VBD" | "VBG" | "VBN" | "VBP" | "VBZ" => "VERB",
        "MD" => "AUX",
        "JJ" | "JJR" | "JJS" => "ADJ",
        "RB" | "RBR" | "RBS" | "WRB" => "ADV",
        "PRP" | "WP" | "EX" => "PRON",
        "PRP$" | "WP$" | "DT" | "WDT" | "PDT" => "DET",
        "IN" => "ADP",
        "CC" => "CCONJ",
        "CD" => "NUM",
        "TO" | "POS" | "RP" => "PART",
        "UH" => "INTJ",
        "." | "," | ":" | "``" | "''" | "-LRB-" | "-RRB-" | "HYPH" | "NFP" => "PUNCT",
        "SYM" | "$" => "SYM",
        _ => "X",
    }
}
