//! Validates the model that is actually embedded in the binary.
//!
//! The training run reports aggregate accuracy on a held-out treebank, which is
//! the right measure but a poor smoke test: a model that loaded wrong, or a
//! serializer that dropped a section, can still score plausibly on aggregate
//! while being visibly broken on a sentence. These check the embedded path
//! end-to-end on prose of the kind §6.4 will actually see.
#![cfg(feature = "embedded-model")]

use voice_analyzer_core::tagger::{embedded, upos};

fn tags(sentence: &[&str]) -> Vec<String> {
    let t = embedded();
    t.tag(sentence)
        .into_iter()
        .map(|id| t.tag_name(id).to_string())
        .collect()
}

#[test]
fn model_loads_and_is_well_formed() {
    let t = embedded();
    assert_eq!(t.n_tags(), 49, "PTB tag inventory");
    assert!(t.n_features() > 50_000, "suspiciously small model");
    assert!(t.tag_id("VBN").is_some(), "passive-voice tag must exist");
    assert!(t.tag_id("MD").is_some(), "modal tag must exist");
}

#[test]
fn tags_ordinary_prose() {
    // Asserting a whole sentence token-by-token tests the treebank, not our
    // integration: at ~95% token accuracy, most ten-token sentences contain an
    // error. These assertions cover the structural backbone a 95% tagger gets
    // right essentially always -- determiners, the main verb, the preposition.
    let got = tags(&["The", "fox", "jumps", "over", "the", "lazy", "dog", "."]);
    assert_eq!(got[0], "DT");
    assert_eq!(got[1], "NN");
    assert_eq!(got[2], "VBZ", "finite verb");
    assert_eq!(got[3], "IN", "preposition");
    assert_eq!(got[5], "JJ", "attributive adjective");
    assert_eq!(got[7], ".");
}

#[test]
fn distinguishes_passive_from_past_tense() {
    // The distinction §6.4's passive-voice rate is built on, and the one UPOS
    // cannot express: both are "VERB" there.
    let active = tags(&["She", "wrote", "the", "report", "."]);
    assert_eq!(active[1], "VBD", "past tense");

    let passive = tags(&["The", "report", "was", "written", "by", "her", "."]);
    assert_eq!(passive[3], "VBN", "past participle");
    assert_eq!(upos(&passive[3]), "VERB");
}

#[test]
fn detects_modals() {
    let got = tags(&["We", "should", "write", "better", "sentences", "."]);
    assert_eq!(got[1], "MD", "modal density feature");
}

#[test]
fn detects_comparatives() {
    assert_eq!(tags(&["He", "is", "taller", "than", "me", "."])[2], "JJR");
    assert_eq!(tags(&["a", "bigger", "problem"])[1], "JJR");
}

/// Characterization test: records a known weakness rather than asserting it is
/// absent.
///
/// Comparatives ending in `-ter` are pulled toward NN, because `-ter` is
/// overwhelmingly a noun ending in the training data (letter, matter, writer,
/// quarter) and 405k tokens is not enough to learn the exception lexically.
/// Measured JJR accuracy is 82%, and this is where most of the loss sits.
///
/// It is recorded here so that if a future change fixes it, this test fails and
/// the improvement is noticed rather than silently absorbed. Impact on §6.4 is
/// limited: the same tagger runs over the corpus and the candidate, so a
/// systematic bias largely cancels in the comparison.
#[test]
fn known_weakness_comparatives_in_ter() {
    let got = tags(&["We", "should", "write", "shorter", "sentences", "."]);
    assert_eq!(
        got[3], "NN",
        "if this now returns JJR, the tagger improved -- update the note in \
         plan.md §13.2 and delete this test"
    );
}

#[test]
fn handles_informal_register() {
    // EWT is web text, so the tagger should not fall over on the register the
    // corpus will mostly consist of.
    let got = tags(&["honestly", ",", "i", "don't", "think", "it's", "working", "."]);
    assert_eq!(got.len(), 8);
    assert_eq!(got[0], "RB", "sentence-opening adverb");
    assert_eq!(got[4], "VB", "verb after negated auxiliary");
}

#[test]
fn empty_and_single_token_inputs_are_safe() {
    let t = embedded();
    assert!(t.tag(&[]).is_empty());
    assert_eq!(t.tag(&["Hello"]).len(), 1);
    assert_eq!(t.tag(&[""]).len(), 1);
}

#[test]
fn tagging_is_deterministic() {
    let s = ["The", "same", "input", "must", "give", "the", "same", "tags", "."];
    assert_eq!(tags(&s), tags(&s));
}
