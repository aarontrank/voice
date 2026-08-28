//! D13: a corpus you cannot build is worse than a dependency you do not need.
//!
//! The fixtures hold the same four paragraphs of prose in three containers, so
//! extraction can be checked by comparing what comes out rather than by
//! asserting on bytes.
#![cfg(all(feature = "docs", feature = "embedded-model"))]

use std::path::{Path, PathBuf};
use voice_analyzer_core::{doc, extract, normalize, tagger};

fn fixture(name: &str) -> (PathBuf, Vec<u8>) {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("missing fixture {name}: {e}"));
    (p, b)
}

fn text(name: &str) -> String {
    let (p, b) = fixture(name);
    extract::text_of(&p, &b).unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn every_container_yields_the_same_prose() {
    let docx = text("sample.docx");
    let pdf = text("sample.pdf");
    let html = text("article.html");

    for (name, t) in [("docx", &docx), ("pdf", &pdf), ("html", &html)] {
        assert!(
            t.contains("Most of the work is deciding what not to build"),
            "{name} lost the body text: {:?}",
            &t.chars().take(120).collect::<String>()
        );
        assert!(
            t.contains("I don't think we were wrong"),
            "{name} lost an apostrophe or a sentence"
        );
        // Container plumbing must not survive extraction.
        for leak in ["<w:", "xmlns", "obj", "endstream", "<p>", "var a="] {
            assert!(!t.contains(leak), "{name} leaked container markup: {leak}");
        }
    }
}

#[test]
fn word_counts_agree_across_containers() {
    let tg = tagger::embedded();
    let opts = normalize::Options::default();
    let counts: Vec<(String, u64)> = ["sample.docx", "sample.pdf", "article.html"]
        .iter()
        .map(|n| {
            let d = doc::Doc::from_raw(&text(n), &opts, &tg);
            (n.to_string(), d.word_count)
        })
        .collect();
    let min = counts.iter().map(|(_, c)| *c).min().unwrap();
    let max = counts.iter().map(|(_, c)| *c).max().unwrap();
    assert!(min > 300, "extraction lost most of the text: {counts:?}");
    // PDFs carry page furniture and HTML carries a heading, so exact equality is
    // not the bar; agreement within a few percent is.
    assert!(
        (max - min) as f64 / (max as f64) < 0.08,
        "containers disagree on length: {counts:?}"
    );
}

#[test]
fn sentence_segmentation_survives_every_container() {
    let tg = tagger::embedded();
    let opts = normalize::Options::default();
    for n in ["sample.docx", "sample.pdf", "article.html"] {
        let d = doc::Doc::from_raw(&text(n), &opts, &tg);
        assert!(d.sentences.len() > 20, "{n} produced {} sentences", d.sentences.len());
        let mean = d.word_count as f64 / d.sentences.len() as f64;
        assert!(
            (4.0..25.0).contains(&mean),
            "{n} mean sentence length {mean} suggests broken segmentation"
        );
    }
}

/// Characterization test: PDFs have no paragraph structure to recover, only
/// positioned lines. `reflow_pdf` guesses breaks from sentence endings, and the
/// guess is imperfect — so paragraph-level features (§6.5) are less reliable
/// from PDF sources than from docx or html. Recorded rather than hidden.
#[test]
fn known_limitation_pdf_paragraph_structure_is_approximate() {
    let tg = tagger::embedded();
    let opts = normalize::Options::default();
    let paras = |n: &str| {
        doc::Doc::from_raw(&text(n), &opts, &tg)
            .para_sentence_counts
            .len()
    };
    let docx = paras("sample.docx");
    let pdf = paras("sample.pdf");
    assert!(docx > 10, "docx should preserve its paragraphs, got {docx}");
    assert!(
        pdf < docx,
        "if PDF paragraph recovery has improved to {pdf} vs {docx}, update the note in \
         plan.md §5 and delete this test"
    );
}

#[test]
fn corrupt_and_unsupported_files_fail_by_name() {
    let bad = extract::text_of(Path::new("x.docx"), b"not a zip archive").unwrap_err();
    assert!(bad.to_string().contains("docx"), "{bad}");
    let bad = extract::text_of(Path::new("x.pdf"), b"not a pdf").unwrap_err();
    assert!(bad.to_string().contains("pdf"), "{bad}");
}
