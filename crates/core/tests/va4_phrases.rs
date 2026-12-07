//! Phrase findings and the copying guard, through a real profile.
#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]

use std::path::PathBuf;
use voice_analyzer_core::background::Background;
use voice_analyzer_core::doc::Doc;
use voice_analyzer_core::idiolect::{self, PhraseReport};
use voice_analyzer_core::normalize::Options;
use voice_analyzer_core::profile::{self, Profile};
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::store::{ProfileStore, Store};
use voice_analyzer_core::{ingest, tagger, verbatim};

struct Corpus {
    dir: PathBuf,
    ps: ProfileStore,
    profile: Profile,
}

impl Drop for Corpus {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Corpus {
    fn new(label: &str, docs: &[String]) -> Corpus {
        let dir = std::env::temp_dir().join(format!("va4-{}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let st = Store::open(Some(dir.join("store"))).unwrap();
        let ps = st.create_profile("p").unwrap();
        let tg = tagger::embedded();
        for (i, text) in docs.iter().enumerate() {
            let f = dir.join(format!("{i}.md"));
            std::fs::write(&f, text).unwrap();
            ingest::ingest(&ps, &tg, &[f], &Default::default()).unwrap();
        }
        let bg = Background::bootstrap().unwrap();
        let profile = profile::rebuild_full(&ps, &Filter::default(), &bg, &tg).unwrap();
        Corpus { dir, ps, profile }
    }

    fn compare(&self, draft: &str) -> PhraseReport {
        idiolect::compare(&doc(draft), &self.profile.idiolect, &Background::bootstrap().unwrap())
    }

    fn copying(&self, draft: &str) -> verbatim::Overlap {
        let index = verbatim::Index::load(&self.ps.dir.join("verbatim.bin"));
        verbatim::check(&doc(draft), &index, self.profile.verbatim_self_overlap_p95)
    }

    fn marker(&self, phrase: &str) -> Option<bool> {
        let s = &self.profile.idiolect.signatures;
        s.iter().find(|s| s.text == phrase).map(|s| s.content_marker)
    }
}

fn doc(text: &str) -> Doc {
    Doc::from_raw(text, &Options::default(), &tagger::embedded())
}

/// `n` sentences of 11 words, starting from the `from`th. No two share an 8-word run.
fn plain(from: usize, n: usize) -> String {
    let letter = |i: usize| (b'a' + (i % 26) as u8) as char;
    (from..from + n)
        .map(|k| {
            let name: String = [k / 676, k / 26, k].into_iter().map(letter).collect();
            format!("We walked home with x{name} and said very little that night. ")
        })
        .collect()
}

/// `docs` documents of `sentences` plain sentences, each opening with `extra`.
fn docs(docs: usize, sentences: usize, extra: &str) -> Vec<String> {
    (0..docs).map(|d| format!("{extra} {}", plain(d * sentences, sentences))).collect()
}

fn phrases(f: &[idiolect::PhraseFinding]) -> Vec<&str> {
    f.iter().map(|f| f.phrase.as_str()).collect()
}

#[test]
fn rates_are_per_ten_thousand_words() {
    let c = Corpus::new("rate", &docs(5, 100, "Broadly speaking, it held. Broadly speaking, it did not."));
    let s = c.profile.idiolect.signatures.iter().find(|s| s.text.starts_with("broadly speaking"));
    let s = s.expect("a habit in every document is a signature");
    let expected = s.count as f64 * 10_000.0 / c.profile.word_count as f64;
    assert!((s.per_10k - expected).abs() < 0.01, "{} is not {expected} per 10k words", s.per_10k);

    // Ten uses in a draft of 1,010 words or so is about 100 per 10k.
    let draft = format!("{} {}", plain(9000, 80), "Broadly speaking, it held well enough for some of us. ".repeat(10));
    let words = doc(&draft).word_count as f64;
    let over = c.compare(&draft).overused;
    let note = &over.iter().find(|f| f.phrase.starts_with("broadly")).expect("overused").note;
    assert!(note.contains(&format!("{:.1} times per 10k words", 100_000.0 / words)), "{note}");
}

#[test]
fn a_phrase_table_stored_by_an_older_version_is_absent_until_rebuilt() {
    let c = Corpus::new("stored", &docs(4, 30, "Broadly speaking, it held."));
    assert!(!profile::load(&c.ps).unwrap().unwrap().idiolect.is_empty());

    let path = c.ps.profile_path();
    let mut json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    json["idiolect"].as_object_mut().unwrap().remove("version");
    std::fs::write(&path, json.to_string()).unwrap();
    assert!(profile::load(&c.ps).unwrap().unwrap().idiolect.is_empty());
}

#[test]
fn a_signature_is_missing_only_when_three_uses_were_expected() {
    // About 9 uses per 10k words.
    let c = Corpus::new("missing", &docs(5, 100, "Broadly speaking, it held."));
    let missing = |sentences| {
        let r = c.compare(&plain(9000, sentences));
        phrases(&r.missing_signatures).iter().any(|p| p.starts_with("broadly"))
    };
    assert!(!missing(100), "one use was expected in 1,100 words");
    assert!(missing(400), "four uses were expected in 4,400 words");
}

#[test]
fn every_common_phrase_the_author_avoids_is_listed_once_the_corpus_is_big_enough() {
    let bg = Background::bootstrap().unwrap();
    let c = Corpus::new("anti", &docs(12, 100, ""));
    let anti = &c.profile.idiolect.anti;
    let listed = |p: &str| anti.iter().any(|a| a == p);
    let expected = |p: &str| {
        let n = bg.stats.common.iter().find(|(q, _)| q == p).expect("common").1;
        n as f64 * c.profile.word_count as f64 / bg.stats.words as f64
    };
    assert!(anti.len() > 40, "{}", anti.len());
    for p in ["you", "great", "and we"] {
        assert!(expected(p) >= 3.0 && listed(p), "{p}");
    }
    assert!(!listed("we"), "the author uses it");
    assert!(!listed("you can"), "\"you\" already says it");
    assert!(expected("larger") < 3.0 && !listed("larger"), "too rare to miss in 13,000 words");

    // A subject is not a habit, and a name does not make a subject of its words.
    let r = c.compare(
        "It is a great city. You can see the city is great. You can stay. Great Britain is far.",
    );
    let found = phrases(&r.unlike_author);
    assert!(found.contains(&"great") && found.contains(&"you"), "{found:?}");
    assert!(!found.contains(&"city") && !found.contains(&"you can"), "{found:?}");
}

#[test]
fn a_word_machine_drafts_overuse_is_reported_at_its_first_use() {
    let draft = "We delved into it. It's worth noting that the tapestry was old.";
    let c = Corpus::new("machine", &docs(10, 100, "The tapestries were sold."));
    let r = c.compare(draft);
    let found = phrases(&r.unlike_author);
    assert!(found.contains(&"delved") && found.contains(&"worth noting"), "{found:?}");
    assert!(!found.contains(&"tapestry"), "the author writes \"tapestries\"");
    let note = &r.unlike_author[0].note;
    assert!(note.contains("the author has never used this in 11,"), "{note}");
    assert!(!note.contains("AI") && !note.contains("machine"), "{note}");

    let names = c.compare("I met Barnaby Beacon and we ate. It was state-of-the-art.").unlike_author;
    assert_eq!(phrases(&names), ["state-of-the-art"]);
    let open = Corpus::new("machine-open", &docs(10, 100, "It was state of the art."));
    assert!(open.compare("It was state-of-the-art.").unlike_author.is_empty());

    let small = Corpus::new("machine-small", &docs(8, 100, ""));
    let r = small.compare(draft);
    assert!(!phrases(&r.unlike_author).contains(&"delved"), "8,800 words is too few to say never");
}

#[test]
fn subjects_are_content_markers_and_turns_of_phrase_are_not() {
    let c = Corpus::new(
        "content",
        &docs(
            6,
            20,
            "The old copper kettle boiled. I chose copper kettles rather than tin. \
             It has its own charm. It is the same kettle. Many more followed. I polish it so that it shines. Old Barnaby Fenwick agreed.",
        ),
    );
    let s = &c.profile.idiolect.signatures;
    let advice: Vec<_> = s.iter().filter(|s| !s.content_marker).map(|s| s.text.as_str()).collect();
    for w in ["copper kettles", "kettle", "barnaby", "copper", "the old copper kettle"] {
        assert!(!advice.contains(&w), "{w} in {advice:?}");
    }
    assert!(s.iter().any(|s| s.content_marker));
    for p in ["rather than", "so that", "its own", "the same", "many more"] {
        assert!(advice.iter().any(|a| a.contains(p)), "{p} not in {advice:?}");
    }
    assert_ne!(c.marker("rather than"), Some(true));
}

#[test]
fn near_duplicates_do_not_switch_the_copying_guard_off() {
    // Ten documents, nine of them revisions of one.
    let mut all: Vec<String> = (0..9).map(|i| plain(0, 40) + &plain(1000 + i * 5, 5)).collect();
    all.push(plain(3000, 40));
    let c = Corpus::new("dupes", &all);
    assert_eq!(c.profile.near_duplicates, 9);
    assert!(c.profile.verbatim_self_overlap_p95 < 0.01);
    // A third of the draft is lifted from the corpus.
    let o = c.copying(&(plain(0, 10) + &plain(9000, 20)));
    assert!(o.share > 0.2 && o.capped, "{o:?}");
}

#[test]
fn the_copying_limit_never_exceeds_a_fifth() {
    let mut index = verbatim::Index::default();
    index.add(&doc(&plain(0, 30)));
    index.finish();
    let o = verbatim::check(&doc(&(plain(0, 10) + &plain(9000, 20))), &index, 1.0);
    assert!(o.limit <= 0.2 && o.capped, "{o:?}");
}

#[test]
fn clusters_join_documents_that_share_over_half_their_runs() {
    let clusters = verbatim::near_duplicates(&[
        (0..10).collect(),
        (100..110).collect(),
        (0..6).chain(50..54).collect(), // 6 of 10 shared with the first
        (100..105).chain(60..65).collect(), // exactly half
        (0..100).collect(),             // contains the first
        vec![],
        vec![],
    ]);
    assert_eq!(clusters[0], clusters[2]);
    assert_eq!(clusters[0], clusters[4]);
    let mut distinct = vec![clusters[0], clusters[1], clusters[3], clusters[5], clusters[6]];
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), 5, "{clusters:?}");
}

#[test]
fn a_short_document_of_stock_phrases_does_not_join_the_long_ones_that_use_them() {
    // Two notes holding nothing but a sign-off every letter ends with.
    let letter = |i: u64| (0..13).chain(i * 100..i * 100 + 50).collect::<Vec<u64>>();
    let notes = [(0..13).collect(), (0..12).collect()];
    let c = verbatim::near_duplicates(&[&[letter(1), letter(2), letter(3)][..], &notes].concat());
    assert!(c[0] != c[1] && c[0] != c[2] && c[1] != c[2], "{c:?}");
    assert_eq!(c[3], c[4]);
}

#[test]
fn two_documents_that_each_hold_half_of_a_third_are_not_one_document() {
    // 0 shares 8 of 10 runs with the others together, but only 4 with either.
    let c = verbatim::near_duplicates(&[
        (0..10).collect(),
        (0..4).chain(20..40).collect(),
        (4..8).chain(40..60).collect(),
    ]);
    assert!(c[0] != c[1] && c[0] != c[2] && c[1] != c[2], "{c:?}");
}

#[test]
fn a_capital_at_the_start_of_a_sentence_is_not_a_name() {
    let c = Corpus::new("machine-capital", &docs(10, 100, ""));
    for w in ["Delve", "Furthermore", "Harnessing the", "Vibrant", "Seamless", "Ultimately"] {
        let r = c.compare(&format!("{w} colours help us all to see. We went home."));
        assert_eq!(r.unlike_author.len(), 1, "{w}: {:?}", r.unlike_author);
    }
}
