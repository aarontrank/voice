//! Retrieval of the author's own passages for priming a draft.
#![cfg(feature = "embedded-model")]

use std::path::PathBuf;
use voice_analyzer_core::exemplars::{find, Passage};
use voice_analyzer_core::normalize::Options;
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::store::{ProfileStore, Store};
use voice_analyzer_core::{ingest, profile, tagger};

struct Corpus {
    dir: PathBuf,
    ps: ProfileStore,
}

impl Drop for Corpus {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Corpus {
    fn new(label: &str, docs: &[(&str, String)]) -> Corpus {
        let dir = std::env::temp_dir().join(format!("va3-ex-{}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let st = Store::open(Some(dir.join("store"))).unwrap();
        let ps = st.create_profile("p").unwrap();
        for (name, text) in docs {
            let f = dir.join(format!("{name}.md"));
            std::fs::write(&f, text).unwrap();
            let opts = ingest::IngestOptions {
                tags: vec![name.split('-').next().unwrap().into()],
                ..Default::default()
            };
            ingest::ingest(&ps, &tagger::embedded(), &[f], &opts).unwrap();
        }
        Corpus { dir, ps }
    }

    fn find(&self, draft: &str, n: usize) -> Vec<Passage> {
        self.find_in(draft, n, &Filter::default())
    }

    fn find_in(&self, draft: &str, n: usize, f: &Filter) -> Vec<Passage> {
        let stats = profile::rebuild(&self.ps, &Filter::default()).unwrap().stats();
        find(&self.ps, draft, &Options::default(), &stats, f, n, &tagger::embedded()).unwrap()
    }
}

/// `n` plain sentences of 11 words, never the same one twice.
fn plain(n: usize) -> String {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let name = |k: usize| [k / 676, k / 26 % 26, k % 26].map(|i| (b'a' + i as u8) as char);
    let sentence = |k| {
        format!("We walked home with x{} and said very little that night.", String::from_iter(name(k)))
    };
    let all: Vec<String> = (0..n).map(|_| sentence(NEXT.fetch_add(1, Ordering::Relaxed))).collect();
    all.join(" ")
}

fn words(s: &str) -> usize {
    s.split_whitespace().filter(|w| w.contains(char::is_alphanumeric)).count()
}

fn titles(found: &[Passage]) -> Vec<&str> {
    found.iter().map(|p| p.title.as_str()).collect()
}

#[test]
fn finds_the_subject_in_whole_paragraphs_of_150_to_300_words() {
    let boats = format!("The boats were late. {}", plain(9));
    let c = Corpus::new(
        "subject",
        &[
            ("boats", [plain(10), boats.clone(), plain(8), plain(7), plain(12)].join("\n\n")),
            ("gardens", [plain(10), format!("The garden grew. {}", plain(9)), plain(8)].join("\n\n")),
        ],
    );
    // A different form of the word, and function words both documents share.
    let found = c.find("What is the boat's story, and why was it so?", 3);
    assert_eq!(titles(&found), ["boats"], "at most one passage per document");
    let p = &found[0];
    assert!(p.text.contains(&boats), "{}", p.text);
    assert!((150..=300).contains(&p.words), "{}", p.words);
    assert_eq!(p.words, words(&p.text));
    assert!(c.find("Zeppelins!", 3).is_empty());
}

#[test]
fn a_paragraph_too_long_to_show_whole_is_cut_between_sentences() {
    let long = format!("{} The comet returned \u{2014} late. {}", plain(40), plain(40));
    let c = Corpus::new("long", &[("sky", long)]);
    let p = &c.find("comet", 1)[0];
    assert!(p.text.contains("The comet returned \u{2014} late."), "{}", p.text);
    assert!(p.text.starts_with("We walked") && p.text.ends_with("that night."), "{}", p.text);
    assert!((150..=300).contains(&words(&p.text)), "{}", words(&p.text));
}

#[test]
fn passages_keep_the_authors_marks_and_none_of_the_quoted_ones() {
    let c = Corpus::new(
        "marks",
        &[(
            "mail",
            format!(
                "\u{201C}Kites,\u{201D} I said \u{2014} *twice* \u{2014} on `Monday`. {}\n\n\
                 > Someone else wrote this about kites.\nKites again. {}",
                plain(8),
                plain(8)
            ),
        )],
    );
    let p = &c.find("kites", 1)[0];
    assert!(p.text.contains("\u{201C}Kites,\u{201D} I said \u{2014} *twice* \u{2014} on `Monday`."));
    assert!(p.text.contains("Kites again."));
    assert!(!p.text.contains("Someone else"), "{}", p.text);
}

#[test]
fn prefers_the_passage_that_sounds_like_the_author() {
    let odd = format!(
        "Trains!!! {}",
        "Notwithstanding; institutional; considerations; (unfortunately); WHICHEVER!!! ".repeat(34)
    );
    let mut docs: Vec<(&str, String)> = vec![("odd", odd), ("usual", format!("Trains ran. {}", plain(17)))];
    for name in ["a", "b", "c", "d", "e", "f"] {
        docs.push((name, format!("{} Item {name}.", plain(17))));
    }
    let c = Corpus::new("style", &docs);
    assert_eq!(titles(&c.find("trains", 2)), ["usual", "odd"]);
}

#[test]
fn never_hands_back_the_draft_or_the_same_passage_twice() {
    let essay = format!("Rivers rise. {}", plain(17));
    let c = Corpus::new(
        "dupes",
        &[
            ("first", essay.clone()),
            ("second", format!("{essay}\n\nA postscript.")),
            ("other", format!("Other rivers fall. {}", plain(18))),
        ],
    );
    assert_eq!(c.find("rivers", 3).len(), 2, "two versions of one essay are one exemplar");
    assert_eq!(titles(&c.find(&essay, 3)), ["other"], "revising an archived piece");
}

#[test]
fn a_shared_sign_off_does_not_make_two_letters_the_same() {
    let letter = |what: &str, n| format!("{what} {}\n\nWith love to all of you at home.", plain(n));
    let c = Corpus::new("signoff", &[("a", letter("Coal.", 13)), ("b", letter("Coal dust.", 13))]);
    assert_eq!(c.find("coal\n\nWith love to all of you at home.", 3).len(), 2);
}

#[test]
fn a_closing_line_after_a_full_length_paragraph_can_be_found() {
    let c = Corpus::new("tail", &[("a", format!("{}\n\nOnly then the heron came.", plain(15)))]);
    assert!(c.find("heron", 1)[0].text.ends_with("the heron came."));
}

#[test]
fn code_attached_to_a_paragraph_is_not_printed_with_it() {
    let code = "let kettle = boil(water, 100);\n".repeat(80);
    let c = Corpus::new("code", &[("a", format!("```\n{code}```\nCopper pans. {}", plain(15)))]);
    let p = &c.find("copper", 1)[0];
    assert!(!p.text.contains("kettle") && p.text.contains("Copper pans."), "{}", p.text);
}

#[test]
fn an_edited_long_paragraph_is_still_recognised_as_the_draft() {
    let essay = format!("Rivers rise. {}", plain(60));
    let c = Corpus::new("edited", &[("same", essay.clone()), ("other", format!("Rivers fall. {}", plain(16)))]);
    let draft = format!("A new opening about rivers, with several more words in it. {essay}");
    assert_eq!(titles(&c.find(&draft, 3)), ["other"]);
}

#[test]
fn choppy_prose_is_recognised_too() {
    let choppy: String = (0..60).map(|k| format!("Fog {k}a came. It went. ")).collect();
    let c = Corpus::new("choppy", &[("same", choppy.clone()), ("other", format!("Fog. {}", plain(16)))]);
    assert_eq!(titles(&c.find(&choppy, 3)), ["other"]);
}

#[test]
fn a_link_or_a_number_is_not_a_subject() {
    let linked = format!("See https://example.org/a and 123456 for more. {}", plain(16));
    let c = Corpus::new("link", &[("linked", linked)]);
    assert!(c.find("Ferries: https://example.com/b or 987654", 3).is_empty());
}

#[test]
fn looks_only_at_the_documents_the_filter_allows() {
    let c = Corpus::new(
        "filter",
        &[("email-1", format!("Salt. {}", plain(17))), ("essay-1", format!("Salt too. {}", plain(17)))],
    );
    let f = Filter { tag: Some("essay".into()), ..Default::default() };
    assert_eq!(titles(&c.find_in("salt", 3, &f)), ["essay-1"]);
}

#[test]
fn says_so_when_there_is_no_archive_or_no_question() {
    let c = Corpus::new("missing", &[("a", plain(20))]);
    let stats = profile::rebuild(&c.ps, &Filter::default()).unwrap().stats();
    let ask = |draft: &str| {
        find(&c.ps, draft, &Options::default(), &stats, &Filter::default(), 3, &tagger::embedded())
    };
    assert!(ask("and then the").unwrap_err().to_string().contains("subject"));
    for e in std::fs::read_dir(c.ps.dir.join("corpus/norm")).unwrap() {
        std::fs::remove_file(e.unwrap().path()).unwrap();
    }
    assert!(ask("home").unwrap_err().to_string().contains("--with-corpus"));
}
