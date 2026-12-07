//! The author's prose is measured, not its markup.
#![cfg(feature = "embedded-model")]

use voice_analyzer_core::doc::Doc;
use voice_analyzer_core::extract::html_to_text;
use voice_analyzer_core::features::{extract, index_of, registry, schema_version};
use voice_analyzer_core::normalize::{normalize, Normalized, Options};
use voice_analyzer_core::phrases::ngrams_of_doc;
use voice_analyzer_core::segment::{paragraphs, sentences, tokenize};
use voice_analyzer_core::tagger;

fn norm(s: &str) -> Normalized {
    normalize(s, &Options::default())
}

fn doc(s: &str) -> Doc {
    Doc::from_raw(s, &Options::default(), &tagger::embedded())
}

fn at(s: &str, feature: &str) -> f32 {
    extract(&doc(s), &tagger::embedded())[index_of(feature).expect("feature exists")]
}

/// Sentences as token strings, through the whole pipeline.
fn sents(s: &str) -> Vec<String> {
    doc(s).sentences.iter().map(|s| s.tokens.join(" ")).collect()
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

// --- blocks ---

#[test]
fn each_list_item_is_a_sentence_in_one_paragraph() {
    for text in [
        "We still need:\n- fresh milk\n- brown eggs\n  from the farm\n- [x] bread",
        "We still need:\n1. fresh milk\n2. brown eggs\nfrom the farm\n3) bread",
    ] {
        let d = doc(text);
        assert_eq!(
            sents(text),
            ["We still need :", "fresh milk", "brown eggs from the farm", "bread"]
        );
        assert_eq!(d.para_sentence_counts, [4]);
        assert_eq!(d.signals.list_items, 3);
    }
}

#[test]
fn prose_straight_after_a_short_item_is_not_part_of_it() {
    assert_eq!(sents("- milk\n- eggs\nThen we left."), ["milk", "eggs", "Then we left ."]);
}

#[test]
fn a_year_or_number_at_a_line_wrap_is_not_a_list_item() {
    for text in ["It ended in\n1984. Nobody cried.", "We read chapter\n12. Nobody cried."] {
        assert_eq!(norm(text).signals.list_items, 0, "{text}");
        assert_eq!(sents(text).len(), 2, "{text}");
    }
}

#[test]
fn headings_are_counted_and_left_out() {
    for text in [
        "# Grand Title\nThe first sentence. The second.",
        "Grand Title\n===========\nThe first sentence. The second.",
        "Grand Title\n-----------\nThe first sentence. The second.",
    ] {
        assert_eq!(sents(text), ["The first sentence .", "The second ."], "{text}");
        assert_eq!(norm(text).signals.headings, 1, "{text}");
    }
}

#[test]
fn scene_breaks_are_neither_items_nor_headings() {
    for rule in ["* * *", "---", "***", "_____"] {
        let n = norm(&format!("She left the house.\n{rule}\nHe stayed."));
        assert_eq!(n.text, "She left the house.\n\nHe stayed.", "{rule}");
        assert_eq!((n.signals.list_items, n.signals.headings), (0, 0), "{rule}");
    }
}

#[test]
fn a_sentence_above_a_rule_is_not_a_heading() {
    for s in ["*She left.*", "(She left.)", "She left\u{2026}", "'She left.'", "She said:"] {
        assert_eq!(norm(&format!("{s}\n---\nHe stayed.")).signals.headings, 0, "{s}");
    }
}

#[test]
fn tables_are_left_out() {
    for text in [
        "Before it.\n\n| Name | Size |\n|------|:----:|\n| one | two |\n\nAfter it.",
        "Before it.\n\nName | Size\n-----|-----\none | two\n\nAfter it.",
    ] {
        assert_eq!(norm(text).text, "Before it.\n\nAfter it.", "{text}");
    }
}

#[test]
fn hard_wraps_do_not_change_the_sentences() {
    let flat = "The long day was over, said Mr. Brown, and \"What now?\" she asked. Nobody (not \
                even the dog) had an answer. They went home.";
    assert_eq!(sents(flat).len(), 3);
    for width in 1..80 {
        let mut wrapped = String::new();
        let mut col = 0;
        for w in flat.split(' ') {
            if col > 0 {
                let wrap = col + w.len() > width;
                wrapped.push(if wrap { '\n' } else { ' ' });
                col = if wrap { 0 } else { col + 1 };
            }
            wrapped.push_str(w);
            col += w.len();
        }
        assert_eq!(sents(&wrapped), sents(flat), "wrapped at {width}");
    }
}

#[test]
fn unpunctuated_front_matter_lookalikes_are_kept() {
    let n = norm("---\nIt began with a rule.\n\n---\nIt went on.");
    assert!(n.text.contains("It began with a rule."), "{}", n.text);
}

#[test]
fn front_matter_keys_may_hold_spaces_and_comments() {
    for fm in ["Date created: 2024-01-01\ntags: [a]", "# note\na.b: 1", "title:\n  x"] {
        assert_eq!(norm(&format!("---\n{fm}\n---\nBody here.")).text, "Body here.", "{fm}");
    }
}

#[test]
fn kept_quotes_lose_only_their_markers() {
    let opts = Options { strip_quotes: false, keep_code: false };
    let n = normalize("> Their words.\n> > Older words.\n\nMine.", &opts);
    assert_eq!(n.text, "Their words.\nOlder words.\n\nMine.");
}

// --- code, links, numbers ---

#[test]
fn a_fenced_block_leaves_nothing() {
    let text = "Run the thing.\n```sh\n# not a heading\n- not an item\nrm -- \"x\"\n```\nIt works.";
    let n = norm(text);
    assert_eq!(n.text, "Run the thing.\n\nIt works.");
    assert_eq!(n.signals.code_blocks, 1);
    assert_eq!((n.signals.headings, n.signals.list_items), (0, 0));
}

#[test]
fn a_fence_may_open_on_a_list_marker() {
    let n = norm("- ```sh\n  ls\n  ```\n\nKept prose.\n\n```\nx\n```");
    assert_eq!((n.text.as_str(), n.signals.code_blocks), ("Kept prose.", 2));
}

#[test]
fn an_unclosed_fence_does_not_swallow_the_document() {
    assert!(norm("Start.\n```\nThe rest of it.").text.contains("The rest of it."));
}

#[test]
fn kept_code_stays() {
    let opts = Options { strip_quotes: true, keep_code: true };
    let n = normalize("Run:\n```\nlet kept = 1;\n```\nand `inline`.", &opts);
    assert!(n.text.contains("let kept = 1;") && n.text.contains("inline"), "{}", n.text);
}

#[test]
fn placeholders_count_toward_length_only() {
    let with = "Please run `cargo test`-style checks on https://example.com/a_b_c. \
                Mail bob@example.com about 1,250,000 rows.";
    let d = doc(with);
    assert_eq!(d.sentences.len(), 2, "{:?}", sents(with));
    assert!(near(at(with, "sent_len_mean"), 5.5), "{}", at(with, "sent_len_mean"));
    assert_eq!(at(with, "allcaps_per_1k"), 0.0);
    assert_eq!(d.word_count, 7);
    assert!(!ngrams_of_doc(&d).keys().any(|k| k.contains('\u{2766}')));
    assert_eq!(d.signals.emphasis, 0);

    let v = |s: &str| extract(&doc(s), &tagger::embedded());
    let (a, b) = (v("We ran `x` twice today."), v("We ran twice today."));
    for (i, c) in registry().iter().enumerate() {
        if c.name.starts_with("cg:") || c.name == "mean_word_len" || c.name == "mattr_100" {
            assert_eq!(a[i], b[i], "{}", c.name);
        }
    }
}

#[test]
fn long_numbers_are_numerals() {
    let long = "They sold 1,250,000 and 340,000 and 98,500 of them.";
    assert!(near(at(long, "numeral_rate"), 4.0 / 5.0), "{}", at(long, "numeral_rate"));
}

#[test]
fn links_are_counted_once_each() {
    let n = norm(
        "See [one](https://a.example/x_(y)), [two][ref], ![pic](p.png) and \
         [https://b.example](https://b.example).\n\n[ref]: https://c.example",
    );
    assert_eq!(n.signals.urls, 3);
    assert!(n.text.starts_with("See one, two, and \u{2766}URL\u{2766}."), "{}", n.text);
}

#[test]
fn glyph_habits_are_counted_in_prose_only() {
    let n = norm(
        "---\ntitle: \"x -- y\"\n---\n<!-- \"a\" -- b -->\n> \"theirs\" -- \u{2014}\n\n\
         ```\n\"code\" --\n```\n\n| \"a\" | -- |\n|---|---|\n\nMine -- `\"c\" --flag` [a](b--c \"t\").",
    );
    let s = &n.signals;
    assert_eq!((s.double_hyphens, s.em_dashes, s.straight_quotes), (1, 0, 0));
}

#[test]
fn emphasis_markers_go_and_snake_case_stays() {
    let n = norm("A ***very*** **bold *and* sly** plan, _wrapped\nover_ for my_long_name at 2 * 3 * 4.");
    assert_eq!(n.text, "A very bold and sly plan, wrapped\nover for my_long_name at 2 * 3 * 4.");
    assert_eq!(n.signals.emphasis, 4);
}

// --- sentences ---

#[test]
fn abbreviations_depend_on_context() {
    for (n, text) in [
        (2, "She said no. He left."),
        (1, "We stayed in No. 5 until dawn."),
        (2, "We sat in the sun. Birds sang."),
        (2, "There he sat. Birds sang."),
        (1, "We meet on Sat. 3 May at noon."),
        (1, "We meet on Sat. May 3 at noon."),
        (1, "It was due Mar. 5 at noon."),
        (2, "He ate a fig. I ate two."),
        (1, "As Fig. 3 and Fig. B and Vol. II show, it works."),
        (1, "They drove to St. Paul in March."),
        (2, "They live on Main St. The house is red."),
        (2, "So did I. Bob left."),
        (1, "The architect I. M. Pei drew it."),
        (1, "The story by A. I. Smith is short."),
        (2, "We chose plan B. It failed."),
        (2, "He works for Acme Inc. The pay is good."),
        (1, "He works for Acme Inc. Boston and likes it."),
        (2, "He is a sales rep. Bob is not."),
        (1, "We wrote to Rep. Jones about it."),
        (1, "We met (Dr. Jones was there) at noon."),
        (1, "We met J.R. Jones at noon."),
        (2, "The rate was 2.5. Prices rose."),
        (1, "Use a short form, e.g. The Times, here."),
    ] {
        let s = sentences(text);
        assert_eq!(s.len(), n, "{s:?}");
    }
    assert_eq!(tokenize("She said no."), ["She", "said", "no", "."]);
    assert_eq!(tokenize("So did I."), ["So", "did", "I", "."]);
    assert_eq!(tokenize("in No. 5"), ["in", "No.", "5"]);
}

#[test]
fn a_title_before_a_line_wrap_does_not_end_a_sentence() {
    assert_eq!(sentences("We saw Mr.\nBrown today.").len(), 1);
    assert_eq!(sentences("i went home.\nthen i slept.").len(), 2);
}

#[test]
fn sentences_open_with_brackets_single_quotes_and_placeholders() {
    for text in ["He left. (She stayed.)", "He left. 'Why?' she said.", "He left. `ls` ran."] {
        assert_eq!(sents(text).len(), 2, "{text}");
    }
    assert_eq!(sents("It was ten a.m. (or so) when he left.").len(), 1);
}

// --- quotes, dashes, ellipses ---

#[test]
fn single_quotes_are_tokens_and_apostrophes_are_not() {
    assert_eq!(
        tokenize("'I like,' he said, 'the dogs' and 'tis so.'"),
        ["'", "I", "like", ",", "'", "he", "said", ",", "'", "the", "dogs", "'", "and", "'tis",
         "so", ".", "'"]
    );
    assert_eq!(tokenize("get 'em goin' in the '90s"), ["get", "'em", "goin'", "in", "the", "'90s"]);
    assert_eq!(tokenize("the dogs' bowls"), ["the", "dogs", "'", "bowls"]);
    assert_eq!(tokenize("rock 'n' roll"), ["rock", "'n'", "roll"]);
    assert_eq!(tokenize("'goin'"), ["'", "goin", "'"]);
}

#[test]
fn contractions_exclude_possessives_and_quotes() {
    assert_eq!(at("'Come here,' said Anna's brother to the dog's owner.", "contraction_rate"), 0.0);
    assert!(at("It's late and they're tired, so get 'em home.", "contraction_rate") > 200.0);
}

#[test]
fn every_dash_spelling_is_one_token() {
    for dash in ["--", " -- ", "\u{2014}", " \u{2014} ", " - ", " \u{2013} ", "---", " -\n"] {
        let text = format!("It was late{dash}very late.");
        assert_eq!(sents(&text), ["It was late -- very late ."], "{dash:?}");
    }
    for range in ["10\u{2013}20", "10 \u{2013} 20", "10--20", "10 - 20", "$5\u{2013}$9", "9am\u{2013}5pm"] {
        assert_eq!(at(&format!("It took {range} tries."), "dash_per_1k"), 0.0, "{range}");
    }
    assert_eq!(sents("- low was 10\n- -5 at night"), ["low was 10", "-5 at night"]);
    let flag = norm("Pass --force to it.");
    assert_eq!((flag.text.as_str(), flag.signals.double_hyphens), ("Pass --force to it.", 0));
}

#[test]
fn an_ellipsis_is_one_token() {
    for dots in ["...", "\u{2026}", " . . .", "... "] {
        let text = format!("Well{dots} maybe so.");
        assert_eq!(sents(&text), ["Well ... maybe so ."], "{dots:?}");
        assert!(at(&text, "ellipsis_per_1k") > 0.0);
    }
    assert_eq!(tokenize("wait...what"), ["wait", "...", "what"]);
}

// --- features ---

#[test]
fn ratios_without_evidence_are_neutral() {
    for f in ["em_dash_pref", "curly_quote_pref", "hedge_booster_ratio", "numeral_rate", "oxford_comma_rate"] {
        assert_eq!(at("The cat sat on the mat.", f), 0.5, "{f}");
        assert_eq!(at("", f), 0.5, "{f}");
    }
    let many = "It was late \u{2014} too late. ".repeat(50);
    assert!(at(&many, "em_dash_pref") > 0.95);
}

#[test]
fn oxford_comma_counts_only_real_series() {
    let rate = |s: &str| at(s, "oxford_comma_rate");
    assert!(near(rate("We brought bread, cheese, and wine."), 2.0 / 3.0));
    assert!(near(rate("We brought bread, cheese and wine."), 1.0 / 3.0));
    for none in [
        "When the rain stopped, we walked to the river, and the children swam.",
        "We had tea, and the children slept.",
        "In Paris, bread and cheese are cheap.",
        "Last year, sales and profits fell.",
        "There was tea, coffee, and he drank it.",
    ] {
        assert_eq!(rate(none), 0.5, "{none}");
    }
}

#[test]
fn prepositions_are_not_subordinators() {
    let f = "subordinator_per_sentence";
    assert_eq!(at("The cat sat on the mat in the hall of the house.", f), 0.0);
    assert_eq!(at("She stayed because it rained, although he left.", f), 2.0);
}

#[test]
fn hapax_rate_does_not_depend_on_length() {
    let text = |n: usize| {
        (0..n).fold(String::new(), |t, i| {
            let word: String = (i * i % 61).to_string().bytes().map(|b| (b + 49) as char).collect();
            t + "the q" + &word + " "
        })
    };
    let (short, long) = (at(&text(50), "hapax_rate"), at(&text(1000), "hapax_rate"));
    assert!((short - long).abs() < 0.1, "{short} vs {long}");
}

#[test]
fn extractor_changes_change_the_schema() {
    use voice_analyzer_core::tagger::hash::Fnv;
    let names = registry().iter().fold(Fnv::new(), |h, c| h.text(&c.name).byte(0xff));
    assert_ne!(schema_version(), names.get(), "column names alone are not the schema");
}

// --- html ---

#[test]
fn html_structure_reaches_the_normalizer() {
    let html = "<html><head><title>Tab title</title></head><body><nav><a>Home</a></nav>\
        <h2>Big<br>heading</h2><p>First\n\n- line <code>x &gt; `1`</code> here.</p>\
        <ul><li><p>one</p></li><li>two</li></ul>\
        <blockquote><p>Their words.</p><p>More of theirs.</p></blockquote>\
        <pre><code>let a = 1;\n\nlet b = 2;</code></pre><!-- a > b --><p>1 < 2, it&#x2019;s true.</p>\
        <table><tr><th>Name</th></tr><tr><td>cell</td></tr></table>\
        <table><tr><td>Layout prose.</td></tr></table><footer>Copyright</footer></body></html>";
    let n = norm(&html_to_text(html));
    assert_eq!(
        n.text,
        "First - line \u{2766}CODE\u{2766} here.\n\n\u{2028}one\n\u{2028}two\n\n1 < 2, it's true.\n\nLayout prose."
            .replace(" - ", " -- ")
    );
    let s = &n.signals;
    assert_eq!((s.headings, s.list_items, s.code_blocks, s.inline_code), (1, 2, 1, 1));
    assert!(s.quoted_lines >= 2);
}

#[test]
fn unclosed_html_does_not_swallow_the_document() {
    for html in ["<nav>Menu<p>Body text.", "<footer><p>Body text.", "<h1>T<p>Body text.",
                 "<ul><li></ul><p>Body text.", "<!-- <p>Body text.", "a <b Body text.",
                 "<p><code>x<p>Body text."] {
        assert!(norm(&html_to_text(html)).text.contains("Body text."), "{html}");
    }
    assert!(html_to_text("<p>Some longer prose.</p><pre>code").ends_with("```\n"));
}

#[test]
fn html_prose_survives_tables_and_pre() {
    let text = |h: &str| norm(&html_to_text(h)).text;
    assert_eq!(
        text("<table><tr><td><p>Dear all.</p><table><tr><th>A</th></tr></table><p>Bye.</p></td></tr></table>"),
        "Dear all.\n\nBye."
    );
    assert_eq!(
        text("<body><pre style='x'>Dear Bob,\nI went to `town`.\n\nIt was good.</pre></body>"),
        "Dear Bob,\nI went to \u{2766}CODE\u{2766}.\n\nIt was good."
    );
    assert_eq!(
        text("<ol><li><pre>cargo build</pre></li></ol><p>Real prose here.</p><pre>x</pre><p>The end.</p>"),
        "Real prose here.\n\nThe end."
    );
}

// --- no panics ---

/// Characters whose lowercase form has a different byte length, beside markup
/// and the pipeline's own private characters.
#[test]
fn awkward_unicode_never_panics() {
    const PIECES: &[&str] = &[
        "\u{130}", "\u{1E9E}", "\u{212A}", "\u{23A}", "\u{2028}", "\u{2766}", "\u{2766}CODE\u{2766}",
        "e\u{301}", "\u{1F468}\u{200D}\u{1F469}", "\u{FEFF}", "\u{A0}", "n't", "N'T", "'s", "'", "\u{2019}",
        "\"", ".", "...", "\u{2026}", "-", "--", "\u{2013}", "\u{2014}", "<", ">", "</", "<p>", "<li>", "<h1>",
        "<pre>", "</pre>", "<code>", "</code>", "<script", "</script>", "<nav>", "<table>", "<th>", "<!--",
        "-->", "&", "&#x110000;", "&#65;", ";", "`", "```", "~~~", "|", "|-", "#", "# ", "- ", "1. ", "> ",
        "*", "_", "[", "](", ")", "[a]: ", "http://", "a@b.co", "12,345", "5", "$", "I.", "St.", "No.", "a",
        "Z", " ", "\n", "\n\n", "\t", "\r\n", "---\n", "===",
    ];
    assert_eq!(tokenize("\u{130}\u{130}n't"), ["\u{130}\u{130}", "n't"]);
    assert_eq!(html_to_text("\u{130}\u{130}<p>\u{e9}</p>").trim(), "\u{130}\u{130}\n\n\u{e9}");
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..30_000 {
        let mut s = String::new();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let mut y = x;
        for _ in 0..(x >> 60) {
            s.push_str(PIECES[(y % PIECES.len() as u64) as usize]);
            y = y.rotate_left(11).wrapping_mul(0x2545_F491_4F6C_DD1D);
        }
        for text in [html_to_text(&s), s] {
            let n = norm(&text);
            for raw in [text.as_str(), n.text.as_str()] {
                tokenize(raw);
                for p in paragraphs(raw) {
                    for sent in sentences(p) {
                        assert!(!sent.contains('\u{2028}'), "break emitted for {text:?}");
                        tokenize(&sent);
                    }
                }
            }
        }
    }
}
