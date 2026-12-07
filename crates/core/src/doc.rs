//! A document parsed into the units the feature families measure.

use crate::features::{self, Family};
use crate::normalize::{self, Normalized, Signals};
use crate::segment;
use crate::tagger::{TagId, Tagger};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Sentence {
    pub tokens: Vec<String>,
    pub tags: Vec<TagId>,
    /// Tokens containing at least one letter — the denominator for word rates.
    pub words: usize,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Doc {
    pub signals: Signals,
    pub sentences: Vec<Sentence>,
    /// Sentences per paragraph, for §6.5's paragraph rhythm features.
    pub para_sentence_counts: Vec<usize>,
    pub word_count: u64,
    pub char_count: u64,
}

impl Doc {
    pub fn build(norm: &Normalized, tagger: &Tagger<'_>) -> Doc {
        let mut scratch = tagger.scratch();
        let mut sentences = Vec::new();
        let mut para_sentence_counts = Vec::new();
        let mut word_count = 0u64;

        for para in segment::paragraphs(&norm.text) {
            let before = sentences.len();
            for s in segment::sentences(para) {
                let tokens = segment::tokenize(&s);
                if tokens.is_empty() {
                    continue;
                }
                let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
                let mut tags = Vec::with_capacity(tokens.len());
                tagger.tag_with(&refs, &mut scratch, &mut tags);
                let words = tokens.iter().filter(|t| segment::is_word(t)).count();
                word_count += words as u64;
                sentences.push(Sentence {
                    tokens,
                    tags,
                    words,
                });
            }
            para_sentence_counts.push(sentences.len() - before);
        }

        Doc {
            signals: norm.signals.clone(),
            sentences,
            para_sentence_counts,
            word_count,
            char_count: norm.text.chars().count() as u64,
        }
    }

    pub fn from_raw(raw: &str, opts: &normalize::Options, tagger: &Tagger<'_>) -> Doc {
        Doc::build(&normalize::normalize(raw, opts), tagger)
    }

    pub fn tokens(&self) -> impl Iterator<Item = &str> {
        self.sentences
            .iter()
            .flat_map(|s| s.tokens.iter().map(String::as_str))
    }

    pub fn tagged(&self) -> impl Iterator<Item = (&str, TagId)> + '_ {
        self.sentences.iter().flat_map(|s| {
            s.tokens
                .iter()
                .map(String::as_str)
                .zip(s.tags.iter().copied())
        })
    }

    pub fn sentence_lengths(&self) -> Vec<f64> {
        self.sentences.iter().map(|s| s.words as f64).collect()
    }
}

impl Doc {
    /// A window over the sentences of this document, for per-passage scoring
    /// (§8.5).
    ///
    /// Windows are cut on sentence boundaries rather than at a fixed word
    /// offset, because §6.5's rhythm features are computed from whole sentences
    /// and a window that bisects one would report a length that nobody wrote.
    /// The heading, list, code and link counts are still the whole document's:
    /// use `window_vector` to measure a window, or those rates come out inflated.
    pub fn window(&self, start: usize, end: usize) -> Doc {
        let end = end.min(self.sentences.len());
        let start = start.min(end);
        let sentences: Vec<Sentence> = self.sentences[start..end]
            .iter()
            .map(|s| Sentence {
                tokens: s.tokens.clone(),
                tags: s.tags.clone(),
                words: s.words,
            })
            .collect();
        let word_count = sentences.iter().map(|s| s.words as u64).sum();
        let mut first = 0usize;
        let para_sentence_counts = self
            .para_sentence_counts
            .iter()
            .map(|n| {
                let para = first..first + n;
                first = para.end;
                para.end.min(end).saturating_sub(para.start.max(start))
            })
            .filter(|n| *n > 0)
            .collect();
        let mut signals = self.signals.clone();
        // This passage's own dashes and quotes, in the document's proportions.
        let found = |glyph: fn(&str) -> usize| -> u32 {
            let tokens = sentences.iter().flat_map(|s| &s.tokens);
            tokens.map(|t| glyph(t)).sum::<usize>() as u32
        };
        let split = |n: u32, a: &mut u32, b: &mut u32| {
            let share = *a as f64 / (*a + *b).max(1) as f64;
            *a = (n as f64 * share).round() as u32;
            *b = n - *a;
        };
        let dashes = found(|t| (t == "--") as usize);
        split(dashes, &mut signals.em_dashes, &mut signals.double_hyphens);
        let quotes = found(|t| t.matches(['"', '\'']).count());
        split(quotes, &mut signals.curly_quotes, &mut signals.straight_quotes);
        Doc {
            signals,
            para_sentence_counts,
            word_count,
            char_count: 0,
            sentences,
        }
    }

    /// The feature vector of `window`, a passage of the document whose own
    /// vector is `parent`. Heading and link rates are properties of the document,
    /// so the passage takes those columns from it.
    pub fn window_vector(window: &Doc, parent: &[f32], tagger: &Tagger<'_>) -> Vec<f32> {
        let mut v = features::extract(window, tagger);
        for (i, c) in features::interpretable() {
            if c.family == Family::Structure && c.name.ends_with("_per_1k") {
                v[i] = parent[i];
            }
        }
        v
    }

    /// Cuts `count` passages of about `words` words, one from each equal share
    /// of the document. `phase` (0..1) places the passage inside its share, so
    /// that openings are not over-represented. A passage that sentence
    /// boundaries push far off the length asked for is left out.
    pub fn passages(&self, words: usize, count: usize, phase: f64) -> Vec<(usize, usize)> {
        let mut starts = vec![0usize];
        for s in &self.sentences {
            starts.push(starts[starts.len() - 1] + s.words);
        }
        let total = starts[starts.len() - 1];
        let nearest = |target: usize| {
            let i = starts.partition_point(|w| *w < target).min(starts.len() - 1);
            if i > 0 && target - starts[i - 1] <= starts[i].abs_diff(target) {
                i - 1
            } else {
                i
            }
        };
        let share = total as f64 / count.max(1) as f64;
        let slack = (share - words as f64).max(0.0);
        (0..count)
            .map(|k| {
                let a = nearest((k as f64 * share + phase * slack) as usize);
                (a, nearest(starts[a] + words))
            })
            .filter(|(a, b)| {
                let n = starts[*b] - starts[*a];
                n * 5 >= words * 4 && n * 4 <= words * 5
            })
            .collect()
    }

    /// Sentence index ranges for windows of about `words` words, overlapping by
    /// half so a passage that straddles a boundary is still seen whole.
    pub fn windows(&self, words: usize) -> Vec<(usize, usize)> {
        if self.sentences.is_empty() || words == 0 {
            return Vec::new();
        }
        if self.word_count <= words as u64 {
            return vec![(0, self.sentences.len())];
        }
        let mut out = Vec::new();
        let mut start = 0usize;
        while start < self.sentences.len() {
            let mut acc = 0usize;
            let mut end = start;
            while end < self.sentences.len() && acc < words {
                acc += self.sentences[end].words;
                end += 1;
            }
            out.push((start, end));
            if end >= self.sentences.len() {
                break;
            }
            // Step forward by half the window.
            let mut half = 0usize;
            let mut next = start;
            while next < end && half < words / 2 {
                half += self.sentences[next].words;
                next += 1;
            }
            start = next.max(start + 1);
        }
        out
    }
}

#[cfg(all(test, feature = "embedded-model"))]
mod tests {
    use super::*;

    fn parse(text: &str) -> Doc {
        let opts = normalize::Options::default();
        Doc::from_raw(text, &opts, &crate::tagger::embedded())
    }

    #[test]
    fn a_window_keeps_the_paragraphs_it_spans() {
        let d = parse("One is here. Two is here. Three is here.\n\nFour is here.\n\nFive is here. Six is here.");
        assert_eq!(d.para_sentence_counts, [3, 1, 2]);
        assert_eq!(d.window(1, 5).para_sentence_counts, [2, 1, 1]);
        assert_eq!(d.window(3, 4).para_sentence_counts, [1]);
    }

    #[test]
    fn a_window_has_the_heading_rate_of_its_document() {
        let t = crate::tagger::embedded();
        let d = parse(&format!("# Title\n\n{}", "The cat sat on the mat. ".repeat(40)));
        let parent = features::extract(&d, &t);
        let i = features::index_of("heading_per_1k").unwrap();
        assert!(parent[i] > 0.0);
        let v = Doc::window_vector(&d.window(5, 15), &parent, &t);
        assert_eq!(v[i], parent[i]);
    }

    /// A draft with no dash says nothing about which dash its writer prefers, and
    /// the author's passages have to read the same way to be compared with it.
    #[test]
    fn a_window_has_the_glyph_habits_it_would_have_as_a_draft() {
        let t = crate::tagger::embedded();
        let (plain, marked) = ("The cat sat on the mat.", "He said \u{201c}no\u{201d} \u{2014} twice.");
        let d = parse(&format!("{plain} {marked} {marked}"));
        let parent = features::extract(&d, &t);
        for (text, at) in [(plain, 0), (marked, 1)] {
            let window = Doc::window_vector(&d.window(at, at + 1), &parent, &t);
            let draft = features::extract(&parse(text), &t);
            for name in ["em_dash_pref", "curly_quote_pref"] {
                let i = features::index_of(name).unwrap();
                assert_eq!(window[i], draft[i], "{name} of {text:?}");
            }
        }
    }

    #[test]
    fn passages_are_the_length_asked_for_and_do_not_overlap() {
        let d = parse(&"The cat sat on the mat today. ".repeat(100));
        for phase in [0.0, 0.5, 0.99] {
            let cut = d.passages(100, 5, phase);
            assert_eq!(cut.len(), 5, "phase {phase}");
            for (a, b) in &cut {
                let n = d.window(*a, *b).word_count;
                assert!((95..=105).contains(&n), "{n} words");
            }
            assert!(cut.windows(2).all(|w| w[0].1 <= w[1].0), "{cut:?}");
        }
        assert_ne!(d.passages(100, 5, 0.0), d.passages(100, 5, 0.9));
    }

    #[test]
    fn a_passage_sentences_cannot_fit_is_left_out() {
        let giant = parse(&format!("{}.", "word and ".repeat(150)));
        assert!(giant.passages(100, 3, 0.5).is_empty());
        assert!(parse("").passages(100, 1, 0.5).is_empty());
    }
}
