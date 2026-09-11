//! A document parsed into the units the feature families measure.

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
            let sents = segment::sentences(para);
            para_sentence_counts.push(sents.len());
            for s in sents {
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
    /// The parent's normalization signals are carried over unchanged: headings
    /// and link density are properties of the document, not of a passage.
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
        Doc {
            signals: self.signals.clone(),
            para_sentence_counts: vec![sentences.len()],
            word_count,
            char_count: 0,
            sentences,
        }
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
