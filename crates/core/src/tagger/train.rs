//! Averaged-perceptron training (Honnibal-style).
//!
//! Compiled only under the `train` feature, so none of this reaches the shipped
//! binary. It deliberately shares `features.rs` and `model.rs` with inference:
//! the trainer and the runtime cannot disagree about how a feature key is built
//! or how a model is laid out, because there is only one implementation of each.

use super::features::{build_context, extract, tagdict_key, TagId, N_TEMPLATES, NO_TAG};
use super::model;
use std::collections::HashMap;

#[derive(Clone)]
pub struct TaggedSentence {
    pub words: Vec<String>,
    pub tags: Vec<TagId>,
}

/// One (feature, tag) weight, with the bookkeeping for lazy averaging: rather
/// than summing every weight at every step, each cell remembers when it last
/// changed and settles its own account on the next touch.
#[derive(Clone, Copy, Default)]
struct Cell {
    w: f32,
    total: f32,
    ts: u64,
}

#[derive(Default)]
pub struct Trainer {
    tag_names: Vec<String>,
    tag_ids: HashMap<String, TagId>,
    weights: HashMap<u64, Vec<(TagId, Cell)>>,
    tagdict: HashMap<u64, TagId>,
    step: u64,
    averaged: bool,
}

impl Trainer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern_tag(&mut self, name: &str) -> TagId {
        if let Some(&id) = self.tag_ids.get(name) {
            return id;
        }
        let id = self.tag_names.len() as TagId;
        self.tag_names.push(name.to_string());
        self.tag_ids.insert(name.to_string(), id);
        id
    }

    pub fn n_tags(&self) -> usize {
        self.tag_names.len()
    }

    pub fn n_features(&self) -> usize {
        self.weights.len()
    }

    pub fn tagdict_len(&self) -> usize {
        self.tagdict.len()
    }

    pub fn tag_name(&self, id: TagId) -> &str {
        self.tag_names.get(id as usize).map(String::as_str).unwrap_or("?")
    }

    /// Words that are overwhelmingly one tag get answered from a lookup table
    /// instead of the model. This is both a speed win and an accuracy win: it
    /// removes the chance of the perceptron second-guessing "the".
    pub fn build_tagdict(&mut self, sents: &[TaggedSentence], min_count: u32, min_ratio: f64) {
        let mut counts: HashMap<String, HashMap<TagId, u32>> = HashMap::new();
        for s in sents {
            for (w, t) in s.words.iter().zip(s.tags.iter()) {
                *counts.entry(w.clone()).or_default().entry(*t).or_insert(0) += 1;
            }
        }
        self.tagdict.clear();
        for (word, tags) in &counts {
            let total: u32 = tags.values().sum();
            if total < min_count {
                continue;
            }
            // Highest count wins; ties break to the lowest tag id so the table is
            // a deterministic function of the corpus, not of hash order.
            let best = tags
                .iter()
                .max_by_key(|(t, c)| (**c, std::cmp::Reverse(**t)));
            if let Some((&bt, &bc)) = best {
                if bc as f64 / total as f64 >= min_ratio {
                    self.tagdict.insert(tagdict_key(word), bt);
                }
            }
        }
    }

    fn predict_raw(&self, feats: &[u64], scores: &mut [f32]) -> TagId {
        for s in scores.iter_mut() {
            *s = 0.0;
        }
        for &f in feats {
            if let Some(entry) = self.weights.get(&f) {
                for (t, c) in entry {
                    scores[*t as usize] += c.w;
                }
            }
        }
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &s) in scores.iter().enumerate() {
            if s > best_score {
                best_score = s;
                best = i;
            }
        }
        best as TagId
    }

    fn bump(entry: &mut Vec<(TagId, Cell)>, tag: TagId, delta: f32, step: u64) {
        if let Some((_, c)) = entry.iter_mut().find(|(t, _)| *t == tag) {
            c.total += (step - c.ts) as f32 * c.w;
            c.ts = step;
            c.w += delta;
            return;
        }
        entry.push((
            tag,
            Cell {
                w: delta,
                total: 0.0,
                ts: step,
            },
        ));
    }

    fn update(&mut self, feats: &[u64], truth: TagId, guess: TagId) {
        self.step += 1;
        let step = self.step;
        for &f in feats {
            let entry = self.weights.entry(f).or_default();
            Self::bump(entry, truth, 1.0, step);
            Self::bump(entry, guess, -1.0, step);
        }
    }

    /// Returns (correct, total) over the epoch.
    pub fn train_epoch(&mut self, sents: &[TaggedSentence], order: &[usize]) -> (u64, u64) {
        let mut feats = Vec::with_capacity(N_TEMPLATES);
        let mut scores = vec![0.0f32; self.tag_names.len()];
        let (mut correct, mut total) = (0u64, 0u64);

        for &si in order {
            let s = &sents[si];
            let ctx = build_context(s.words.iter().map(String::as_str));
            let mut prev = NO_TAG;
            let mut prev2 = NO_TAG;
            for k in 0..s.words.len() {
                let i = k + 2;
                let truth = s.tags[k];
                let guess = match self.tagdict.get(&tagdict_key(&s.words[k])) {
                    Some(&t) => t,
                    None => {
                        extract(i, &s.words[k], &ctx, prev, prev2, &mut feats);
                        let g = self.predict_raw(&feats, &mut scores);
                        if g != truth {
                            self.update(&feats, truth, g);
                        }
                        g
                    }
                };
                correct += (guess == truth) as u64;
                total += 1;
                prev2 = prev;
                prev = guess;
            }
        }
        (correct, total)
    }

    /// Settles every cell's running total and replaces each weight with its
    /// average over training. Averaging is what makes the perceptron stable;
    /// the final raw weights are whatever the last few sentences happened to say.
    pub fn average(&mut self) {
        if self.averaged {
            return;
        }
        let last = self.step;
        let divisor = last.max(1) as f32;
        for entry in self.weights.values_mut() {
            for (_, c) in entry.iter_mut() {
                c.total += (last - c.ts) as f32 * c.w;
                c.ts = last;
                c.w = c.total / divisor;
            }
        }
        self.averaged = true;
    }

    pub fn is_averaged(&self) -> bool {
        self.averaged
    }

    /// Serializes, dropping weights whose magnitude is below `prune`.
    ///
    /// Most averaged weights are near zero — a feature that fired a handful of
    /// times and was never decisive. Dropping them is where the size reduction
    /// comes from; §13.5 budgets under 12 MB for the whole binary.
    pub fn export(&self, prune: f32) -> Vec<u8> {
        debug_assert!(self.averaged, "export before average() produces raw weights");
        let mut feats: Vec<(u64, Vec<(TagId, f32)>)> = Vec::with_capacity(self.weights.len());
        for (&k, entry) in &self.weights {
            let mut ts: Vec<(TagId, f32)> = entry
                .iter()
                .filter(|(_, c)| c.w.abs() > prune)
                .map(|(t, c)| (*t, c.w))
                .collect();
            if ts.is_empty() {
                continue;
            }
            ts.sort_by_key(|(t, _)| *t);
            feats.push((k, ts));
        }
        feats.sort_by_key(|(k, _)| *k);
        let mut td: Vec<(u64, TagId)> = self.tagdict.iter().map(|(&k, &v)| (k, v)).collect();
        td.sort_by_key(|(k, _)| *k);
        model::serialize(&self.tag_names, &feats, &td)
    }
}
