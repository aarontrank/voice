//! Turning raw distances into a calibrated probability (§7.5, §8.4).
//!
//! The central idea is that "far from the centroid" means nothing on its own.
//! It only means something against two reference distributions: how far the
//! author's *own* documents sit from their profile (leave-one-out), and how far
//! *other people's* documents sit from it (the impostor pool). A logistic fit
//! over those two populations is what makes 80 mean "about 80% likely", rather
//! than "0.8 of some distance unit".
//!
//! §13.4: LOO is N profile rebuilds, and it runs on every ingest. That is only
//! affordable because a rebuild-without-one-document is a rank-1 update to
//! precomputed column sums rather than a fresh pass over the corpus.

use crate::background::Background;
use crate::error::Result;
use crate::features;
use crate::profile::Stats;
use crate::score::{self, Rounds};
use crate::store::manifest::DocRecord;
use crate::store::vectors::Vectors;
use crate::store::ProfileStore;
use fusion::Fusion;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

mod fusion;
pub mod windows;

/// Whole background documents used when the background has no passages.
const IMPOSTOR_SAMPLE: usize = 200;
/// Populations a length needs before it gets a fit of its own.
const MIN_GENUINE: usize = 8;
const MIN_IMPOSTOR: usize = 30;
/// The draft length a calibration's summary fields describe.
const SUMMARY_WORDS: usize = 400;
/// D11: what a corpus, and one register of it, must hold before it is scored.
const FLOOR: (usize, u64) = (10, 15_000);
const REGISTER_FLOOR: (usize, u64) = (8, 5_000);
pub const DEFAULT_SEED: u64 = 20_260_827;

/// Precomputed column sums, so excluding one document costs O(features) rather
/// than a full re-aggregation.
pub struct LeaveOneOut<'a> {
    vectors: &'a Vectors,
    rows: Vec<usize>,
    weights: Vec<f64>,
    sum_w: f64,
    sum_wx: Vec<f64>,
    sum_wx2: Vec<f64>,
}

impl<'a> LeaveOneOut<'a> {
    pub fn new(docs: &[DocRecord], vectors: &'a Vectors) -> LeaveOneOut<'a> {
        let cols = features::N_FEATURES;
        let mut rows = Vec::new();
        let mut weights = Vec::new();
        let mut sum_w = 0.0;
        let mut sum_wx = vec![0.0f64; cols];
        let mut sum_wx2 = vec![0.0f64; cols];

        for d in docs {
            if d.row < 0 {
                continue;
            }
            let Some(v) = vectors.row(d.row as usize) else {
                continue;
            };
            let w = d.words.max(1) as f64;
            rows.push(d.row as usize);
            weights.push(w);
            sum_w += w;
            for (c, x) in v.iter().enumerate() {
                let x = *x as f64;
                sum_wx[c] += w * x;
                sum_wx2[c] += w * x * x;
            }
        }
        LeaveOneOut {
            vectors,
            rows,
            weights,
            sum_w,
            sum_wx,
            sum_wx2,
        }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn row(&self, i: usize) -> Option<&[f32]> {
        self.vectors.row(*self.rows.get(i)?)
    }

    pub fn stats_excluding(&self, skip: Option<usize>) -> Stats {
        self.stats_without(skip.as_slice())
    }

    /// Statistics over every document not in `skip`. Matches `Profile::build`'s
    /// weighting exactly, or the genuine distribution would be calibrated
    /// against a differently-computed profile than the one used at scoring time.
    pub fn stats_without(&self, skip: &[usize]) -> Stats {
        let cols = features::N_FEATURES;
        let mut out = Stats::zeros(cols);
        let n = self.rows.len().saturating_sub(skip.len());
        let sw = self.sum_w - skip.iter().map(|i| self.weights[*i]).sum::<f64>();
        if n == 0 || sw <= 0.0 {
            return out;
        }
        for c in 0..cols {
            let (mut s1, mut s2) = (self.sum_wx[c], self.sum_wx2[c]);
            for i in skip {
                let x = self.row(*i).map_or(0.0, |r| r[c] as f64);
                s1 -= self.weights[*i] * x;
                s2 -= self.weights[*i] * x * x;
            }
            let mean = s1 / sw;
            let var_pop = (s2 / sw - mean * mean).max(0.0);
            let var = if n > 1 {
                var_pop * n as f64 / (n - 1) as f64
            } else {
                0.0
            };
            out.mean[c] = mean;
            out.sd[c] = var.sqrt();
            out.p10[c] = mean;
            out.p90[c] = mean;
        }
        out
    }
}

/// The three raw scorer outputs, before fusion.
#[derive(Debug, Clone, Copy)]
pub struct Raw {
    pub delta_cosine: f64,
    pub deviation: f64,
    pub impostor: f64,
}

impl Raw {
    fn as_array(&self) -> [f64; 3] {
        [self.delta_cosine, self.deviation, self.impostor]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    pub schema_version: u64,
    pub built_at: String,
    pub n_genuine: usize,
    pub n_impostor: usize,
    pub seed: u64,
    // Everything from here to `genuine_deviation_p90` describes a 400-word draft,
    // or the nearest length that has a score. Scoring uses `by_length`.
    pub auc: f64,
    pub eer: f64,
    pub score_at_far5: u8,
    pub score_at_far1: u8,
    /// D10: the bar a candidate must clear, derived from the author's own weaker
    /// passages rather than picked as a constant.
    pub recommended_threshold: u8,
    pub genuine_sd: f64,
    /// Weighted deviation of the author's own passages against their own
    /// profile. §10.2 uses this to tell an agent when it has closed the gap as
    /// far as the author's own writing does, and should stop editing.
    pub genuine_deviation_p90: f64,
    /// False when the fit had too little to work with; the CLI refuses to print
    /// a score rather than printing an uncalibrated one.
    pub usable: bool,
    pub notes: Vec<String>,
    /// Shortest first. Empty in a file written before lengths were calibrated
    /// separately; `load_fresh` rejects such a file.
    #[serde(default)]
    pub by_length: Vec<LengthFit>,
}

/// What the author's own passages of one length look like, and how to score a
/// draft of that length. Short text is noisier than long text, so a distance
/// that is ordinary at 100 words is a clear mismatch at 1,600.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LengthFit {
    pub words: usize,
    /// The length `fusion` was fitted at: another one when too little of other
    /// people's writing is this long.
    pub fitted_at: usize,
    /// `None` when strangers' passages of this length are as close to the profile
    /// as the author's: a draft this long gets no score.
    pub fusion: Option<Fusion>,
    /// Log-odds that 75% of the author's own passages reach.
    pub pass: f64,
    /// Log-odds that 5% of other people's passages reach.
    pub far5: f64,
    pub deviation_mean: f64,
    pub deviation_p90: f64,
    pub scalar: ScalarStats,
}

/// The interpretable columns of the author's passages of one length.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalarStats {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
    pub p10: Vec<f64>,
    pub p90: Vec<f64>,
}

impl ScalarStats {
    fn of(vectors: &[&[f32]]) -> ScalarStats {
        let n = vectors.len() as f64;
        let mut out = ScalarStats {
            mean: Vec::new(),
            sd: Vec::new(),
            p10: Vec::new(),
            p90: Vec::new(),
        };
        for c in 0..features::N_SCALAR {
            let mut xs: Vec<f64> = vectors.iter().map(|v| v[c] as f64).collect();
            xs.sort_by(f64::total_cmp);
            let mean = xs.iter().sum::<f64>() / n;
            let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
            out.mean.push(mean);
            out.sd.push(var.sqrt());
            out.p10.push(percentile(&xs, 0.10));
            out.p90.push(percentile(&xs, 0.90));
        }
        out
    }

    /// `whole`, with the interpretable columns replaced by these.
    fn over(&self, whole: &Stats) -> Stats {
        let mut out = whole.clone();
        for (to, from) in [
            (&mut out.mean, &self.mean),
            (&mut out.sd, &self.sd),
            (&mut out.p10, &self.p10),
            (&mut out.p90, &self.p90),
        ] {
            to[..from.len()].copy_from_slice(from);
        }
        out
    }
}

pub(crate) fn sigmoid(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

fn points(logit: f64) -> u8 {
    (sigmoid(logit) * 100.0).round() as u8
}

impl Calibration {
    fn unusable(seed: u64, notes: Vec<String>) -> Calibration {
        Calibration {
            schema_version: features::schema_version(),
            built_at: crate::date::today(),
            n_genuine: 0,
            n_impostor: 0,
            seed,
            auc: 0.5,
            eer: 0.5,
            score_at_far5: 0,
            score_at_far1: 0,
            recommended_threshold: 0,
            genuine_sd: 0.0,
            genuine_deviation_p90: 0.0,
            usable: false,
            notes,
            by_length: Vec::new(),
        }
    }

    /// The fits on either side of a draft length, and how far between them it
    /// falls on a log scale. Past either end, the end fit stands for both.
    fn around(&self, words: u64) -> Option<(&LengthFit, &LengthFit, f64)> {
        let above = self.by_length.iter().position(|f| f.words as u64 >= words);
        let hi = above.unwrap_or(self.by_length.len().checked_sub(1)?);
        let lo = if above.is_some() { hi.saturating_sub(1) } else { hi };
        let (lo, hi) = (&self.by_length[lo], &self.by_length[hi]);
        let ln = |w: f64| w.max(1.0).ln();
        let (a, b) = (ln(lo.words as f64), ln(hi.words as f64));
        let share = if b > a {
            ((ln(words as f64) - a) / (b - a)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Some((lo, hi, share))
    }

    /// Reads a quantity off the fits at a draft length. `None` without any.
    pub fn at(&self, words: u64, value: impl Fn(&LengthFit) -> f64) -> Option<f64> {
        let (lo, hi, share) = self.around(words)?;
        Some(value(lo) * (1.0 - share) + value(hi) * share)
    }

    /// The author's statistics as a draft of this length should be measured
    /// against: the interpretable columns as they run in passages this long, the
    /// wide blocks from whole documents.
    pub fn stats_at(&self, words: u64, whole: &Stats) -> Stats {
        let Some((lo, hi, share)) = self.around(words) else {
            return whole.clone();
        };
        let mix = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(a, b)| a * (1.0 - share) + b * share).collect()
        };
        ScalarStats {
            mean: mix(&lo.scalar.mean, &hi.scalar.mean),
            sd: mix(&lo.scalar.sd, &hi.scalar.sd),
            p10: mix(&lo.scalar.p10, &hi.scalar.p10),
            p90: mix(&lo.scalar.p90, &hi.scalar.p90),
        }
        .over(whole)
    }

    /// `None` when this calibration cannot support a score (D11).
    pub fn score(&self, raw: &Raw, words: u64) -> Option<u8> {
        self.read(words, |_, fusion| fusion.logit(raw))
    }

    /// The score that 75% of the author's own writing of this length reaches.
    pub fn pass_mark(&self, words: u64) -> Option<u8> {
        self.read(words, |f, _| f.pass)
    }

    /// The score that 5% of other people's writing of this length reaches.
    pub fn far5(&self, words: u64) -> Option<u8> {
        self.read(words, |f, _| f.far5)
    }

    fn read(&self, words: u64, logit: impl Fn(&LengthFit, &Fusion) -> f64) -> Option<u8> {
        let (lo, hi, share) = self.around(words).filter(|_| self.usable)?;
        let of = |f: &LengthFit| Some(logit(f, f.fusion.as_ref()?));
        // A fit that contributes nothing at this length may be missing.
        let mixed = if share >= 1.0 {
            of(hi)?
        } else if share <= 0.0 {
            of(lo)?
        } else {
            of(lo)? * (1.0 - share) + of(hi)? * share
        };
        Some(points(mixed))
    }

    /// §7.5 step 5: say plainly when 0-100 does not mean much on this profile,
    /// rather than letting a well-formatted number imply confidence it lacks.
    pub fn quality(&self) -> &'static str {
        if !self.usable {
            "unusable"
        } else if self.auc >= 0.95 {
            "strong"
        } else if self.auc >= 0.85 {
            "adequate"
        } else if self.auc >= 0.75 {
            "weak"
        } else {
            "poor"
        }
    }
}

/// Area under the ROC curve, by rank. Ties are handled by averaging, which
/// matters when many impostors land on identical scores.
fn auc(genuine: &[f64], impostor: &[f64]) -> f64 {
    if genuine.is_empty() || impostor.is_empty() {
        return 0.5;
    }
    let mut all: Vec<(f64, bool)> = genuine
        .iter()
        .map(|s| (*s, true))
        .chain(impostor.iter().map(|s| (*s, false)))
        .collect();
    all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut rank_sum = 0.0f64;
    let mut i = 0usize;
    while i < all.len() {
        let mut j = i;
        while j + 1 < all.len() && all[j + 1].0 == all[i].0 {
            j += 1;
        }
        let avg_rank = ((i + 1) + (j + 1)) as f64 / 2.0;
        for k in i..=j {
            if all[k].1 {
                rank_sum += avg_rank;
            }
        }
        i = j + 1;
    }
    let n1 = genuine.len() as f64;
    let n0 = impostor.len() as f64;
    ((rank_sum - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)).clamp(0.0, 1.0)
}

pub(crate) fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let f = idx - lo as f64;
    sorted[lo] * (1.0 - f) + sorted[hi] * f
}

/// Equal-error rate: the operating point where false accepts equal false
/// rejects. A single number for "how confusable are these two populations".
fn eer(genuine: &[f64], impostor: &[f64]) -> f64 {
    let mut best = 1.0f64;
    for step in 0..=100 {
        let t = step as f64 / 100.0;
        let far =
            impostor.iter().filter(|s| **s >= t).count() as f64 / impostor.len().max(1) as f64;
        let frr = genuine.iter().filter(|s| **s < t).count() as f64 / genuine.len().max(1) as f64;
        let gap = (far - frr).abs();
        if gap < best {
            best = gap;
            if gap < 1e-9 {
                return (far + frr) / 2.0;
            }
        }
    }
    let mut closest = (1.0f64, 1.0f64);
    for step in 0..=100 {
        let t = step as f64 / 100.0;
        let far =
            impostor.iter().filter(|s| **s >= t).count() as f64 / impostor.len().max(1) as f64;
        let frr = genuine.iter().filter(|s| **s < t).count() as f64 / genuine.len().max(1) as f64;
        if (far - frr).abs() <= best + 1e-12 {
            closest = (far, frr);
        }
    }
    (closest.0 + closest.1) / 2.0
}

fn quantile(xs: &[f64], p: f64) -> f64 {
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    percentile(&sorted, p)
}

/// The documents one calibration covers, with the passages cut from them.
struct Corpus {
    docs: Vec<DocRecord>,
    /// The work each document belongs to; its own sha when that is not known.
    works: Vec<String>,
    own: Vec<windows::Own>,
}

/// The documents whose passages must not be judged by statistics that include
/// them: the whole work when there are enough works to spare one, so that a
/// passage is not recognized by its characters and setting.
fn left_out(works: &[String], doc: usize) -> Vec<usize> {
    let distinct: std::collections::BTreeSet<&String> = works.iter().collect();
    let same: Vec<usize> = (0..works.len()).filter(|j| works[*j] == works[doc]).collect();
    if distinct.len() >= 3 && works.len() - same.len() >= 5 {
        same
    } else {
        vec![doc]
    }
}

/// The author's passages and other people's at one length, as raw scores.
struct Population {
    words: usize,
    genuine: Vec<Raw>,
    impostor: Vec<Raw>,
    scalar: ScalarStats,
}

fn populations(c: &Corpus, vectors: &Vectors, bg: &Background, rounds: &Rounds) -> Vec<Population> {
    let loo = LeaveOneOut::new(&c.docs, vectors);
    let without: Vec<Vec<usize>> = (0..c.docs.len()).map(|i| left_out(&c.works, i)).collect();
    let full = loo.stats_without(&[]);
    let full_z = score::mean_z(&full, bg);

    let by_length = windows::LENGTHS.map(|words| {
        let own = c.own.iter().filter(|w| w.length == words);
        (words, own.collect::<Vec<&windows::Own>>())
    });
    let enough = || by_length.iter().filter(|(_, own)| own.len() >= MIN_GENUINE);
    // A background without passages is compared whole, and only with passages as
    // long as its documents: next to those, anyone's short text looks foreign.
    let typical = bg.stats.words as usize / bg.stats.docs.max(1);
    let whole_at = nearest(enough().map(|(words, _)| *words), typical.max(1));

    let mut out = Vec::new();
    for (i, (words, own)) in enough().enumerate() {
        let words = *words;
        let genuine = own
            .par_iter()
            .map(|w| {
                let skip = &without[w.doc];
                let whole = loo.stats_without(skip);
                let rest: Vec<&[f32]> = own
                    .iter()
                    .filter(|o| !skip.contains(&o.doc))
                    .map(|o| &o.vector[..])
                    .collect();
                let author_z = score::mean_z(&whole, bg);
                let stats = if rest.len() >= MIN_GENUINE {
                    ScalarStats::of(&rest).over(&whole)
                } else {
                    whole
                };
                score::measure(&w.vector, &stats, &author_z, bg, rounds, None)
            })
            .collect();

        let scalar = ScalarStats::of(&own.iter().map(|w| &w.vector[..]).collect::<Vec<_>>());
        let stats = scalar.over(&full);
        let others = if bg.windows.meta.is_empty() && whole_at != Some(i) {
            Vec::new()
        } else {
            others(bg, words)
        };
        let impostor = others
            .into_par_iter()
            .map(|(v, source)| score::measure(v, &stats, &full_z, bg, rounds, Some(source)))
            .collect();
        out.push(Population {
            words,
            genuine,
            impostor,
            scalar,
        });
    }
    out
}

/// Other people's writing at one length, with the document each piece is from.
fn others(bg: &Background, words: usize) -> Vec<(&[f32], u32)> {
    if bg.windows.meta.is_empty() {
        let rows = bg.impostors.rows();
        return windows::spread(&vec![1; rows], IMPOSTOR_SAMPLE)
            .iter()
            .enumerate()
            .filter(|(_, take)| **take > 0)
            .filter_map(|(r, _)| Some((bg.impostors.row(r)?, bg.source(r))))
            .collect();
    }
    let meta = bg.windows.meta.iter().enumerate();
    meta.filter(|(_, m)| m.length as usize == words)
        .filter_map(|(i, m)| Some((bg.windows.vectors.row(i)?, m.source)))
        .collect()
}

/// Of `lengths`, the one nearest to `words` on a log scale.
fn nearest(lengths: impl Iterator<Item = usize>, words: usize) -> Option<usize> {
    let distance = |w: usize| (w as f64 / words as f64).ln().abs();
    lengths
        .enumerate()
        .min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)))
        .map(|(i, _)| i)
}

fn calibrate(pops: &[Population], seed: u64) -> Calibration {
    let mut cal = Calibration::unusable(seed, Vec::new());
    let tested = |p: &Population| p.impostor.len() >= MIN_IMPOSTOR;
    let fitted: Vec<(&Population, Fusion)> = pops
        .iter()
        .filter(|p| tested(p))
        .filter_map(|p| Some((p, Fusion::fit(&p.genuine, &p.impostor)?)))
        .collect();
    // Where a length's fit comes from. Only an untested length borrows: one that
    // was tested and failed would pass strangers under anyone's fit.
    let source = |p: &Population| {
        let i = nearest(fitted.iter().map(|(f, _)| f.words), p.words)?;
        (!tested(p) || fitted[i].0.words == p.words).then_some(fitted[i])
    };
    let logits = |f: &Fusion, xs: &[Raw]| xs.iter().map(|r| f.logit(r)).collect::<Vec<f64>>();

    for p in pops {
        let source = source(p);
        if tested(p) && source.is_none() {
            cal.notes.push(format!(
                "no score for drafts of about {} words: other people's passages of that \
                 length are as close to this profile as the author's own",
                p.words
            ));
        }
        let devs: Vec<f64> = p.genuine.iter().map(|r| r.deviation).collect();
        cal.by_length.push(LengthFit {
            words: p.words,
            fitted_at: source.map_or(0, |(from, _)| from.words),
            fusion: source.map(|(_, f)| f),
            pass: source.map_or(0.0, |(_, f)| quantile(&logits(&f, &p.genuine), 0.25)),
            far5: source.map_or(0.0, |(from, f)| quantile(&logits(&f, &from.impostor), 0.95)),
            deviation_mean: devs.iter().sum::<f64>() / devs.len() as f64,
            deviation_p90: quantile(&devs, 0.90),
            scalar: p.scalar.clone(),
        });
    }

    let scored: Vec<(&Population, (&Population, Fusion))> =
        pops.iter().filter_map(|p| Some((p, source(p)?))).collect();
    let Some(middle) = nearest(scored.iter().map(|(p, _)| p.words), SUMMARY_WORDS) else {
        if cal.notes.is_empty() {
            cal.notes.push(format!(
                "too little text to calibrate: a score needs {MIN_GENUINE} passages of one \
                 length by the author and {MIN_IMPOSTOR} by other people (D11)"
            ));
        }
        return cal;
    };
    let (middle, (from, fusion)) = scored[middle];
    let at = middle.words as u64;
    let chance = |xs: &[Raw]| xs.iter().map(|r| sigmoid(fusion.logit(r))).collect::<Vec<f64>>();
    let (g, im) = (chance(&middle.genuine), chance(&from.impostor));
    cal.usable = true;
    cal.n_genuine = g.len();
    cal.n_impostor = im.len();
    cal.auc = auc(&g, &im);
    cal.eer = eer(&g, &im);
    cal.recommended_threshold = cal.pass_mark(at).unwrap_or(0);
    cal.score_at_far5 = cal.far5(at).unwrap_or(0);
    cal.score_at_far1 = (quantile(&im, 0.99) * 100.0).round() as u8;
    let m = g.iter().sum::<f64>() / g.len() as f64;
    cal.genuine_sd = (g.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (g.len() - 1) as f64).sqrt();
    cal.genuine_deviation_p90 = cal.at(at, |f| f.deviation_p90).unwrap_or(0.0);

    if cal.auc >= 0.999 {
        cal.notes.push(
            "the author's writing separates perfectly from the background: the pass mark \
             is reliable but the score has little room to discriminate degree of match"
                .into(),
        );
    }
    if cal.auc < 0.8 {
        cal.notes.push(format!(
            "calibration is weak (AUC {:.2}): this profile does not separate its own \
             writing from other people's reliably, so treat scores as indicative",
            cal.auc
        ));
    }
    cal
}

/// The whole-profile calibration plus one per register (§7.3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationSet {
    #[serde(default)]
    pub input_fingerprint: String,
    pub main: Calibration,
    #[serde(default)]
    pub registers: std::collections::BTreeMap<String, Calibration>,
}

impl CalibrationSet {
    /// The calibration to use for a register, and whether it is the register's
    /// own. A register needs its own genuine population to be calibrated; below
    /// that the parent's mapping is applied to register-conditioned distances,
    /// which is approximate and is reported as such rather than passed off as a
    /// register calibration.
    pub fn for_register(&self, tag: Option<&str>) -> (&Calibration, bool) {
        match tag.and_then(|t| self.registers.get(t)) {
            Some(c) if c.usable => (c, true),
            _ => (&self.main, false),
        }
    }
}

pub fn path(store: &ProfileStore) -> std::path::PathBuf {
    store.dir.join("calibration.json")
}

pub fn save(store: &ProfileStore, set: &CalibrationSet) -> Result<()> {
    let p = path(store);
    crate::error::io(std::fs::write(&p, serde_json::to_string_pretty(set)?), &p)
}

/// Includes corpus metadata, vector contents, profile statistics, and reference data.
pub fn fingerprint(store: &ProfileStore, bg: &Background) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"voice-model-inputs-v3");
    let mut profile: serde_json::Value = serde_json::from_slice(&crate::error::io(
        std::fs::read(store.profile_path()),
        &store.profile_path(),
    )?)?;
    // Importing under a new profile name doesn't change the statistical model.
    if let Some(p) = profile.as_object_mut() {
        p.remove("name");
    }
    h.update(serde_json::to_vec(&profile)?);
    h.update(crate::error::io(
        std::fs::read(store.vectors_path()),
        &store.vectors_path(),
    )?);
    for d in store.manifest.list(&crate::store::manifest::Filter {
        include_short: true,
        ..Default::default()
    })? {
        h.update(store.manifest.meta(&format!("group:{}", d.sha))?.unwrap_or_default());
        h.update(serde_json::to_vec(&(
            d.sha,
            d.tags,
            d.date,
            d.words,
            d.row,
            d.strip_quotes,
            d.keep_code,
        ))?);
    }
    let mut stats = bg.stats.clone();
    // Reinstalling rebuilds the same background under a new date.
    stats.built_at.clear();
    h.update(serde_json::to_vec(&stats)?);
    h.update(serde_json::to_vec(&bg.windows.meta)?);
    for m in [&bg.impostors, &bg.windows.vectors] {
        for row in (0..m.rows()).filter_map(|i| m.row(i)) {
            let bytes: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
            h.update(bytes);
        }
    }
    Ok(format!("{:x}", h.finalize()))
}
pub fn load_fresh(store: &ProfileStore, bg: &Background) -> Result<Option<CalibrationSet>> {
    let set = load(store)?;
    if let Some(s) = &set {
        if s.input_fingerprint != fingerprint(store, bg)? {
            return Err(crate::error::Error::Unsupported(
                "calibration is stale or predates input fingerprints; run --rebuild before scoring"
                    .into(),
            ));
        }
    }
    Ok(set)
}

pub fn load(store: &ProfileStore) -> Result<Option<CalibrationSet>> {
    let p = path(store);
    if !p.exists() {
        return Ok(None);
    }
    let s = crate::error::io(std::fs::read_to_string(&p), &p)?;
    match serde_json::from_str::<CalibrationSet>(&s) {
        Ok(set) => Ok(Some(set)),
        Err(e) => {
            // Registers (§7.3) wrapped the stored calibration in a set. The
            // feature-schema guard in §4 covers vectors, not this file, so a
            // profile written before that change would otherwise fail to load
            // with a JSON error naming a field the user has never heard of.
            // Reading the old shape and wrapping it costs a few lines and
            // avoids sending someone to --rebuild for a format detail.
            match serde_json::from_str::<Calibration>(&s) {
                Ok(main) => Ok(Some(CalibrationSet {
                    main,
                    input_fingerprint: String::new(),
                    registers: Default::default(),
                })),
                Err(_) => Err(e.into()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_is_one_for_perfect_separation() {
        assert!((auc(&[0.9, 0.8, 0.7], &[0.1, 0.2, 0.3]) - 1.0).abs() < 1e-9);
        assert!((auc(&[0.1, 0.2], &[0.8, 0.9]) - 0.0).abs() < 1e-9);
        assert!((auc(&[0.5, 0.5], &[0.5, 0.5]) - 0.5).abs() < 1e-9);
        assert_eq!(auc(&[], &[0.5]), 0.5);
    }

    #[test]
    fn a_whole_work_is_left_out_when_there_are_works_to_spare() {
        let works = |s: &str| s.chars().map(String::from).collect::<Vec<_>>();
        assert_eq!(left_out(&works("aaabbbcc"), 1), [0, 1, 2]);
        assert_eq!(left_out(&works("aaaabbbb"), 1), [1], "only two works");
        assert_eq!(left_out(&works("aaaabcd"), 1), [1], "too little would remain");
    }

    /// `gap` is how much closer the author is than strangers are.
    fn population(words: usize, gap: f64) -> Population {
        let cloud = |n: usize, middle: f64| {
            let at = |i: usize| middle + 0.05 * (i % 5) as f64;
            let raw = |i| Raw {
                delta_cosine: 1.0 - at(i),
                deviation: 1.0 - at(i),
                impostor: at(i),
            };
            (0..n).map(raw).collect::<Vec<Raw>>()
        };
        Population {
            words,
            genuine: cloud(20, 0.3 + gap),
            impostor: cloud(40, 0.3),
            scalar: ScalarStats::of(&[&[0.0; features::N_FEATURES]]),
        }
    }

    /// Strangers' drafts would otherwise pass, whichever length lent the fit.
    #[test]
    fn a_length_where_strangers_are_as_close_as_the_author_gets_no_score() {
        let cal = calibrate(&[population(100, -0.2), population(200, 0.4)], 1);
        let stranger = population(100, 0.0).impostor[0];
        assert!(cal.usable);
        for words in [50, 100, 150] {
            assert_eq!(cal.score(&stranger, words), None, "{words} words");
            assert_eq!(cal.pass_mark(words), None, "{words} words");
        }
        assert!(cal.score(&stranger, 200) < cal.pass_mark(200));
        assert_eq!(cal.recommended_threshold, cal.pass_mark(400).unwrap());
        assert!(cal.notes.iter().any(|n| n.contains("100 words")), "{:?}", cal.notes);

        // The summary never describes a length that has no score.
        let middle = calibrate(&[population(200, 0.4), population(400, -0.2)], 1);
        assert_eq!(Some(middle.recommended_threshold), middle.pass_mark(200));

        let hopeless = calibrate(&[population(100, -0.2)], 1);
        assert!(!hopeless.usable);
        assert!(hopeless.notes[0].contains("no score"), "{:?}", hopeless.notes);
        assert!(calibrate(&[], 1).notes[0].contains("too little text"));
    }

    #[test]
    fn marks_interpolate_between_lengths_and_hold_at_the_ends() {
        let fit = |words, pass| LengthFit {
            words,
            fitted_at: words,
            fusion: Some(Fusion::default()),
            pass,
            far5: 0.0,
            deviation_mean: 0.0,
            deviation_p90: 0.0,
            scalar: ScalarStats {
                mean: vec![pass],
                sd: vec![1.0 + pass],
                p10: vec![0.0],
                p90: vec![9.0],
            },
        };
        let mut cal = Calibration::unusable(1, Vec::new());
        assert_eq!(cal.pass_mark(200), None);
        let mut whole = Stats::zeros(2);
        whole.mean = vec![7.0, 8.0];
        assert_eq!(cal.stats_at(200, &whole).mean, [7.0, 8.0], "nothing to match lengths with");

        cal.by_length = vec![fit(100, 0.0), fit(400, 2.0)];
        assert_eq!(cal.pass_mark(200), None, "an unusable calibration has no pass mark");
        cal.usable = true;
        for (words, mark) in [(0, 50), (50, 50), (100, 50), (200, 73), (400, 88), (9000, 88)] {
            assert_eq!(cal.pass_mark(words), Some(mark), "{words} words");
        }
        let stats = cal.stats_at(200, &whole);
        assert!((stats.mean[0] - 1.0).abs() < 1e-9 && (stats.sd[0] - 2.0).abs() < 1e-9);
        assert_eq!((stats.p90[0], stats.mean[1]), (9.0, 8.0));
    }

    #[test]
    fn eer_is_zero_when_perfectly_separated() {
        assert!(eer(&[0.9, 0.95], &[0.05, 0.1]) < 1e-6);
    }
}

/// Recalibrates from what is currently archived, and stores the result. Runs on
/// every ingest (§13.4).
pub fn recalibrate(
    store: &ProfileStore,
    filter: &crate::store::manifest::Filter,
    background: &Background,
    seed: u64,
) -> Result<CalibrationSet> {
    let vectors = Vectors::load(
        &store.vectors_path(),
        features::schema_version(),
        features::N_FEATURES,
    )?;
    let mut docs = store.manifest.list(filter)?;
    docs.retain(|d| d.row >= 0 && vectors.row(d.row as usize).is_some());

    let tags: std::collections::BTreeSet<&String> = docs.iter().flat_map(|d| &d.tags).collect();
    let mut sets: Vec<(Option<&String>, Vec<DocRecord>)> = vec![(None, docs.clone())];
    for tag in tags {
        let subset: Vec<DocRecord> = docs.iter().filter(|d| d.tags.contains(tag)).cloned().collect();
        if subset.len() >= crate::profile::REGISTER_MIN_DOCS {
            sets.push((Some(tag), subset));
        }
    }

    // Shared by every calibration here and by scoring under the same seed, so
    // that a draft meets the draws its pass mark was set with.
    let rounds = Rounds::new(background, seed);
    let tagger = crate::tagger::embedded();
    let mut main = None;
    let mut registers = std::collections::BTreeMap::new();
    for (tag, docs) in sets {
        let words: u64 = docs.iter().map(|d| d.words).sum();
        let (min_docs, min_words) = if tag.is_some() { REGISTER_FLOOR } else { FLOOR };
        let too_small = (docs.len() < min_docs || words < min_words).then(|| {
            format!(
                "{} documents and {words} words; a score needs at least {min_docs} documents \
                 and {min_words} words (D11)",
                docs.len()
            )
        });
        let mut works = Vec::new();
        for d in &docs {
            let group = store.manifest.meta(&format!("group:{}", d.sha))?;
            works.push(group.filter(|g| !g.trim().is_empty()).unwrap_or(d.sha.clone()));
        }
        let own = windows::cut(store, &docs, &vectors, &tagger)?;
        let corpus = Corpus { docs, works, own };
        let mut cal = calibrate(&populations(&corpus, &vectors, background, &rounds), seed);
        if let Some(note) = too_small {
            cal.usable = false;
            cal.notes = vec![note];
        }
        match tag {
            Some(t) => {
                registers.insert(t.clone(), cal);
            }
            None => main = Some(cal),
        }
    }

    let set = CalibrationSet {
        main: main.unwrap_or_else(|| Calibration::unusable(seed, Vec::new())),
        registers,
        input_fingerprint: fingerprint(store, background)?,
    };
    save(store, &set)?;
    Ok(set)
}
