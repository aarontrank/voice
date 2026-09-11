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
use crate::score;
use crate::store::manifest::DocRecord;
use crate::store::vectors::Vectors;
use crate::store::ProfileStore;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Impostors sampled from the background pool per calibration run.
const IMPOSTOR_SAMPLE: usize = 300;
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

    /// Statistics over every document except `skip`. Matches `Profile::build`'s
    /// weighting exactly, or the genuine distribution would be calibrated
    /// against a differently-computed profile than the one used at scoring time.
    pub fn stats_excluding(&self, skip: Option<usize>) -> Stats {
        let cols = features::N_FEATURES;
        let mut out = Stats::zeros(cols);
        let (mut w_i, mut row_i) = (0.0f64, None);
        if let Some(i) = skip {
            w_i = self.weights.get(i).copied().unwrap_or(0.0);
            row_i = self.row(i);
        }
        let n = if skip.is_some() {
            self.rows.len().saturating_sub(1)
        } else {
            self.rows.len()
        };
        let sw = self.sum_w - w_i;
        if n == 0 || sw <= 0.0 {
            return out;
        }
        for c in 0..cols {
            let x_i = row_i.and_then(|r| r.get(c)).copied().unwrap_or(0.0) as f64;
            let s1 = self.sum_wx[c] - w_i * x_i;
            let s2 = self.sum_wx2[c] - w_i * x_i * x_i;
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
    /// Platt coefficients over [delta_cosine, deviation, impostor].
    pub weights: [f64; 3],
    pub bias: f64,
    pub auc: f64,
    pub eer: f64,
    pub score_at_far5: u8,
    pub score_at_far1: u8,
    /// D10: the bar a candidate must clear, derived from the author's own weaker
    /// documents rather than picked as a constant.
    pub recommended_threshold: u8,
    /// LOO posteriors, kept so `--verify` can size its tolerance against how
    /// much this profile legitimately moves (§10.2).
    pub genuine_scores: Vec<f64>,
    pub genuine_sd: f64,
    /// Weighted deviation of the author's own documents against their own
    /// profile. §10.2 uses this to tell an agent when it has closed the gap as
    /// far as the author's own writing does, and should stop editing.
    pub genuine_deviation_mean: f64,
    pub genuine_deviation_p90: f64,
    /// False when the fit had too little to work with; the CLI refuses to print
    /// a score rather than printing an uncalibrated one.
    pub usable: bool,
    pub notes: Vec<String>,
    /// Per-profile family weights (D7), fitted when the corpus is large enough
    /// to support it. `None` means the fixed defaults are in use.
    #[serde(default)]
    pub family_weights: Option<[f64; 9]>,
}

/// D7's floor. Fitting nine weights against a handful of leave-one-out points
/// finds noise, so below this the defaults stand.
pub const WEIGHT_FIT_MIN_DOCS: usize = 20;

/// Fitted weights are averaged with the defaults rather than used raw. The
/// measured gain is real but modest (+0.037 AUC across six authors), and
/// shrinkage keeps a profile that fits badly from ending up worse than one that
/// never fitted at all.
const SHRINKAGE: f64 = 0.5;

impl Calibration {
    pub fn posterior(&self, raw: &Raw) -> f64 {
        let x = raw.as_array();
        let mut z = self.bias;
        for i in 0..3 {
            z += self.weights[i] * x[i];
        }
        1.0 / (1.0 + (-z).exp())
    }

    pub fn score(&self, raw: &Raw) -> u8 {
        (self.posterior(raw) * 100.0).round().clamp(0.0, 100.0) as u8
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

/// Ridge-regularized IRLS with Platt's target correction.
///
/// Two guards against the same failure. When the classes are perfectly
/// separated — which happens routinely here, because a distinctive author is
/// genuinely unlike a random background writer — the unpenalized likelihood
/// pushes the weights to infinity and every posterior collapses to exactly 0 or
/// 1. The consequences are not cosmetic: D10's pass mark is the 25th percentile
/// of genuine scores, so it saturates at 100 and *every* real draft fails, while
/// the score itself stops carrying any information about degree of match.
///
/// Platt's fix is to regress toward `(N+ + 1)/(N+ + 2)` and `1/(N- + 2)` rather
/// than hard 1 and 0, which keeps the fit finite and the probabilities honest
/// about how much evidence actually stands behind them.
fn fit_logistic(x: &[[f64; 3]], y: &[f64], ridge: f64) -> ([f64; 3], f64) {
    let n = x.len();
    let mut w = [0.0f64; 3];
    let mut b = 0.0f64;
    if n == 0 {
        return (w, b);
    }

    let n_pos = y.iter().filter(|v| **v > 0.5).count() as f64;
    let n_neg = y.len() as f64 - n_pos;
    let t_pos = (n_pos + 1.0) / (n_pos + 2.0);
    let t_neg = 1.0 / (n_neg + 2.0);
    let y: Vec<f64> = y
        .iter()
        .map(|v| if *v > 0.5 { t_pos } else { t_neg })
        .collect();
    let y = &y[..];

    for _ in 0..50 {
        // Gradient and Hessian of the penalized log-likelihood.
        let mut grad = [0.0f64; 4];
        let mut hess = [[0.0f64; 4]; 4];
        for (xi, yi) in x.iter().zip(y.iter()) {
            let mut z = b;
            for j in 0..3 {
                z += w[j] * xi[j];
            }
            let p = 1.0 / (1.0 + (-z).exp());
            let r = p * (1.0 - p);
            let e = *yi - p;
            let feats = [xi[0], xi[1], xi[2], 1.0];
            for a in 0..4 {
                grad[a] += e * feats[a];
                for c in 0..4 {
                    hess[a][c] -= r * feats[a] * feats[c];
                }
            }
        }
        for a in 0..3 {
            grad[a] -= ridge * w[a];
            hess[a][a] -= ridge;
        }

        // Solve hess * step = -grad by Gauss-Jordan with partial pivoting.
        let mut m = [[0.0f64; 5]; 4];
        for a in 0..4 {
            for c in 0..4 {
                m[a][c] = -hess[a][c];
            }
            m[a][4] = grad[a];
        }
        let mut ok = true;
        for col in 0..4 {
            let mut piv = col;
            for r in col + 1..4 {
                if m[r][col].abs() > m[piv][col].abs() {
                    piv = r;
                }
            }
            if m[piv][col].abs() < 1e-12 {
                ok = false;
                break;
            }
            m.swap(col, piv);
            let d = m[col][col];
            for c in col..5 {
                m[col][c] /= d;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let f = m[r][col];
                if f == 0.0 {
                    continue;
                }
                for c in col..5 {
                    m[r][c] -= f * m[col][c];
                }
            }
        }
        if !ok {
            break;
        }
        let step = [m[0][4], m[1][4], m[2][4], m[3][4]];
        let mut delta = 0.0f64;
        for a in 0..3 {
            w[a] += step[a];
            delta += step[a].abs();
        }
        b += step[3];
        delta += step[3].abs();
        if !delta.is_finite() {
            return ([0.0; 3], 0.0);
        }
        if delta < 1e-8 {
            break;
        }
    }
    (w, b)
}

/// Coordinate ascent on the family weights, maximizing separation between the
/// author's own documents and the impostor pool.
///
/// Validated in `tools/validate` against six authors on held-out books: worth
/// +0.037 AUC on average, and up to +0.095 for the authors whose voice lives in
/// an unusual place. What identifies one writer genuinely is not what identifies
/// another — the earlier assumption that one weighting suits everyone was
/// convenient rather than true.
fn fit_family_weights(pos: &[Vec<f64>], neg: &[Vec<f64>], defaults: &[f64; 9]) -> [f64; 9] {
    let combine = |f: &Vec<f64>, w: &[f64; 9]| -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..9 {
            num += f.get(i).copied().unwrap_or(0.0) * w[i];
            den += w[i];
        }
        if den > 0.0 {
            num / den
        } else {
            0.0
        }
    };
    let separation = |w: &[f64; 9]| -> f64 {
        let p: Vec<f64> = pos.iter().map(|f| -combine(f, w)).collect();
        let n: Vec<f64> = neg.iter().map(|f| -combine(f, w)).collect();
        auc(&p, &n)
    };

    let mut w = *defaults;
    let mut best = separation(&w);
    for _ in 0..6 {
        let mut improved = false;
        for i in 0..9 {
            for mult in [0.5f64, 0.75, 1.5, 2.0] {
                let mut cand = w;
                cand[i] = (w[i] * mult).clamp(0.005, 0.6);
                let total: f64 = cand.iter().sum();
                for x in cand.iter_mut() {
                    *x /= total;
                }
                let s = separation(&cand);
                if s > best + 1e-6 {
                    best = s;
                    w = cand;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }

    let mut out = [0.0f64; 9];
    for i in 0..9 {
        out[i] = SHRINKAGE * w[i] + (1.0 - SHRINKAGE) * defaults[i];
    }
    let total: f64 = out.iter().sum();
    for x in out.iter_mut() {
        *x /= total;
    }
    out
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

fn percentile(sorted: &[f64], p: f64) -> f64 {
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

fn score_at_far(genuine: &[f64], impostor: &[f64], far: f64) -> u8 {
    let _ = genuine;
    let mut sorted = impostor.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let v = percentile(&sorted, 1.0 - far);
    (v * 100.0).round().clamp(0.0, 100.0) as u8
}

pub struct CalibrationInput<'a> {
    pub docs: &'a [DocRecord],
    pub vectors: &'a Vectors,
    pub background: &'a Background,
    pub seed: u64,
}

/// Builds the calibration. Runs on every ingest (§13.4).
pub fn calibrate(input: &CalibrationInput<'_>) -> Calibration {
    let cols = features::N_FEATURES;
    let loo = LeaveOneOut::new(input.docs, input.vectors);
    let mut notes = Vec::new();

    // Impostor pool, background-z-scored once and reused across every round of
    // every document.
    let pool_rows = input.background.impostors.rows().min(IMPOSTOR_SAMPLE);
    let mut pool = Vec::with_capacity(pool_rows * cols);
    for r in 0..pool_rows {
        if let Some(v) = input.background.impostors.row(r) {
            pool.extend(score::z_vector(v, input.background));
        }
    }

    let full = loo.stats_excluding(None);
    let author_z_full = score::z_vector(
        &full.mean.iter().map(|m| *m as f32).collect::<Vec<f32>>(),
        input.background,
    );

    // Both populations parallelize cleanly: every point is independent and its
    // RNG seed is derived from its index, so results do not depend on how the
    // work is scheduled (§14). Scorer C dominates the cost here -- roughly a
    // billion float operations for a few hundred points -- so this is the
    // difference between calibration being a background detail and a wait.
    let genuine_pairs: Vec<(Raw, Vec<f64>)> = (0..loo.len())
        .into_par_iter()
        .filter_map(|i| {
            let v = loo.row(i)?;
            let stats = loo.stats_excluding(Some(i));
            let d = score::distances(v, &stats, input.background, 0, 0);
            let author_z = score::z_vector(
                &stats.mean.iter().map(|m| *m as f32).collect::<Vec<f32>>(),
                input.background,
            );
            let cand_z = score::z_vector(v, input.background);
            let imp = score::impostor_score(
                &cand_z,
                &author_z,
                &pool,
                pool_rows,
                cols,
                input.seed ^ (i as u64),
            );
            Some((
                Raw {
                    delta_cosine: d.delta_cosine,
                    deviation: d.deviation,
                    impostor: imp,
                },
                score::family_vector(&d),
            ))
        })
        .collect();

    let impostor_pairs: Vec<(Raw, Vec<f64>)> = (0..pool_rows)
        .into_par_iter()
        .filter_map(|r| {
            let v = input.background.impostors.row(r)?;
            let d = score::distances(v, &full, input.background, 0, 0);
            let cand_z = &pool[r * cols..(r + 1) * cols];
            let imp = score::impostor_score(
                cand_z,
                &author_z_full,
                &pool,
                pool_rows,
                cols,
                input.seed ^ 0xDEAD_BEEF ^ (r as u64),
            );
            Some((
                Raw {
                    delta_cosine: d.delta_cosine,
                    deviation: d.deviation,
                    impostor: imp,
                },
                score::family_vector(&d),
            ))
        })
        .collect();

    let (genuine_raw, genuine_fams): (Vec<Raw>, Vec<Vec<f64>>) = genuine_pairs.into_iter().unzip();
    let (impostor_raw, impostor_fams): (Vec<Raw>, Vec<Vec<f64>>) =
        impostor_pairs.into_iter().unzip();

    let mut xs: Vec<[f64; 3]> = Vec::with_capacity(genuine_raw.len() + impostor_raw.len());
    let mut ys: Vec<f64> = Vec::with_capacity(xs.capacity());
    for r in &genuine_raw {
        xs.push(r.as_array());
        ys.push(1.0);
    }
    for r in &impostor_raw {
        xs.push(r.as_array());
        ys.push(0.0);
    }

    let n_genuine = genuine_raw.len();
    let n_impostor = impostor_raw.len();
    let usable = n_genuine >= 8 && n_impostor >= 30;
    if n_genuine < 8 {
        notes.push(format!(
            "only {n_genuine} genuine points: a logistic fit over 4 parameters needs more, \
             so no score is defined (D11)"
        ));
    }
    if n_impostor < 30 {
        notes.push(format!("only {n_impostor} impostor points available"));
    }

    let (weights, bias) = if usable {
        fit_logistic(&xs, &ys, 1e-3)
    } else {
        ([0.0; 3], 0.0)
    };

    let mut cal = Calibration {
        schema_version: features::schema_version(),
        built_at: crate::date::today(),
        n_genuine,
        n_impostor,
        seed: input.seed,
        weights,
        bias,
        auc: 0.5,
        eer: 0.5,
        score_at_far5: 0,
        score_at_far1: 0,
        recommended_threshold: 0,
        family_weights: None,
        genuine_scores: Vec::new(),
        genuine_sd: 0.0,
        genuine_deviation_mean: 0.0,
        genuine_deviation_p90: 0.0,
        usable,
        notes,
    };

    // D7: fit family weights when there is enough evidence to support nine of
    // them, then shrink toward the defaults.
    if usable && n_genuine >= WEIGHT_FIT_MIN_DOCS {
        cal.family_weights = Some(fit_family_weights(
            &genuine_fams,
            &impostor_fams,
            &score::default_family_weights(),
        ));
    }

    if usable {
        let g: Vec<f64> = genuine_raw.iter().map(|r| cal.posterior(r)).collect();
        let im: Vec<f64> = impostor_raw.iter().map(|r| cal.posterior(r)).collect();
        cal.auc = auc(&g, &im);
        cal.eer = eer(&g, &im);
        cal.score_at_far5 = score_at_far(&g, &im, 0.05);
        cal.score_at_far1 = score_at_far(&g, &im, 0.01);

        let mut sorted = g.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // D10: the score the author's own weaker documents reach.
        cal.recommended_threshold = (percentile(&sorted, 0.25) * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8;
        let m = g.iter().sum::<f64>() / g.len().max(1) as f64;
        cal.genuine_sd =
            (g.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (g.len().max(2) - 1) as f64).sqrt();
        cal.genuine_scores = g;

        let mut devs: Vec<f64> = genuine_raw.iter().map(|r| r.deviation).collect();
        devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        cal.genuine_deviation_mean = devs.iter().sum::<f64>() / devs.len().max(1) as f64;
        cal.genuine_deviation_p90 = percentile(&devs, 0.90);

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
    h.update(b"voice-model-inputs-v2");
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
    h.update(serde_json::to_vec(&bg.stats)?);
    for i in 0..bg.impostors.rows() {
        for x in bg.impostors.row(i).unwrap() {
            h.update(x.to_le_bytes());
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
    fn logistic_recovers_a_separable_boundary() {
        // Class 1 sits at low deviation, class 0 at high; the fit should learn a
        // negative weight on deviation.
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..40 {
            let t = i as f64 / 40.0;
            x.push([0.1 * t, 0.2 + 0.3 * t, 0.9 - 0.1 * t]);
            y.push(1.0);
            x.push([0.9 - 0.1 * t, 2.5 + 0.5 * t, 0.1 + 0.1 * t]);
            y.push(0.0);
        }
        let (w, b) = fit_logistic(&x, &y, 1e-3);
        assert!(w.iter().all(|v| v.is_finite()) && b.is_finite());
        let p_close = 1.0 / (1.0 + (-(b + w[0] * 0.05 + w[1] * 0.3 + w[2] * 0.85)).exp());
        let p_far = 1.0 / (1.0 + (-(b + w[0] * 0.85 + w[1] * 2.8 + w[2] * 0.15)).exp());
        assert!(p_close > 0.7, "genuine posterior {p_close}");
        assert!(p_far < 0.3, "impostor posterior {p_far}");
    }

    #[test]
    fn logistic_is_stable_on_degenerate_input() {
        let (w, b) = fit_logistic(&[], &[], 1e-3);
        assert_eq!(w, [0.0; 3]);
        assert_eq!(b, 0.0);
        // All one class: must not diverge to infinity.
        let x = vec![[0.1, 0.2, 0.9]; 20];
        let y = vec![1.0; 20];
        let (w, b) = fit_logistic(&x, &y, 1e-3);
        assert!(w.iter().all(|v| v.is_finite()) && b.is_finite());
    }

    #[test]
    fn eer_is_zero_when_perfectly_separated() {
        assert!(eer(&[0.9, 0.95], &[0.05, 0.1]) < 1e-6);
    }
}

/// Recalibrates from what is currently archived, and stores the result.
///
/// §13.4: this runs on every ingest rather than as an occasional batch step,
/// which is only affordable because `LeaveOneOut` makes an N-document
/// recalibration O(N x features) instead of O(N^2 x features).
pub fn recalibrate(
    store: &ProfileStore,
    filter: &crate::store::manifest::Filter,
    background: &Background,
    seed: u64,
) -> Result<CalibrationSet> {
    let docs = store.manifest.list(filter)?;
    let vectors = Vectors::load(
        &store.vectors_path(),
        features::schema_version(),
        features::N_FEATURES,
    )?;
    let main = calibrate(&CalibrationInput {
        docs: &docs,
        vectors: &vectors,
        background,
        seed,
    });

    // Per-register calibration, where a register has its own genuine population
    // to fit against.
    let mut registers = std::collections::BTreeMap::new();
    let mut tags: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for d in &docs {
        for t in &d.tags {
            tags.insert(t.clone());
        }
    }
    for tag in tags {
        let subset: Vec<_> = docs
            .iter()
            .filter(|d| d.tags.iter().any(|t| *t == tag))
            .cloned()
            .collect();
        if subset.len() < 8 {
            continue;
        }
        let c = calibrate(&CalibrationInput {
            docs: &subset,
            vectors: &vectors,
            background,
            seed: seed ^ crate::tagger::hash::Fnv::new().text(&tag).get(),
        });
        registers.insert(tag, c);
    }

    let set = CalibrationSet {
        main,
        registers,
        input_fingerprint: fingerprint(store, background)?,
    };
    save(store, &set)?;
    Ok(set)
}
