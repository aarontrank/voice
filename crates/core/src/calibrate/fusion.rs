//! Combining the three scorers into one calibrated number (§8.4).

use super::Raw;
use serde::{Deserialize, Serialize};

/// Which way each of [delta_cosine, deviation, impostor] moves as a text gets
/// closer to the author.
const CLOSER: [f64; 3] = [-1.0, -1.0, 1.0];
/// Least spread credited to each, so that a near-constant population does not
/// turn a small difference into a large one.
const MIN_SCALE: [f64; 3] = [0.02, 0.05, 0.04];
const RIDGE: f64 = 1e-3;
/// How often the author's passages must rank closer than strangers' for a fit to
/// mean anything.
const MIN_AUC: f64 = 0.6;

/// An equal-weight average of the three scorers, then a two-parameter logistic.
///
/// The three are strongly correlated. A free fit over all of them gives some a
/// weight of the wrong sign, and the score then rises as a draft moves away from
/// the author. Here a draft that is closer on any one scorer never scores lower.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Fusion {
    center: [f64; 3],
    scale: [f64; 3],
    slope: f64,
    bias: f64,
}

fn mean_var(xs: &[Raw], i: usize) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().map(|r| r.as_array()[i]).sum::<f64>() / n;
    let var = xs.iter().map(|r| (r.as_array()[i] - mean).powi(2)).sum::<f64>() / n;
    (mean, var)
}

impl Fusion {
    /// `None` when the author is hardly closer to their own profile than strangers
    /// are. Nearly every draft would then score the pass mark, and so pass. Both
    /// populations must be non-empty.
    pub fn fit(genuine: &[Raw], impostor: &[Raw]) -> Option<Fusion> {
        let mut f = Fusion::default();
        for (i, least) in MIN_SCALE.iter().enumerate() {
            let (mg, vg) = mean_var(genuine, i);
            let (mi, vi) = mean_var(impostor, i);
            f.center[i] = (mg + mi) / 2.0;
            f.scale[i] = ((vg + vi) / 2.0).sqrt().max(*least);
        }
        let closeness = |xs: &[Raw]| xs.iter().map(|r| f.closeness(r)).collect::<Vec<f64>>();
        let (own, others) = (closeness(genuine), closeness(impostor));
        (f.slope, f.bias) = platt(&own, &others);
        (f.slope > 0.0 && super::auc(&own, &others) >= MIN_AUC).then_some(f)
    }

    fn closeness(&self, raw: &Raw) -> f64 {
        let x = raw.as_array();
        (0..3)
            .map(|i| CLOSER[i] * (x[i] - self.center[i]) / self.scale[i])
            .sum::<f64>()
            / 3.0
    }

    pub fn logit(&self, raw: &Raw) -> f64 {
        self.slope * self.closeness(raw) + self.bias
    }
}

/// Newton's method on the ridge-penalized logistic loss, both classes carrying
/// the same total weight.
///
/// Platt's targets, rather than 1 and 0, keep the fit finite when the classes
/// separate perfectly. That is routine here, and with hard targets every genuine
/// score would be 100, and so would the pass mark.
fn platt(genuine: &[f64], impostor: &[f64]) -> (f64, f64) {
    let (n1, n0) = (genuine.len() as f64, impostor.len() as f64);
    let target = [(n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0)];
    let weight = [(n1 + n0) / (2.0 * n1), (n1 + n0) / (2.0 * n0)];
    let points: Vec<(f64, f64, f64)> = genuine
        .iter()
        .map(|x| (*x, target[0], weight[0]))
        .chain(impostor.iter().map(|x| (*x, target[1], weight[1])))
        .collect();
    let loss = |a: f64, b: f64| {
        let data: f64 = points
            .iter()
            .map(|(x, t, w)| {
                let z = a * x + b;
                w * (z.max(0.0) + (-z.abs()).exp().ln_1p() - t * z)
            })
            .sum();
        data + RIDGE / 2.0 * a * a
    };

    let (mut a, mut b) = (0.0, 0.0);
    for _ in 0..100 {
        let (mut ga, mut gb, mut haa, mut hab, mut hbb) = (RIDGE * a, 0.0, RIDGE, 0.0, 0.0);
        for (x, t, w) in &points {
            let p = super::sigmoid(a * x + b);
            let (e, r) = (w * (p - t), w * p * (1.0 - p));
            ga += e * x;
            gb += e;
            haa += r * x * x;
            hab += r * x;
            hbb += r;
        }
        let det = haa * hbb - hab * hab;
        if det <= 1e-12 {
            break;
        }
        let (da, db) = ((hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det);
        // A full step can overshoot on separable data.
        let (now, mut step) = (loss(a, b), 1.0);
        while step > 1e-6 && loss(a - step * da, b - step * db) > now {
            step /= 2.0;
        }
        a -= step * da;
        b -= step * db;
        if (step * da).abs() + (step * db).abs() < 1e-9 {
            break;
        }
    }
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    fn raw(x: [f64; 3]) -> Raw {
        Raw {
            delta_cosine: x[0],
            deviation: x[1],
            impostor: x[2],
        }
    }

    /// Points around `middle` whose three values move together, as the real
    /// scorers do.
    fn cloud(middle: [f64; 3], spread: f64, n: usize, seed: u64) -> Vec<Raw> {
        let mut r = SplitMix64::new(seed);
        let mut unit = move || r.below(1000) as f64 / 500.0 - 1.0;
        (0..n)
            .map(|_| {
                let shared = unit();
                raw(std::array::from_fn(|i| {
                    middle[i] + spread * (shared + 0.1 * unit()) * [1.0, 1.0, -1.0][i]
                }))
            })
            .collect()
    }

    #[test]
    fn closer_on_any_scorer_never_lowers_the_score() {
        let mut fitted = 0;
        for seed in 0..50 {
            let genuine = cloud([0.8, 1.0, 0.4], 0.3, 12, seed);
            let impostor = cloud([0.9, 1.1, 0.3], 0.3, 40, seed + 1000);
            let Some(f) = Fusion::fit(&genuine, &impostor) else {
                continue;
            };
            fitted += 1;
            let at = [0.85, 1.05, 0.35];
            for i in 0..3 {
                let mut closer = at;
                closer[i] += CLOSER[i] * 0.1;
                assert!(f.logit(&raw(closer)) >= f.logit(&raw(at)), "seed {seed}, scorer {i}");
            }
        }
        assert!(fitted > 25, "only {fitted} of 50 fitted");
    }

    #[test]
    fn perfect_separation_keeps_probabilities_short_of_certain() {
        let (near, far) = (cloud([0.1, 0.5, 0.9], 0.01, 20, 1), cloud([1.0, 3.0, 0.0], 0.01, 100, 2));
        let f = Fusion::fit(&near, &far).unwrap();
        let p = |x| crate::calibrate::sigmoid(f.logit(&raw(x)));
        assert!((0.9..0.99).contains(&p([0.1, 0.5, 0.9])), "{}", p([0.1, 0.5, 0.9]));
        assert!(p([1.0, 3.0, 0.0]) < 0.05, "{}", p([1.0, 3.0, 0.0]));
    }

    #[test]
    fn an_author_no_closer_than_strangers_cannot_be_fitted() {
        let (near, far) = (cloud([0.1, 0.5, 0.9], 0.1, 50, 2), cloud([1.0, 3.0, 0.0], 0.1, 20, 1));
        assert_eq!(Fusion::fit(&far, &near), None);
        assert_eq!(Fusion::fit(&[raw([0.5; 3]); 8], &[raw([0.5; 3]); 30]), None);
        // A hair closer is not enough: scores are whole points, and nearly every
        // draft would round to the pass mark.
        let (a, b) = (cloud([0.49, 0.99, 0.51], 0.3, 40, 3), cloud([0.5, 1.0, 0.5], 0.3, 40, 3));
        assert_eq!(Fusion::fit(&a, &b), None);
    }
}
