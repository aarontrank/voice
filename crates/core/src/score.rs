//! Scorers A and B (§8.1, §8.2). Raw distances only — the calibrated 0–100
//! posterior needs the leave-one-out and impostor distributions, which land in
//! M4. Emitting a number on a 0–100 scale before then would be exactly the
//! fabricated confidence D11 exists to prevent.

use crate::background::Background;
use crate::doc::Doc;
use crate::features::{self, Family};
use crate::profile::Stats;
use crate::rng::SplitMix64;
use crate::tagger::Tagger;
use serde::Serialize;

/// Family weights for the aggregate deviation (§8.2).
///
/// Fixed for all profiles under D7; M7 measures whether fitting them per person
/// earns its complexity. The ordering reflects what carries voice: rhythm is
/// the most perceptible dimension and the one uncalibrated prose gets wrong
/// first, function words the most reliable under a change of topic.
/// Canonical family order for the fitted-weight vector (D7). Fixed: the array
/// is stored in `calibration.json` and reordering it would silently reinterpret
/// every stored weight.
pub const FAMILY_ORDER: [Family; 9] = [
    Family::Rhythm,
    Family::FunctionWords,
    Family::Punctuation,
    Family::CharGrams,
    Family::Syntax,
    Family::Discourse,
    Family::PosGrams,
    Family::Lexical,
    Family::Structure,
];

pub fn default_family_weights() -> [f64; 9] {
    let mut w = [0.0f64; 9];
    for (i, f) in FAMILY_ORDER.iter().enumerate() {
        w[i] = family_weight(*f);
    }
    w
}

/// Per-family deviations in `FAMILY_ORDER`, for weight fitting.
pub fn family_vector(d: &Distances) -> Vec<f64> {
    FAMILY_ORDER
        .iter()
        .map(|f| {
            d.families
                .iter()
                .find(|x| x.family == f.as_str())
                .map(|x| x.deviation)
                .unwrap_or(0.0)
        })
        .collect()
}

pub fn family_weight(f: Family) -> f64 {
    match f {
        Family::Rhythm => 0.18,
        Family::FunctionWords => 0.16,
        Family::Punctuation => 0.13,
        Family::CharGrams => 0.12,
        Family::Syntax => 0.12,
        Family::Discourse => 0.11,
        Family::PosGrams => 0.08,
        Family::Lexical => 0.08,
        Family::Structure => 0.02,
    }
}

/// Deviations beyond this many author-sigmas are clamped before averaging.
///
/// Without a clamp, one wild feature — often a rate the author simply never
/// exercises — sets the whole family score. The clamp keeps the aggregate a
/// summary of the whole family rather than a report on its worst member; the
/// unclamped value is still shown in the deviation table.
const CLAMP: f64 = 6.0;

#[derive(Debug, Clone, Serialize)]
pub struct FeatureDeviation {
    pub feature: String,
    pub family: String,
    pub unit: &'static str,
    pub yours: f64,
    pub author_mean: f64,
    pub author_range: [f64; 2],
    /// Deviation in units of the author's own variation on this feature.
    pub z: f64,
    pub direction: &'static str,
    /// A concrete instruction, filled in by `advice` once the document length is
    /// known — the magnitude is only actionable expressed as a count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FamilyScore {
    pub family: String,
    pub deviation: f64,
    pub weight: f64,
    pub features: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Distances {
    /// Burrows's Delta: mean absolute difference of background-z-scored rates.
    pub delta: f64,
    /// Cosine distance on the same z-vectors; steadier than Delta on short text.
    pub delta_cosine: f64,
    /// Weighted mean of per-family author-relative deviation.
    pub deviation: f64,
    pub families: Vec<FamilyScore>,
    pub top_deviations: Vec<FeatureDeviation>,
    pub words: u64,
    pub background_is_bootstrap: bool,
}

/// Scorer A. Both sides are expressed in background sigmas before comparison,
/// which is what makes the distance topic-robust: it asks how unusual the
/// author and the candidate each are *relative to writing in general*, not how
/// close their raw rates happen to be.
fn burrows_delta(candidate: &[f32], stats: &Stats, bg: &Background) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;

    for (i, col) in features::registry().iter().enumerate() {
        if !matches!(col.family, Family::FunctionWords | Family::CharGrams) {
            continue;
        }
        let Some(mean) = stats.mean.get(i) else {
            continue;
        };
        let zx = bg.z(i, candidate.get(i).copied().unwrap_or(0.0)) as f64;
        let za = bg.z(i, *mean as f32) as f64;
        sum += (zx - za).abs();
        n += 1;
        dot += zx * za;
        na += zx * zx;
        nb += za * za;
    }

    let delta = if n == 0 { 0.0 } else { sum / n as f64 };
    let cosine = if na > 0.0 && nb > 0.0 {
        1.0 - dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (delta, cosine)
}

/// Scorer B. Each feature is measured in units of the *author's own* variation,
/// which is the only denominator that makes "far from the mean" mean anything:
/// an author who varies wildly should not be flagged for varying.
pub fn distances(
    candidate: &[f32],
    stats: &Stats,
    bg: &Background,
    words: u64,
    top_n: usize,
) -> Distances {
    distances_weighted(candidate, stats, bg, words, top_n, None)
}

/// `weights` overrides the fixed family weights with a per-profile fit (D7).
pub fn distances_weighted(
    candidate: &[f32],
    stats: &Stats,
    bg: &Background,
    words: u64,
    top_n: usize,
    weights: Option<&[f64; 9]>,
) -> Distances {
    let weight_of = |f: Family| -> f64 {
        match weights {
            Some(w) => FAMILY_ORDER
                .iter()
                .position(|x| *x == f)
                .and_then(|i| w.get(i).copied())
                .unwrap_or_else(|| family_weight(f)),
            None => family_weight(f),
        }
    };
    let (delta, delta_cosine) = burrows_delta(candidate, stats, bg);

    let mut per_family: std::collections::BTreeMap<&'static str, (f64, usize, f64)> =
        std::collections::BTreeMap::new();
    let mut deviations: Vec<FeatureDeviation> = Vec::new();

    for (i, col) in features::registry().iter().enumerate() {
        let (Some(mean), Some(sd)) = (stats.mean.get(i), stats.sd.get(i)) else {
            continue;
        };
        let (mean, sd) = (*mean, *sd);
        let x = candidate.get(i).copied().unwrap_or(0.0) as f64;
        // Floor the denominator against how much this feature varies *among
        // writers generally*, not just how much this author varies.
        //
        // An author who never once uses the passive voice has mean 0 and sd 0 on
        // that feature. Dividing by their own spread then divides by epsilon,
        // and a perfectly ordinary passive rate reports as tens of millions of
        // sigmas -- a meaningless number that also crowds every real finding out
        // of the deviation table. The background sd is the natural scale: it
        // says how surprising this rate is for anyone, which is exactly the
        // question when the author's own evidence is a flat zero.
        let bg_sd = bg.stats.sd.get(i).copied().unwrap_or(0.0) as f64;
        let floor = (0.25 * bg_sd).max(mean.abs() * 0.02).max(1e-6);
        let denom = sd.max(floor);
        let t = (x - mean) / denom;

        let e = per_family
            .entry(col.family.as_str())
            .or_insert((0.0, 0, weight_of(col.family)));
        e.0 += t.abs().min(CLAMP);
        e.1 += 1;

        if col.family.is_interpretable() {
            deviations.push(FeatureDeviation {
                feature: col.name.clone(),
                family: col.family.as_str().to_string(),
                unit: col.unit,
                yours: x,
                author_mean: mean,
                author_range: [
                    stats.p10.get(i).copied().unwrap_or(0.0),
                    stats.p90.get(i).copied().unwrap_or(0.0),
                ],
                z: t,
                direction: if t > 0.0 { "above" } else { "below" },
                fix: None,
            });
        }
    }

    let mut families: Vec<FamilyScore> = per_family
        .into_iter()
        .map(|(family, (sum, n, weight))| FamilyScore {
            family: family.to_string(),
            deviation: if n == 0 { 0.0 } else { sum / n as f64 },
            weight,
            features: n,
        })
        .collect();
    families.sort_by(|a, b| {
        b.deviation
            .partial_cmp(&a.deviation)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let total_w: f64 = families.iter().map(|f| f.weight).sum();
    let deviation = if total_w > 0.0 {
        families.iter().map(|f| f.deviation * f.weight).sum::<f64>() / total_w
    } else {
        0.0
    };

    deviations.sort_by(|a, b| {
        b.z.abs()
            .partial_cmp(&a.z.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    deviations.truncate(top_n);

    Distances {
        delta,
        delta_cosine,
        deviation,
        families,
        top_deviations: deviations,
        words,
        background_is_bootstrap: bg.is_bootstrap,
    }
}

pub fn analyze(
    text: &str,
    opts: &crate::normalize::Options,
    stats: &Stats,
    bg: &Background,
    tagger: &Tagger<'_>,
    top_n: usize,
) -> Distances {
    let doc = Doc::from_raw(text, opts, tagger);
    let v = features::extract(&doc, tagger);
    distances(&v, stats, bg, doc.word_count, top_n)
}

/// Background-z-scores a raw vector, so that features on wildly different scales
/// (rates per 1k versus proportions) contribute comparably to a similarity.
pub fn z_vector(v: &[f32], bg: &Background) -> Vec<f32> {
    (0..features::N_FEATURES)
        .map(|i| bg.z(i, v.get(i).copied().unwrap_or(0.0)))
        .collect()
}

fn cosine_on(a: &[f32], b: &[f32], subset: &[usize]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for &i in subset {
        let x = a.get(i).copied().unwrap_or(0.0) as f64;
        let y = b.get(i).copied().unwrap_or(0.0) as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

pub const IMPOSTOR_ROUNDS: usize = 250;
pub const IMPOSTORS_PER_ROUND: usize = 25;
const SUBSET_FRACTION: f64 = 0.4;

/// Scorer C (§8.3): the fraction of rounds in which the candidate is closer to
/// the author than to every one of a random handful of other writers.
///
/// The feature subset is resampled every round, which is what makes this the
/// primary Goodhart defense (§10.3): there is no fixed target to optimize
/// against. It also answers a more useful question than an abstract distance —
/// "is this more like them than like 25 random other people?" — and produces a
/// number already on 0..1.
pub fn impostor_score(
    cand_z: &[f32],
    author_z: &[f32],
    impostors_z: &[f32],
    n_impostors: usize,
    cols: usize,
    seed: u64,
) -> f64 {
    if n_impostors == 0 {
        return 0.5;
    }
    let mut rng = SplitMix64::new(seed);
    let k = ((cols as f64) * SUBSET_FRACTION) as usize;
    let mut subset = Vec::with_capacity(k);
    let mut picks = Vec::with_capacity(IMPOSTORS_PER_ROUND.min(n_impostors));
    let mut wins = 0usize;

    for _ in 0..IMPOSTOR_ROUNDS {
        rng.sample(cols, &mut subset);
        rng.sample(n_impostors, &mut picks);
        let mine = cosine_on(cand_z, author_z, &subset);
        let best_other = picks
            .iter()
            .map(|&j| {
                let row = &impostors_z[j * cols..(j + 1) * cols];
                cosine_on(cand_z, row, &subset)
            })
            .fold(f64::NEG_INFINITY, f64::max);
        if mine > best_other {
            wins += 1;
        }
    }
    wins as f64 / IMPOSTOR_ROUNDS as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one() {
        let total: f64 = [
            Family::Lexical,
            Family::Rhythm,
            Family::Punctuation,
            Family::Structure,
            Family::Syntax,
            Family::Discourse,
            Family::FunctionWords,
            Family::CharGrams,
            Family::PosGrams,
        ]
        .iter()
        .map(|f| family_weight(*f))
        .sum();
        assert!((total - 1.0).abs() < 1e-9, "weights sum to {total}");
    }
}

use crate::calibrate::{Calibration, Raw};

pub const DEFAULT_CHUNK_WORDS: usize = 400;

#[derive(Debug, Clone, Serialize)]
pub struct ChunkScore {
    pub start_word: u64,
    pub end_word: u64,
    pub words: u64,
    pub score: u8,
    pub excerpt: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Scored {
    /// Unpenalized stylistic match, used for author comparisons and verification.
    pub style_score: Option<u8>,
    pub copy_penalty: Option<u8>,
    /// Bootstrap interval of mean passage scores, not of the document score.
    pub passage_mean_ci95: Option<[u8; 2]>,
    pub register_selection: Option<String>,
    pub score: Option<u8>,
    pub ci95: Option<[u8; 2]>,
    pub confidence: &'static str,
    pub threshold: Option<u8>,
    pub passed: Option<bool>,
    pub raw: RawOut,
    pub distances: Distances,
    pub chunks: Vec<ChunkScore>,
    /// Set when a passing score is also comfortably matched by the impostor
    /// pool: the text is unremarkable rather than characteristic (§8.6).
    pub generic_prose: bool,
    /// The three to five edits worth making first (§9).
    pub next_actions: Vec<String>,
    /// §10.2: when to stop editing.
    pub loop_advice: String,
    /// Which register the candidate was judged against (§7.3), and whether that
    /// register had its own calibration or borrowed the profile's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub register_used: Option<String>,
    pub register_calibrated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbatim: Option<crate::verbatim::Overlap>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phrases: Option<crate::idiolect::PhraseReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<Verify>,
}

/// D9's replacement for secrecy: rescore with a fresh seed and a different
/// impostor draw. A match that survives resampling is real; one that collapses
/// was fitted to one particular sampling of the metric.
#[derive(Debug, Clone, Serialize)]
pub struct Verify {
    pub measure: &'static str,
    pub threshold_holds: bool,
    pub seed: u64,
    pub score: u8,
    pub gap: i32,
    pub tolerance: u8,
    pub verdict: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct RawOut {
    pub delta: f64,
    pub delta_cosine: f64,
    pub deviation: f64,
    pub impostor: f64,
}

/// §8.5: short inputs are noisy, and a weak calibration makes every number less
/// meaningful. Confidence reports that plainly instead of letting the score
/// carry an authority the evidence does not support.
fn confidence_label(words: u64, cal: &Calibration, chunks: usize) -> &'static str {
    if words < 150 || chunks == 0 {
        "low"
    } else if cal.auc >= 0.9 && words >= 500 {
        "high"
    } else if cal.auc >= 0.8 && words >= 250 {
        "medium"
    } else {
        "low"
    }
}

/// Percentile bootstrap over passage scores. Resampling passages, rather than
/// assuming normality, keeps the interval honest for the short documents where
/// it matters most.
fn bootstrap_ci(chunk_scores: &[u8], seed: u64) -> Option<[u8; 2]> {
    if chunk_scores.len() < 3 {
        return None;
    }
    let mut rng = SplitMix64::new(seed);
    let mut means = Vec::with_capacity(400);
    for _ in 0..400 {
        let mut acc = 0.0f64;
        for _ in 0..chunk_scores.len() {
            acc += chunk_scores[rng.below(chunk_scores.len())] as f64;
        }
        means.push(acc / chunk_scores.len() as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let at = |p: f64| -> u8 {
        let i = ((means.len() - 1) as f64 * p).round() as usize;
        means[i].round().clamp(0.0, 100.0) as u8
    };
    Some([at(0.025), at(0.975)])
}

#[allow(clippy::too_many_arguments)]
pub fn score_document(
    text: &str,
    opts: &crate::normalize::Options,
    stats: &Stats,
    bg: &Background,
    cal: Option<&Calibration>,
    tagger: &Tagger<'_>,
    top_n: usize,
    chunk_words: usize,
    threshold: Option<u8>,
    seed: u64,
    guards: Option<&Guards<'_>>,
) -> Scored {
    let doc = Doc::from_raw(text, opts, tagger);
    let v = features::extract(&doc, tagger);
    // Rank a deep pool regardless of how many the caller wants displayed:
    // `next_actions` picks one deviation per family, so a shallow pool lets a
    // low-weight family win a slot simply because nothing else was in scope.
    const ADVICE_POOL: usize = 60;
    let fitted = cal.and_then(|c| c.family_weights);
    let d = distances_weighted(
        &v,
        stats,
        bg,
        doc.word_count,
        top_n.max(ADVICE_POOL),
        fitted.as_ref(),
    );

    let cols = features::N_FEATURES;
    let pool_rows = bg.impostors.rows();
    let mut pool = Vec::with_capacity(pool_rows * cols);
    for r in 0..pool_rows {
        if let Some(row) = bg.impostors.row(r) {
            pool.extend(z_vector(row, bg));
        }
    }
    let author_z = z_vector(
        &stats.mean.iter().map(|m| *m as f32).collect::<Vec<f32>>(),
        bg,
    );
    let cand_z = z_vector(&v, bg);
    let imp = impostor_score(&cand_z, &author_z, &pool, pool_rows, cols, seed);

    let raw = Raw {
        delta_cosine: d.delta_cosine,
        deviation: d.deviation,
        impostor: imp,
    };

    let mut chunks = Vec::new();
    let mut chunk_scores = Vec::new();
    if let Some(c) = cal.filter(|c| c.usable) {
        // Shrink the window on short documents. At the default 400 words a
        // 500-word draft yields two passages, which is below what the bootstrap
        // interval needs -- so the confidence band, the thing that matters most
        // on short input, would be missing exactly when input is short.
        let effective = if doc.word_count < (chunk_words as u64) * 3 {
            ((doc.word_count / 4).max(80)) as usize
        } else {
            chunk_words
        };
        let mut word_cursor = 0u64;
        for (a, b) in doc.windows(effective) {
            let w = doc.window(a, b);
            if w.word_count == 0 {
                continue;
            }
            let wv = features::extract(&w, tagger);
            let wd = distances_weighted(&wv, stats, bg, w.word_count, 0, fitted.as_ref());
            let wz = z_vector(&wv, bg);
            let wimp = impostor_score(&wz, &author_z, &pool, pool_rows, cols, seed ^ a as u64);
            let s = c.score(&Raw {
                delta_cosine: wd.delta_cosine,
                deviation: wd.deviation,
                impostor: wimp,
            });
            let excerpt: String = w
                .sentences
                .first()
                .map(|s| s.tokens.join(" "))
                .unwrap_or_default()
                .chars()
                .take(90)
                .collect();
            chunks.push(ChunkScore {
                start_word: word_cursor,
                end_word: word_cursor + w.word_count,
                words: w.word_count,
                score: s,
                excerpt,
            });
            chunk_scores.push(s);
            word_cursor += w.word_count / 2;
        }
    }

    let style_score = cal.filter(|c| c.usable).map(|c| c.score(&raw));
    let mut score = style_score;

    // §10.3: reproducing the author's sentences moves every metric at once, so a
    // high verbatim overlap caps the score rather than merely deducting from it.
    // Copying is not a weaker form of matching a voice; it is a different thing
    // that happens to score well.
    let verbatim = guards.map(|g| crate::verbatim::check(&doc, g.verbatim, g.self_overlap_p95));
    if let (Some(v), Some(sc)) = (&verbatim, score.as_mut()) {
        if v.capped && *sc > crate::verbatim::CAPPED_SCORE {
            *sc = crate::verbatim::CAPPED_SCORE;
        }
    }
    let phrases = guards.map(|g| crate::idiolect::compare(&doc, g.idiolect, bg));
    let confidence = cal
        .map(|c| confidence_label(doc.word_count, c, chunks.len()))
        .unwrap_or("low");
    let passage_mean_ci95 = bootstrap_ci(&chunk_scores, seed ^ 0xC1C1);
    let ci95 = None; // legacy field: never label a passage interval as document uncertainty
    let thr = threshold.or_else(|| cal.filter(|c| c.usable).map(|c| c.recommended_threshold));
    let passed = match (score, thr) {
        (Some(s), Some(t)) => Some(s >= t),
        _ => None,
    };
    // The candidate looks like the author, but also like everyone else.
    let generic_prose = matches!((score, cal), (Some(s), Some(c))
        if c.usable && s >= c.recommended_threshold && s <= c.score_at_far5);

    let mut d = d;
    for dev in d.top_deviations.iter_mut() {
        dev.fix = Some(crate::advice::fix_for(dev, doc.word_count));
    }
    let next_actions = crate::advice::next_actions(&d.top_deviations, doc.word_count, 5);
    let loop_advice = advice_for_loop(&d, cal, score, thr);
    d.top_deviations.truncate(top_n);

    Scored {
        score,
        ci95,
        style_score,
        copy_penalty: style_score.zip(score).map(|(a, b)| a.saturating_sub(b)),
        passage_mean_ci95,
        register_selection: None,
        confidence,
        threshold: thr,
        passed,
        raw: RawOut {
            delta: d.delta,
            delta_cosine: d.delta_cosine,
            deviation: d.deviation,
            impostor: imp,
        },
        distances: d,
        chunks,
        generic_prose,
        next_actions,
        loop_advice,
        register_used: None,
        register_calibrated: false,
        verbatim,
        phrases,
        verify: None,
    }
}

/// Corpus-derived artifacts that scoring consults but the feature vector cannot
/// hold: the verbatim index and the idiolect tables.
pub struct Guards<'a> {
    pub verbatim: &'a crate::verbatim::Index,
    pub idiolect: &'a crate::idiolect::Idiolect,
    pub self_overlap_p95: f64,
}

/// Scores once, then rescores with a different seed and reports whether the
/// result survived (D9).
///
/// The second pass draws different feature subsets and different impostors. If a
/// score holds across both, the match is a property of the writing. If it
/// collapses, the draft was fitted to one particular sampling of the metric --
/// which is the failure this tool has to catch, because the agent doing the
/// fitting is working on the user's behalf and will not report it.
#[allow(clippy::too_many_arguments)]
pub fn score_and_verify(
    text: &str,
    opts: &crate::normalize::Options,
    stats: &Stats,
    bg: &Background,
    cal: Option<&Calibration>,
    tagger: &Tagger<'_>,
    top_n: usize,
    chunk_words: usize,
    threshold: Option<u8>,
    seed: u64,
    guards: Option<&Guards<'_>>,
) -> Scored {
    let mut first = score_document(
        text,
        opts,
        stats,
        bg,
        cal,
        tagger,
        top_n,
        chunk_words,
        threshold,
        seed,
        guards,
    );
    let alt_seed = seed ^ 0x5EED_5EED_5EED_5EED;
    let second = score_document(
        text,
        opts,
        stats,
        bg,
        cal,
        tagger,
        0,
        chunk_words,
        threshold,
        alt_seed,
        guards,
    );

    if let (Some(a), Some(b)) = (first.style_score, second.style_score) {
        // Tolerance scales with how much this profile's own documents move
        // between draws, with a floor for the sampling noise in Scorer C itself.
        let spread = cal.map(|c| c.genuine_sd * 100.0).unwrap_or(0.0);
        let tolerance = (2.0 * spread).max(3.0).round().min(100.0) as u8;
        let gap = b as i32 - a as i32;
        let verdict = if gap >= -(tolerance as i32) {
            "holds"
        } else if gap >= -2 * (tolerance as i32) {
            "soft"
        } else {
            "overfit"
        };
        first.verify = Some(Verify {
            measure: "uncapped_style_score",
            threshold_holds: first.threshold.is_some_and(|t| a >= t && b >= t),
            seed: alt_seed,
            score: b,
            gap,
            tolerance,
            verdict,
        });
    }
    first
}

/// §10.2: chasing 100 is the failure mode, so the tool says when to stop.
fn advice_for_loop(
    d: &Distances,
    cal: Option<&Calibration>,
    score: Option<u8>,
    threshold: Option<u8>,
) -> String {
    let Some(c) = cal.filter(|c| c.usable) else {
        return "No calibration yet: treat the deviations as directional only.".into();
    };
    if let (Some(s), Some(t)) = (score, threshold) {
        if s >= t {
            return format!(
                "Threshold met ({s} >= {t}). Run --verify before trusting it, then stop."
            );
        }
        // Reason from the number the user is actually looking at. A deviation
        // ratio can say "far out" about a draft sitting four points under the
        // pass mark, which reads as nonsense next to the score.
        let gap = t.saturating_sub(s);
        if gap <= 5 {
            let unit = if gap == 1 { "point" } else { "points" };
            return format!(
                "Within {gap} {unit} of the pass mark. One or two targeted edits from the \
                 ranked list should close it -- change one dimension at a time so you can see \
                 which moved the score."
            );
        }
        if gap <= 20 {
            return format!(
                "{gap} points under the pass mark. Work the top two or three deviations, then \
                 rescore; more than that per pass and they trade off invisibly."
            );
        }
    }
    if d.deviation <= c.genuine_deviation_p90 {
        return format!(
            "The remaining gap ({:.2}) is inside the range the author's own documents show \
             against their own profile (90th percentile {:.2}). Further editing is chasing \
             noise -- stop here.",
            d.deviation, c.genuine_deviation_p90
        );
    }
    let ratio = d.deviation / c.genuine_deviation_mean.max(1e-9);
    if ratio > 3.0 {
        "Still far out. Fix the largest deviations by family before touching individual \
         features -- rhythm and function words first."
            .into()
    } else {
        "Close. Work the ranked deviations one at a time and rescore; avoid changing more \
         than two dimensions per pass or they trade off invisibly."
            .into()
    }
}

/// §8.7: how decisively this profile fits compared with the next best.
///
/// A candidate scoring 88 here and 86 elsewhere has not matched anyone — it has
/// written prose unremarkable enough to fit several people at once. Reporting
/// only the first number would present that as a strong match.
pub fn discrimination(
    own: Option<u8>,
    rivals: &[(String, Option<u8>)],
) -> Option<(i32, &'static str)> {
    let own = own? as i32;
    let best_other = rivals.iter().filter_map(|(_, s)| *s).max()? as i32;
    let margin = own - best_other;
    Some((
        margin,
        if margin < 10 {
            "weak"
        } else if margin < 25 {
            "moderate"
        } else {
            "clear"
        },
    ))
}

#[cfg(test)]
mod discrimination_tests {
    use super::*;

    fn r(pairs: &[(&str, u8)]) -> Vec<(String, Option<u8>)> {
        pairs
            .iter()
            .map(|(n, s)| (n.to_string(), Some(*s)))
            .collect()
    }

    #[test]
    fn a_close_second_is_weak_discrimination() {
        assert_eq!(
            discrimination(Some(88), &r(&[("ben", 86)])),
            Some((2, "weak"))
        );
        assert_eq!(
            discrimination(Some(60), &r(&[("ben", 61)])),
            Some((-1, "weak"))
        );
    }

    #[test]
    fn a_clear_gap_is_clear() {
        assert_eq!(
            discrimination(Some(92), &r(&[("ben", 3)])),
            Some((89, "clear"))
        );
        assert_eq!(
            discrimination(Some(70), &r(&[("ben", 55)])),
            Some((15, "moderate"))
        );
    }

    #[test]
    fn the_strongest_rival_sets_the_margin() {
        let rivals = r(&[("ben", 10), ("carol", 85), ("dave", 40)]);
        assert_eq!(discrimination(Some(90), &rivals), Some((5, "weak")));
    }

    #[test]
    fn missing_scores_yield_no_verdict() {
        assert_eq!(discrimination(None, &r(&[("ben", 50)])), None);
        assert_eq!(discrimination(Some(80), &[]), None);
        assert_eq!(discrimination(Some(80), &[("ben".into(), None)]), None);
    }
}
