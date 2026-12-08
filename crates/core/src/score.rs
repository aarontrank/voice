//! The three scorers (§8.1-8.3), and scoring a draft with them.

use crate::background::Background;
use crate::doc::Doc;
use crate::features::{self, Family};
use crate::profile::Stats;
use crate::rng::SplitMix64;
use crate::tagger::Tagger;
use rayon::prelude::*;
use serde::Serialize;

/// Family weights for the aggregate deviation (§8.2).
///
/// Fixed for all profiles. The ordering reflects what carries voice: rhythm is
/// the most perceptible dimension and the one uncalibrated prose gets wrong
/// first, function words the most reliable under a change of topic.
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
        // The author's own spread, plus a quarter of the spread between writers.
        // The first is measured inside the works in the corpus, so it misses how
        // much an author shifts from one work to the next, and it is zero for
        // anything they have never done.
        let bg_sd = bg.floored_sd()[i] as f64;
        let denom = sd.hypot(0.25 * bg_sd).max(mean.abs() * 0.02).max(1e-6);
        let t = (x - mean) / denom;

        let e = per_family
            .entry(col.family.as_str())
            .or_insert((0.0, 0, family_weight(col.family)));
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

/// The author's average document as a background z-vector.
pub fn mean_z(stats: &Stats, bg: &Background) -> Vec<f32> {
    let mean: Vec<f32> = stats.mean.iter().map(|m| *m as f32).collect();
    z_vector(&mean, bg)
}

pub const IMPOSTOR_ROUNDS: usize = 250;
pub const IMPOSTORS_PER_ROUND: usize = 25;
const SUBSET_FRACTION: f64 = 0.4;

struct Round {
    columns: Vec<usize>,
    /// The document each drawn impostor came from.
    sources: Vec<u32>,
    /// The drawn impostors on `columns`, scaled to unit length and stored column
    /// by column.
    impostors: Vec<f32>,
}

/// Scorer C (§8.3): the fraction of rounds in which the candidate is closer to
/// the author than to every one of a random handful of other writers.
///
/// The feature subset is resampled every round, which is what makes this the
/// primary Goodhart defense (§10.3): there is no fixed target to optimize
/// against. It also answers a more useful question than an abstract distance —
/// "is this more like them than like 25 random other people?" — and produces a
/// number already on 0..1.
pub struct Rounds(Vec<Round>);

impl Rounds {
    /// Draws every round for a seed. The draws do not depend on the text being
    /// scored, so two texts scored with one `Rounds` face the same test.
    pub fn new(bg: &Background, seed: u64) -> Rounds {
        let rows = bg.impostors.rows();
        if rows == 0 {
            return Rounds(Vec::new());
        }
        let pool: Vec<Vec<f32>> = (0..rows)
            .filter_map(|r| bg.impostors.row(r))
            .map(|v| z_vector(v, bg))
            .collect();
        let cols = features::N_FEATURES;
        let mut rng = SplitMix64::new(seed);
        let draws: Vec<(Vec<usize>, Vec<usize>)> = (0..IMPOSTOR_ROUNDS)
            .map(|_| {
                let mut columns = Vec::with_capacity((cols as f64 * SUBSET_FRACTION) as usize);
                let mut picks = Vec::with_capacity(IMPOSTORS_PER_ROUND);
                rng.sample(cols, &mut columns);
                rng.sample(rows, &mut picks);
                (columns, picks)
            })
            .collect();
        let gather = |(columns, picks): (Vec<usize>, Vec<usize>)| {
            let norms: Vec<f32> = picks.iter().map(|r| norm_on(&pool[*r], &columns)).collect();
            let impostors = columns
                .iter()
                .flat_map(|c| picks.iter().zip(&norms).map(|(r, n)| pool[*r][*c] / n))
                .collect();
            Round {
                sources: picks.iter().map(|r| bg.source(*r)).collect(),
                impostors,
                columns,
            }
        };
        Rounds(draws.into_par_iter().map(gather).collect())
    }

    /// `source` names the background document the candidate was cut from, if
    /// any: that document and its copies do not compete.
    pub fn wins(&self, candidate_z: &[f32], author_z: &[f32], source: Option<u32>) -> f64 {
        if self.0.is_empty() {
            return 0.5;
        }
        let won = |r: &&Round| {
            let mut mine = 0.0f32;
            let mut theirs = vec![0.0f32; r.sources.len()];
            for (c, row) in r.columns.iter().zip(r.impostors.chunks_exact(theirs.len())) {
                let x = candidate_z[*c];
                mine += x * author_z[*c];
                for (t, y) in theirs.iter_mut().zip(row) {
                    *t += x * y;
                }
            }
            // The candidate's own length scales every similarity alike.
            mine /= norm_on(author_z, &r.columns);
            let mut rivals = theirs.iter().zip(&r.sources);
            rivals.all(|(t, s)| mine > *t || Some(*s) == source)
        };
        self.0.iter().filter(won).count() as f64 / self.0.len() as f64
    }
}

fn norm_on(v: &[f32], columns: &[usize]) -> f32 {
    columns.iter().map(|c| v[*c] * v[*c]).sum::<f32>().sqrt().max(1e-12)
}

/// All three scorers on one vector. `stats` drives the deviation and `author_z`
/// the impostor rounds.
pub fn measure(
    v: &[f32],
    stats: &Stats,
    author_z: &[f32],
    bg: &Background,
    rounds: &Rounds,
    source: Option<u32>,
) -> Raw {
    let d = distances(v, stats, bg, 0, 0);
    Raw {
        delta_cosine: d.delta_cosine,
        deviation: d.deviation,
        impostor: rounds.wins(&z_vector(v, bg), author_z, source),
    }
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

    /// 400 random writers, the last of whom also appears as row 10.
    fn crowd() -> Background {
        let cols = features::N_FEATURES;
        let mut r = SplitMix64::new(5);
        let mut pool = crate::store::vectors::Vectors::new(0, cols);
        for _ in 0..400 {
            let row: Vec<f32> = (0..cols).map(|_| r.below(200) as f32 / 100.0 - 1.0).collect();
            pool.push(&row);
        }
        let last = pool.row(399).unwrap().to_vec();
        pool.set(10, &last);
        let mut stats = crate::background::build("test", 0, 0, &pool);
        stats.sources = (0..400).map(|i| if i == 399 { 10 } else { i }).collect();
        Background::new(
            stats,
            pool,
            crate::background::Windows::empty(),
            Default::default(),
            false,
        )
    }

    #[test]
    fn a_background_text_competes_with_everyone_but_itself_and_its_copies() {
        let bg = crowd();
        let rounds = Rounds::new(&bg, 1);
        let text = z_vector(bg.impostors.row(399).unwrap(), &bg);
        let stranger = z_vector(bg.impostors.row(200).unwrap(), &bg);
        // An author much like this text, though not as like it as itself.
        let author: Vec<f32> = text.iter().zip(&stranger).map(|(a, b)| a + 0.2 * b).collect();
        assert!(rounds.wins(&text, &author, None) < 1.0, "its own rows were never drawn");
        assert!(rounds.wins(&text, &author, Some(399)) < 1.0, "the copy was let off too");
        assert_eq!(rounds.wins(&text, &author, Some(10)), 1.0);
    }

    #[test]
    fn every_background_document_can_be_drawn() {
        let drawn: std::collections::BTreeSet<u32> =
            Rounds::new(&crowd(), 1).0.into_iter().flat_map(|r| r.sources).collect();
        assert_eq!(drawn.len(), 399);
    }

    #[test]
    fn an_empty_background_decides_nothing() {
        let empty = crate::store::vectors::Vectors::new(0, features::N_FEATURES);
        let mut bg = crowd();
        bg.impostors = empty;
        assert_eq!(Rounds::new(&bg, 1).wins(&[], &[], None), 0.5);
    }

    #[test]
    fn no_column_counts_for_more_than_three_background_sigmas() {
        let mut bg = crowd();
        let heading = features::index_of("heading_per_1k").unwrap();
        let thence = features::index_of("fw:thence").unwrap();
        let the = features::index_of("fw:the").unwrap();
        bg.stats.sd[heading] = 0.0;
        bg.stats.sd[thence] = 1e-6;
        assert_eq!(bg.z(heading, 50.0), 3.0);
        assert!(bg.z(thence, bg.stats.mean[thence] + 0.1).abs() < 0.5);
        assert_eq!(bg.floored_sd()[the], bg.stats.sd[the].max(bg.floored_sd()[thence]));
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

/// D9's replacement for secrecy: rescore with fresh seeds and different impostor
/// draws. A match that survives resampling is real; one that collapses was
/// fitted to one particular sampling of the metric. `seed`, `score` and `gap`
/// describe the draw that speaks hardest against the first score.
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
    let words = doc.word_count;
    let stats_at = |words: u64| match cal {
        Some(c) => c.stats_at(words, stats),
        None => stats.clone(),
    };
    let mut d = distances(&v, &stats_at(words), bg, words, top_n.max(ADVICE_POOL));
    let author_z = mean_z(stats, bg);
    let rounds = Rounds::new(bg, seed);
    let raw = Raw {
        delta_cosine: d.delta_cosine,
        deviation: d.deviation,
        impostor: rounds.wins(&z_vector(&v, bg), &author_z, None),
    };
    let style_score = cal.and_then(|c| c.score(&raw, words));
    let mut score = style_score;

    let mut chunks = Vec::new();
    if let Some(c) = cal.filter(|_| style_score.is_some()) {
        // Shrink the window on short documents. At the default 400 words a
        // 500-word draft yields two passages, which is below what the bootstrap
        // interval needs -- so the confidence band, the thing that matters most
        // on short input, would be missing exactly when input is short.
        let effective = if words < (chunk_words as u64) * 3 {
            ((words / 4).max(80)) as usize
        } else {
            chunk_words
        };
        for (a, b) in doc.windows(effective) {
            let w = doc.window(a, b);
            if w.word_count == 0 {
                continue;
            }
            let wv = Doc::window_vector(&w, &v, tagger);
            let raw = measure(&wv, &stats_at(w.word_count), &author_z, bg, &rounds, None);
            let start_word = doc.sentences[..a].iter().map(|s| s.words as u64).sum();
            let excerpt: String = w
                .sentences
                .first()
                .map(|s| s.tokens.join(" "))
                .unwrap_or_default()
                .chars()
                .take(90)
                .collect();
            chunks.extend(c.score(&raw, w.word_count).map(|score| ChunkScore {
                start_word,
                end_word: start_word + w.word_count,
                words: w.word_count,
                score,
                excerpt,
            }));
        }
    }
    let chunk_scores: Vec<u8> = chunks.iter().map(|c| c.score).collect();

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
        .map(|c| confidence_label(words, c, chunks.len()))
        .unwrap_or("low");
    let passage_mean_ci95 = bootstrap_ci(&chunk_scores, seed ^ 0xC1C1);
    let ci95 = None; // legacy field: never label a passage interval as document uncertainty
    let pass_mark = cal.and_then(|c| c.pass_mark(words));
    let thr = threshold.or(pass_mark);
    let passed = match (score, thr) {
        (Some(s), Some(t)) => Some(s >= t),
        _ => None,
    };
    // The candidate looks like the author, but also like everyone else.
    let generic_prose = match (score, pass_mark, cal.and_then(|c| c.far5(words))) {
        (Some(s), Some(pass), Some(far5)) => s >= pass && s <= far5,
        _ => false,
    };

    for dev in d.top_deviations.iter_mut() {
        dev.fix = Some(crate::advice::fix_for(dev, words));
    }
    let next_actions = crate::advice::next_actions(&d.top_deviations, words, 5);
    let loop_advice = advice_for_loop(&d, cal, style_score, score, thr);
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
            impostor: raw.impostor,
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

const VERIFY_SEEDS: u64 = 5;
/// A draw this close to the first score agrees with it even across the pass mark.
const VERIFY_TOLERANCE: u8 = 3;

/// Whether redrawn scores support the first one, and the index of the draw that
/// speaks hardest against it: the lowest when the first score passes, the
/// highest when it fails.
fn verdict(first: u8, draws: &[u8], pass: u8) -> (&'static str, usize) {
    let passes = first >= pass;
    let against = draws
        .iter()
        .filter(|d| (**d >= pass) != passes && d.abs_diff(first) > VERIFY_TOLERANCE)
        .count();
    let distance = |d: u8| if passes { d } else { u8::MAX - d };
    let worst = (0..draws.len()).min_by_key(|i| distance(draws[*i])).unwrap_or(0);
    let word = match against {
        0 => "holds",
        n if n > 1 && passes => "overfit",
        _ => "soft",
    };
    (word, worst)
}

/// Scores once, then rescores under other seeds and reports whether the result
/// survived (D9).
///
/// Each extra seed draws different feature subsets and different impostors. If a
/// score holds across them, the match is a property of the writing. If it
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
    let (Some(c), Some(a), Some(pass)) = (cal, first.style_score, first.threshold) else {
        return first;
    };
    let doc = Doc::from_raw(text, opts, tagger);
    let candidate_z = z_vector(&features::extract(&doc, tagger), bg);
    let author_z = mean_z(stats, bg);
    let seeds: Vec<u64> = (1..=VERIFY_SEEDS)
        .map(|k| seed ^ 0x5EED_5EED_5EED_5EED_u64.wrapping_mul(k))
        .collect();
    let draws: Vec<u8> = seeds
        .iter()
        .filter_map(|s| {
            let raw = Raw {
                delta_cosine: first.raw.delta_cosine,
                deviation: first.raw.deviation,
                impostor: Rounds::new(bg, *s).wins(&candidate_z, &author_z, None),
            };
            c.score(&raw, doc.word_count)
        })
        .collect();
    let (verdict, worst) = verdict(a, &draws, pass);
    first.verify = Some(Verify {
        measure: "uncapped_style_score",
        threshold_holds: a >= pass && draws.iter().all(|d| *d >= pass),
        seed: seeds[worst],
        score: draws[worst],
        gap: draws[worst] as i32 - a as i32,
        tolerance: VERIFY_TOLERANCE,
        verdict,
    });
    first
}

/// §10.2: chasing 100 is the failure mode, so the tool says when to stop.
fn advice_for_loop(
    d: &Distances,
    cal: Option<&Calibration>,
    style: Option<u8>,
    score: Option<u8>,
    threshold: Option<u8>,
) -> String {
    let p90 = cal.filter(|c| c.usable).and_then(|c| c.at(d.words, |f| f.deviation_p90));
    let (Some(p90), Some(s), Some(style), Some(t)) = (p90, score, style, threshold) else {
        return "No calibration yet: treat the deviations as directional only.".into();
    };
    if s >= t {
        return format!("Threshold met ({s} >= {t}). Run --verify before trusting it, then stop.");
    }
    if style > s {
        return format!(
            "Copied sentences hold the score at {s}; without them it would be {style}. Rewrite \
             them first, or pass --revises if this is a new version of an archived piece."
        );
    }
    let gap = t - s;
    let points = if gap == 1 { "point" } else { "points" };
    if d.deviation <= p90 {
        return format!(
            "{gap} {points} short of the pass mark, but the listed deviations are no larger than in \
             the author's own passages, so working through them will not close the gap. Bring \
             function words, phrasing and sentence patterns closer to the author's passages \
             (--exemplars), or check that the register fits (--tag)."
        );
    }
    match gap {
        0..=5 => format!(
            "Within {gap} {points} of the pass mark. One or two targeted edits from the ranked list \
             should close it -- change one dimension at a time so you can see which moved the score."
        ),
        6..=20 => format!(
            "{gap} points under the pass mark. Work the top two or three deviations, then rescore; \
             more than that per pass and they trade off invisibly."
        ),
        _ => format!(
            "Still far out: {gap} points under the pass mark. Fix the largest deviations by family \
             before touching individual features -- rhythm and function words first."
        ),
    }
}

#[cfg(test)]
mod loop_advice_tests {
    use super::*;

    /// Advice for a draft whose deviation is `deviation` times what the author's
    /// own passages reach, against a pass mark of 90.
    fn advice(deviation: f64, style: u8, score: u8) -> String {
        let mut cal: Calibration = serde_json::from_value(serde_json::json!({
            "schema_version": 0, "built_at": "", "n_genuine": 0, "n_impostor": 0, "seed": 0,
            "auc": 1.0, "eer": 0.0, "score_at_far5": 0, "score_at_far1": 0,
            "recommended_threshold": 90, "genuine_sd": 0.0, "genuine_deviation_p90": 1.0,
            "usable": true, "notes": [],
        }))
        .unwrap();
        let none = || Vec::new();
        cal.by_length = vec![crate::calibrate::LengthFit {
            words: 400,
            fitted_at: 400,
            fusion: Default::default(),
            pass: 0.0,
            far5: 0.0,
            deviation_mean: 0.5,
            deviation_p90: 1.0,
            scalar: crate::calibrate::ScalarStats { mean: none(), sd: none(), p10: none(), p90: none() },
        }];
        let d = Distances {
            delta: 0.0,
            delta_cosine: 0.0,
            deviation,
            families: Vec::new(),
            top_deviations: Vec::new(),
            words: 400,
            background_is_bootstrap: true,
        };
        advice_for_loop(&d, Some(&cal), Some(style), Some(score), Some(90))
    }

    #[test]
    fn under_the_pass_mark_it_never_says_to_stop_or_that_it_is_close() {
        for deviation in [0.6, 1.2, 9.0] {
            for score in [0, 13, 55, 69, 75, 89] {
                let a = advice(deviation, score, score);
                assert!(!a.contains("stop") && !a.contains("Close."), "{score}: {a}");
                let gap = format!("{} point", 90 - score);
                assert!(a.contains(&gap), "{score}: {a}");
                assert_eq!(a.contains("--exemplars"), deviation < 1.0, "{score}: {a}");
            }
        }
        assert!(advice(9.0, 90, 90).contains("then stop"));
    }

    #[test]
    fn a_score_held_down_by_copying_gets_advice_about_copying() {
        let a = advice(0.6, 95, 60);
        assert!(a.contains("--revises") && a.contains("95") && !a.contains("--exemplars"), "{a}");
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
mod verify_tests {
    use super::verdict;

    #[test]
    fn holds_while_every_draw_agrees_or_barely_moves() {
        assert_eq!(verdict(70, &[65, 90, 61], 60), ("holds", 2));
        assert_eq!(verdict(61, &[58, 70], 60), ("holds", 0), "3 points is sampling noise");
        assert_eq!(verdict(40, &[20, 55], 60), ("holds", 1), "still failing");
    }

    #[test]
    fn one_draw_across_the_pass_mark_is_soft() {
        assert_eq!(verdict(70, &[65, 50, 72], 60), ("soft", 1));
    }

    /// Nothing was fitted to the metric when the other draws like the draft better.
    #[test]
    fn a_failing_draft_is_at_worst_soft() {
        assert_eq!(verdict(50, &[65, 40, 66], 60), ("soft", 2));
    }

    #[test]
    fn two_draws_across_the_pass_mark_is_overfit() {
        assert_eq!(verdict(70, &[50, 45, 72], 60), ("overfit", 1));
    }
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
