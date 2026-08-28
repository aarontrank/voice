//! Turning a deviation into an instruction.
//!
//! §9's design principle is that the score is the least useful part of the
//! output. "burstiness is 1.9 sigmas low" is a measurement; "break up the 20-28
//! word sentences, the author lands a short one roughly every fifth sentence and
//! you never do" is something a writer or an agent can act on. This module is
//! the difference between the two, and it is most of what makes §10.1's revise
//! loop converge rather than wander.

use crate::score::FeatureDeviation;

/// How a feature's magnitude should be phrased back to the writer.
enum Unit {
    /// A rate per 1,000 words: convertible to a count for this document.
    Per1k,
    /// A share of sentences.
    SentenceShare,
    /// A share of words or tokens.
    Share,
    /// Words, characters, or another absolute measure.
    Absolute,
}

struct Rule {
    feature: &'static str,
    unit: Unit,
    /// Advice when the candidate is above the author.
    above: &'static str,
    /// Advice when below.
    below: &'static str,
}

/// Feature-specific guidance. Anything not listed falls back to a generic
/// directive built from the feature name and direction, which is still
/// directional and quantified — just less vivid.
const RULES: &[Rule] = &[
    Rule {
        feature: "burstiness",
        unit: Unit::Absolute,
        above: "Sentence lengths swing more than the author's. Even out the extremes — fewer very long sentences next to very short ones.",
        below: "Sentence lengths are too uniform. This is the single most audible difference in voice: vary hard, and let short sentences land next to long ones.",
    },
    Rule {
        feature: "sent_len_sd",
        unit: Unit::Absolute,
        above: "Sentence length varies more than the author's does. Pull the outliers toward the middle.",
        below: "Sentence length barely varies. Break up the longest sentences and let some run to three or four words.",
    },
    Rule {
        feature: "sent_len_mean",
        unit: Unit::Absolute,
        above: "Sentences run long. Cut the average toward the author's by splitting the compound ones.",
        below: "Sentences run short. The author sustains longer constructions than this.",
    },
    Rule {
        feature: "short_sent_rate",
        unit: Unit::SentenceShare,
        above: "Too many very short sentences — the staccato is heavier than the author's.",
        below: "Almost no short sentences. The author drops to under six words regularly; that rhythm is missing.",
    },
    Rule {
        feature: "short_after_long_rate",
        unit: Unit::SentenceShare,
        above: "The long-then-short snap appears more often than the author uses it.",
        below: "The author follows a long sentence with a very short one as a deliberate move. This draft never does it.",
    },
    Rule {
        feature: "dash_per_1k",
        unit: Unit::Per1k,
        above: "Cut dashes. Reach for a period, a comma, or a semicolon instead.",
        below: "The author uses dashes more than this — for asides and for the turn in a sentence.",
    },
    Rule {
        feature: "comma_per_1k",
        unit: Unit::Per1k,
        above: "Over-comma'd relative to the author. Some of these clauses want to be separate sentences.",
        below: "Fewer commas than the author uses; their sentences carry more subordination.",
    },
    Rule {
        feature: "semicolon_per_1k",
        unit: Unit::Per1k,
        above: "Semicolons are heavier here than in the author's writing.",
        below: "The author uses semicolons; this draft avoids them.",
    },
    Rule {
        feature: "passive_per_1k",
        unit: Unit::Per1k,
        above: "Rewrite passive constructions as active. Name who did the thing.",
        below: "Slightly more passive voice than this would match the author, though it is rarely worth adding deliberately.",
    },
    Rule {
        feature: "nominalization_per_1k",
        unit: Unit::Per1k,
        above: "Too many nouns built from verbs (-tion, -ment, -ity). Turn them back into verbs: 'the implementation of X' becomes 'implementing X'.",
        below: "Marginally fewer nominalizations than the author; not usually worth acting on.",
    },
    Rule {
        feature: "contraction_rate",
        unit: Unit::Per1k,
        above: "More contracted than the author writes.",
        below: "Use contractions. The author writes don't, it's, we're — spelling them out reads as stiff by comparison.",
    },
    Rule {
        feature: "hedge_per_1k",
        unit: Unit::Per1k,
        above: "Cut the hedges — might, perhaps, somewhat, arguably. The author asserts more directly.",
        below: "The author hedges more than this draft does.",
    },
    Rule {
        feature: "booster_per_1k",
        unit: Unit::Per1k,
        above: "Intensifiers are laid on heavier than the author's — clearly, absolutely, definitely.",
        below: "The author uses more intensifiers than this.",
    },
    Rule {
        feature: "hedge_booster_ratio",
        unit: Unit::Share,
        above: "Stance is more tentative than the author's: too much hedging relative to assertion.",
        below: "Stance is more emphatic than the author's: too much assertion relative to hedging.",
    },
    Rule {
        feature: "question_sent_rate",
        unit: Unit::SentenceShare,
        above: "More questions than the author asks.",
        below: "The author asks questions — often rhetorical, to turn the argument. This draft never does.",
    },
    Rule {
        feature: "discourse_opener_rate",
        unit: Unit::SentenceShare,
        above: "Conversational openers (Look, Honestly, So) appear more than the author uses them. Overused, they read as pastiche.",
        below: "The author opens sentences conversationally — Look, Honestly, Right. This draft opens every sentence with its subject.",
    },
    Rule {
        feature: "pron_1sg_per_1k",
        unit: Unit::Per1k,
        above: "More first-person singular than the author uses.",
        below: "The author writes in the first person more than this draft does.",
    },
    Rule {
        feature: "mean_word_len",
        unit: Unit::Absolute,
        above: "Words run longer than the author's. Prefer the plainer synonym.",
        below: "Words run shorter than the author's.",
    },
    Rule {
        feature: "polysyllable_rate",
        unit: Unit::Share,
        above: "Too many three-syllable-plus words. The author's vocabulary is plainer.",
        below: "The author reaches for longer words more often than this.",
    },
    Rule {
        feature: "latinate_per_1k",
        unit: Unit::Per1k,
        above: "Register is more formal than the author's — heavy on Latinate vocabulary. Prefer the Germanic word: 'use' over 'utilise', 'start' over 'commence'.",
        below: "Register is plainer than the author's.",
    },
    Rule {
        feature: "fragment_rate",
        unit: Unit::SentenceShare,
        above: "More sentence fragments than the author writes.",
        below: "The author uses deliberate fragments. Every sentence here is complete, which reads as more careful than they are.",
    },
    Rule {
        feature: "sent_open_conj_rate",
        unit: Unit::SentenceShare,
        above: "More sentences open with And/But/So than the author does.",
        below: "The author opens sentences with And, But, So. This draft doesn't.",
    },
    Rule {
        feature: "para_len_mean",
        unit: Unit::Absolute,
        above: "Paragraphs run longer than the author's. Break them.",
        below: "Paragraphs run shorter than the author's.",
    },
    Rule {
        feature: "sent_len_p10",
        unit: Unit::Absolute,
        above: "Even the shortest sentences here are long. The author's shortest run to a handful of words — there is no floor in this draft.",
        below: "The shortest sentences are shorter than the author ever goes.",
    },
    Rule {
        feature: "sent_len_p90",
        unit: Unit::Absolute,
        above: "The longest sentences run past anything the author writes. Split them.",
        below: "The author sustains longer sentences at their upper end than this draft reaches.",
    },
    Rule {
        feature: "sent_len_median",
        unit: Unit::Absolute,
        above: "The typical sentence is longer than the author's typical sentence.",
        below: "The typical sentence is shorter than the author's typical sentence.",
    },
    Rule {
        feature: "sent_len_iqr",
        unit: Unit::Absolute,
        above: "Sentence lengths are spread wider than the author's.",
        below: "Sentence lengths cluster too tightly. The author's middle range is wider than this.",
    },
    Rule {
        feature: "long_sent_rate",
        unit: Unit::SentenceShare,
        above: "Too many sentences over 25 words.",
        below: "The author writes long sentences more often than this draft does.",
    },
    Rule {
        feature: "comma_per_sentence",
        unit: Unit::Absolute,
        above: "Sentences carry more clauses than the author's. Cut subordination — split into separate statements.",
        below: "Sentences are flatter than the author's, which carry more subordination.",
    },
    Rule {
        feature: "subordinator_per_sentence",
        unit: Unit::Absolute,
        above: "Too much subordination (which, because, although). The author builds simpler sentences.",
        below: "The author subordinates more than this draft does.",
    },
    Rule {
        feature: "pron_3rd_per_1k",
        unit: Unit::Per1k,
        above: "More third-person pronouns than the author uses.",
        below: "The author refers to people and things with pronouns far more than this. Impersonal prose reads as a different writer.",
    },
    Rule {
        feature: "pron_1pl_per_1k",
        unit: Unit::Per1k,
        above: "More 'we' than the author writes.",
        below: "The author writes 'we' more than this draft does.",
    },
    Rule {
        feature: "pron_2nd_per_1k",
        unit: Unit::Per1k,
        above: "More direct address ('you') than the author uses.",
        below: "The author addresses the reader directly more than this.",
    },
    Rule {
        feature: "mattr_100",
        unit: Unit::Share,
        above: "Vocabulary is more varied than the author's — they repeat words more than this.",
        below: "Vocabulary repeats more than the author's does.",
    },
    Rule {
        feature: "mtld",
        unit: Unit::Absolute,
        above: "Lexical range is wider than the author's.",
        below: "Lexical range is narrower than the author's — the same words recur.",
    },
    Rule {
        feature: "transition_per_1k",
        unit: Unit::Per1k,
        above: "Heavier on connectives (however, therefore, moreover) than the author. They tend to just start the next sentence.",
        below: "The author signposts with connectives more than this draft does.",
    },
    Rule {
        feature: "imperative_sent_rate",
        unit: Unit::SentenceShare,
        above: "More imperatives than the author writes.",
        below: "The author gives instructions directly more often than this.",
    },
    Rule {
        feature: "allcaps_per_1k",
        unit: Unit::Per1k,
        above: "More capitalised emphasis than the author uses.",
        below: "The author uses capitalised emphasis more than this.",
    },
    Rule {
        feature: "exclamation_per_1k",
        unit: Unit::Per1k,
        above: "More exclamation marks than the author uses.",
        below: "The author uses exclamation marks more than this.",
    },
];

fn find(feature: &str) -> Option<&'static Rule> {
    RULES.iter().find(|r| r.feature == feature)
}

/// Expresses the gap in terms the writer can count, not in sigmas.
fn magnitude(d: &FeatureDeviation, words: u64) -> String {
    let gap = (d.yours - d.author_mean).abs();
    let rule = find(&d.feature);
    let unit = rule.map(|r| &r.unit).unwrap_or(&Unit::Absolute);
    match unit {
        Unit::Per1k => {
            let count = (gap * words as f64 / 1000.0).round() as i64;
            if count >= 1 {
                format!(
                    "{:.1} per 1k words off ({} {} in a document this length)",
                    gap,
                    count,
                    if d.direction == "above" { "too many" } else { "too few" }
                )
            } else {
                format!("{gap:.1} per 1k words off")
            }
        }
        Unit::SentenceShare => format!(
            "{:.0}% of sentences versus the author's {:.0}%",
            d.yours * 100.0,
            d.author_mean * 100.0
        ),
        Unit::Share => format!("{:.3} versus the author's {:.3}", d.yours, d.author_mean),
        Unit::Absolute => format!(
            "{:.2} versus the author's {:.2} (their usual range {:.2}-{:.2})",
            d.yours, d.author_mean, d.author_range[0], d.author_range[1]
        ),
    }
}

/// A concrete instruction for one deviation.
pub fn fix_for(d: &FeatureDeviation, words: u64) -> String {
    let mag = magnitude(d, words);
    match find(&d.feature) {
        Some(r) => {
            let advice = if d.direction == "above" { r.above } else { r.below };
            format!("{advice} ({mag})")
        }
        None => {
            // Generic but still directional and quantified.
            let verb = if d.direction == "above" { "Reduce" } else { "Increase" };
            let name = d.feature.replace('_', " ");
            format!("{verb} {name} toward the author's level ({mag}).")
        }
    }
}

/// The three to five edits worth making first.
///
/// Ranked by deviation weighted by family importance, and limited to one per
/// family: five instructions about punctuation would crowd out the rhythm
/// problem that actually makes the draft sound wrong.
pub fn next_actions(deviations: &[FeatureDeviation], words: u64, max: usize) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    let mut ranked: Vec<&FeatureDeviation> = deviations.iter().collect();
    ranked.sort_by(|a, b| {
        let wa = a.z.abs() * family_weight_by_name(&a.family);
        let wb = b.z.abs() * family_weight_by_name(&b.family);
        wb.partial_cmp(&wa).unwrap_or(std::cmp::Ordering::Equal)
    });
    for d in ranked {
        if out.len() >= max {
            break;
        }
        if seen.iter().any(|f| f == &d.family) {
            continue;
        }
        // Deviations inside the author's own range are not worth an instruction.
        if d.z.abs() < 1.5 {
            continue;
        }
        seen.push(d.family.clone());
        out.push(fix_for(d, words));
    }
    out
}

fn family_weight_by_name(name: &str) -> f64 {
    use crate::features::Family::*;
    let f = match name {
        "rhythm" => Rhythm,
        "function_words" => FunctionWords,
        "punctuation" => Punctuation,
        "char_grams" => CharGrams,
        "syntax" => Syntax,
        "discourse" => Discourse,
        "pos_grams" => PosGrams,
        "lexical" => Lexical,
        _ => Structure,
    };
    crate::score::family_weight(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(feature: &str, family: &str, yours: f64, mean: f64, z: f64) -> FeatureDeviation {
        FeatureDeviation {
            feature: feature.to_string(),
            family: family.to_string(),
            unit: "per 1k words",
            yours,
            author_mean: mean,
            author_range: [mean * 0.8, mean * 1.2],
            z,
            direction: if z > 0.0 { "above" } else { "below" },
            fix: None,
        }
    }

    #[test]
    fn known_features_get_specific_advice() {
        let d = dev("dash_per_1k", "punctuation", 14.2, 3.1, 5.8);
        let f = fix_for(&d, 1000);
        assert!(f.contains("Cut dashes"), "{f}");
        assert!(f.contains("11"), "should quantify the excess in this document: {f}");
    }

    #[test]
    fn unknown_features_still_get_a_direction() {
        let d = dev("some_new_feature", "lexical", 5.0, 1.0, 3.0);
        let f = fix_for(&d, 500);
        assert!(f.starts_with("Reduce some new feature"), "{f}");
        let d = dev("some_new_feature", "lexical", 1.0, 5.0, -3.0);
        assert!(fix_for(&d, 500).starts_with("Increase"), "direction must flip");
    }

    #[test]
    fn next_actions_are_prioritized_and_deduplicated_by_family() {
        let devs = vec![
            dev("comma_per_1k", "punctuation", 60.0, 40.0, 3.0),
            dev("dash_per_1k", "punctuation", 14.0, 3.0, 5.0),
            dev("burstiness", "rhythm", 0.3, 0.8, -4.0),
            dev("hedge_per_1k", "discourse", 20.0, 4.0, 3.5),
        ];
        let a = next_actions(&devs, 1000, 5);
        assert_eq!(a.len(), 3, "one per family: {a:?}");
        assert!(a[0].contains("uniform") || a[0].contains("Sentence"), "rhythm first: {a:?}");
    }

    #[test]
    fn deviations_inside_the_authors_range_produce_no_instruction() {
        let devs = vec![dev("comma_per_1k", "punctuation", 41.0, 40.0, 0.4)];
        assert!(next_actions(&devs, 1000, 5).is_empty());
    }
}
