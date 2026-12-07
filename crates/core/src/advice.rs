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
    /// The same, for marks that come in twos.
    PairsPer1k,
    Sentences,
    Paragraphs,
    Words,
    Tokens,
    /// Which of two habits, from 0 to 1. The extractor pulls it toward 0.5 when
    /// there are few cases, so only the side of 0.5 it falls on means anything.
    Preference,
    Number,
}

struct Rule {
    feature: &'static str,
    unit: Unit,
    /// Advice when the candidate is above the author.
    above: &'static str,
    /// Advice when below. Never "never": `magnitude` says so when it is true.
    below: &'static str,
}

const RULES: &[Rule] = &[
    Rule {
        feature: "burstiness",
        unit: Unit::Number,
        above: "Sentence lengths swing more than the author's. Even out the extremes: fewer very long sentences next to very short ones.",
        below: "Sentence lengths are more uniform than the author's. Vary them, and let short sentences land next to long ones.",
    },
    Rule {
        feature: "sent_len_sd",
        unit: Unit::Number,
        above: "Sentence length varies more than the author's. Pull the outliers toward the middle.",
        below: "Sentence length varies less than the author's. Break up some long sentences and let others run to three or four words.",
    },
    Rule {
        feature: "sent_len_mean",
        unit: Unit::Number,
        above: "Sentences run longer than the author's. Split some of the compound ones.",
        below: "Sentences run shorter than the author's. Join some that belong together.",
    },
    Rule {
        feature: "sent_len_median",
        unit: Unit::Number,
        above: "The typical sentence is longer than the author's. Trim the middle-sized ones, not only the longest.",
        below: "The typical sentence is shorter than the author's. Let the ordinary ones carry a little more.",
    },
    Rule {
        feature: "sent_len_p10",
        unit: Unit::Number,
        above: "Even the short sentences here are longer than the author's. Cut a few down to a handful of words.",
        below: "The shortest sentences are shorter than the author's. Fold some into their neighbours.",
    },
    Rule {
        feature: "sent_len_p90",
        unit: Unit::Number,
        above: "The longest sentences run longer than the author's. Split them.",
        below: "The longest sentences are shorter than the author's. Let a few run on.",
    },
    Rule {
        feature: "sent_len_iqr",
        unit: Unit::Number,
        above: "Sentence lengths are spread wider than the author's. Bring more of them near the middle.",
        below: "Sentence lengths cluster more tightly than the author's. Make some ordinary sentences shorter and others longer.",
    },
    Rule {
        feature: "short_sent_rate",
        unit: Unit::Sentences,
        above: "More very short sentences than the author writes. Join some to their neighbours.",
        below: "The author drops under six words more often than this. Add some short sentences.",
    },
    Rule {
        feature: "long_sent_rate",
        unit: Unit::Sentences,
        above: "More sentences over 25 words than the author writes. Split some.",
        below: "The author goes past 25 words more often than this. Join some sentences.",
    },
    Rule {
        feature: "short_after_long_rate",
        unit: Unit::Sentences,
        above: "A short sentence follows a long one more often than in the author's writing. Vary the pattern.",
        below: "The author follows a long sentence with a very short one more often than this. Try it where a point needs to land.",
    },
    Rule {
        feature: "para_len_mean",
        unit: Unit::Number,
        above: "Paragraphs run longer than the author's. Break them.",
        below: "Paragraphs run shorter than the author's. Join the ones that share a point.",
    },
    Rule {
        feature: "single_sent_para_rate",
        unit: Unit::Paragraphs,
        above: "More one-sentence paragraphs than the author writes. Fold some into their neighbours.",
        below: "The author sets a single sentence on its own more often than this. Give a key line its own paragraph.",
    },
    Rule {
        feature: "comma_per_1k",
        unit: Unit::Per1k,
        above: "More commas than the author uses. Some of these clauses want to be separate sentences.",
        below: "Fewer commas than the author uses. Their sentences carry more clauses and asides.",
    },
    Rule {
        feature: "comma_per_sentence",
        unit: Unit::Number,
        above: "Sentences carry more commas than the author's. Split some into separate statements.",
        below: "Sentences carry fewer commas than the author's. Let some hold another clause.",
    },
    Rule {
        feature: "semicolon_per_1k",
        unit: Unit::Per1k,
        above: "More semicolons than the author uses. Use a period or a comma.",
        below: "The author uses semicolons more than this. Join two related sentences with one.",
    },
    Rule {
        feature: "colon_per_1k",
        unit: Unit::Per1k,
        above: "More colons than the author uses. Run the thought on, or start a new sentence.",
        below: "The author uses colons more than this. Set up a point or a list with one.",
    },
    Rule {
        feature: "exclamation_per_1k",
        unit: Unit::Per1k,
        above: "More exclamation marks than the author uses. Use periods.",
        below: "The author uses exclamation marks more than this.",
    },
    Rule {
        feature: "question_per_1k",
        unit: Unit::Per1k,
        above: "More question marks than the author uses. Turn some questions into statements.",
        below: "The author uses question marks more than this. Ask the question instead of describing it.",
    },
    Rule {
        feature: "paren_per_1k",
        unit: Unit::PairsPer1k,
        above: "More asides in parentheses than the author writes. Cut them or work them into the sentence.",
        below: "The author puts asides in parentheses more than this.",
    },
    Rule {
        feature: "dash_per_1k",
        unit: Unit::Per1k,
        above: "Cut dashes. Use a period, a comma or a semicolon instead.",
        below: "The author uses dashes more than this, for asides and for the turn in a sentence.",
    },
    Rule {
        feature: "ellipsis_per_1k",
        unit: Unit::Per1k,
        above: "More ellipses than the author uses. Finish the sentence.",
        below: "The author trails off with an ellipsis more than this.",
    },
    Rule {
        feature: "quote_per_1k",
        unit: Unit::PairsPer1k,
        above: "More quotation marks than the author uses. Paraphrase, and drop scare quotes.",
        below: "The author quotes more than this. Give the words people actually said.",
    },
    Rule {
        feature: "oxford_comma_rate",
        unit: Unit::Preference,
        above: "The draft puts a comma before the last item of a list. The author usually leaves it out: \"a, b and c\".",
        below: "The draft leaves out the comma before the last item of a list. The author usually writes it: \"a, b, and c\".",
    },
    Rule {
        feature: "numeral_rate",
        unit: Unit::Preference,
        above: "The draft writes numbers as digits. The author usually spells them out.",
        below: "The draft spells numbers out. The author usually writes digits.",
    },
    Rule {
        feature: "curly_quote_pref",
        unit: Unit::Preference,
        above: "The draft types curly quotes. The author usually types straight ones.",
        below: "The draft types straight quotes. The author usually types curly ones.",
    },
    Rule {
        feature: "em_dash_pref",
        unit: Unit::Preference,
        above: "The draft types dashes as —. The author usually types --.",
        below: "The draft types dashes as --. The author usually types —.",
    },
    Rule {
        feature: "hedge_booster_ratio",
        unit: Unit::Preference,
        above: "The draft hedges more than it asserts. The author leans the other way: swap a few of perhaps, might and somewhat for a plain claim.",
        below: "The draft asserts more than it hedges. The author leans the other way: soften a few of clearly, definitely and always.",
    },
    Rule {
        feature: "allcaps_per_1k",
        unit: Unit::Per1k,
        above: "More words in capitals than the author uses. Spell out acronyms and drop capitals used for emphasis.",
        below: "The author writes words in capitals, acronyms included, more than this.",
    },
    Rule {
        feature: "heading_per_1k",
        unit: Unit::Per1k,
        above: "More headings than the author uses. Let the paragraphs carry the structure.",
        below: "The author uses headings more than this. Divide the piece with a few.",
    },
    Rule {
        feature: "list_item_per_1k",
        unit: Unit::Per1k,
        above: "More list items than the author writes. Turn lists into sentences.",
        below: "The author uses lists more than this. Set out parallel points as one.",
    },
    Rule {
        feature: "emphasis_per_1k",
        unit: Unit::Per1k,
        above: "More bold and italics than the author uses. Let the wording carry the stress.",
        below: "The author uses bold and italics more than this. Mark the words that carry the stress.",
    },
    Rule {
        feature: "contraction_rate",
        unit: Unit::Per1k,
        above: "More contractions than the author uses. Spell some out.",
        below: "Use contractions. The author writes don't, it's and we're more than this.",
    },
    Rule {
        feature: "passive_per_1k",
        unit: Unit::Per1k,
        above: "Rewrite passive constructions as active. Name who did the thing.",
        below: "The author uses the passive more than this. Use it where who did the thing does not matter.",
    },
    Rule {
        feature: "nominalization_per_1k",
        unit: Unit::Per1k,
        above: "More nouns built from verbs (-tion, -ment, -ity) than the author uses. Turn some back: 'the implementation of X' becomes 'implementing X'.",
        below: "The author uses abstract nouns (-tion, -ment, -ity) more than this. Name the idea instead of narrating the action.",
    },
    Rule {
        feature: "modal_per_1k",
        unit: Unit::Per1k,
        above: "More can, could, should and would than the author writes. State it outright.",
        below: "The author writes can, could, should and would more than this.",
    },
    Rule {
        feature: "expletive_per_1k",
        unit: Unit::Per1k,
        above: "More sentences built on 'there is' and 'it is' than the author writes. Start with the real subject.",
        below: "The author uses 'there is' and 'it is' more than this.",
    },
    Rule {
        feature: "adj_rate",
        unit: Unit::Tokens,
        above: "More adjectives than the author uses. Cut the ones the noun does not need.",
        below: "The author uses adjectives more than this. Describe a little more.",
    },
    Rule {
        feature: "adv_rate",
        unit: Unit::Tokens,
        above: "More adverbs than the author uses. Cut them or find a stronger verb.",
        below: "The author uses adverbs more than this.",
    },
    Rule {
        feature: "conj_rate",
        unit: Unit::Tokens,
        above: "More and, or and but than the author uses. Split some of the joined phrases.",
        below: "The author joins things with and, or and but more than this.",
    },
    Rule {
        feature: "pron_1sg_per_1k",
        unit: Unit::Per1k,
        above: "More I, me and my than the author writes. Make the subject something else.",
        below: "The author writes I, me and my more than this. Put yourself in it.",
    },
    Rule {
        feature: "pron_1pl_per_1k",
        unit: Unit::Per1k,
        above: "More we, us and our than the author writes. Say who, or drop it.",
        below: "The author writes we, us and our more than this.",
    },
    Rule {
        feature: "pron_2nd_per_1k",
        unit: Unit::Per1k,
        above: "The draft addresses the reader as 'you' more than the author does.",
        below: "The author addresses the reader as 'you' more than this.",
    },
    Rule {
        feature: "pron_3rd_per_1k",
        unit: Unit::Per1k,
        above: "More he, she, it and they than the author writes. Name the person or thing again.",
        below: "The author writes he, she, it and they more than this. Use a pronoun instead of repeating the noun.",
    },
    Rule {
        feature: "sent_open_conj_rate",
        unit: Unit::Sentences,
        above: "More sentences open with And, But or Or than the author's do. Drop some of the openers.",
        below: "The author opens sentences with And or But more than this.",
    },
    Rule {
        feature: "sent_open_subject_rate",
        unit: Unit::Sentences,
        above: "More sentences open straight on their subject than the author's do. Open some with a time, a place or a condition.",
        below: "The author opens straight on the subject more than this. Cut some lead-ins.",
    },
    Rule {
        feature: "subordinator_per_sentence",
        unit: Unit::Number,
        above: "More which, because and although clauses than the author writes. Make some of them sentences.",
        below: "The author uses which, because and although clauses more than this. Join a reason to its claim.",
    },
    Rule {
        feature: "fragment_rate",
        unit: Unit::Sentences,
        above: "More sentences without a verb than the author writes. Complete some.",
        below: "The author writes fragments, sentences with no verb, more than this. Let one or two stand.",
    },
    Rule {
        feature: "question_sent_rate",
        unit: Unit::Sentences,
        above: "More questions than the author asks. Answer some outright.",
        below: "The author asks questions more than this. Use one to turn the argument.",
    },
    Rule {
        feature: "imperative_sent_rate",
        unit: Unit::Sentences,
        above: "More sentences tell the reader what to do than the author's do. Describe instead.",
        below: "The author gives direct instructions more than this.",
    },
    Rule {
        feature: "transition_per_1k",
        unit: Unit::Per1k,
        above: "More connectives (however, therefore, moreover) than the author uses. Just start the next sentence.",
        below: "The author signposts with connectives (however, therefore) more than this.",
    },
    Rule {
        feature: "discourse_opener_rate",
        unit: Unit::Sentences,
        above: "More conversational openers (Look, Honestly, So) than the author uses. Cut some.",
        below: "The author opens sentences conversationally (Look, Honestly, So) more than this.",
    },
    Rule {
        feature: "hedge_per_1k",
        unit: Unit::Per1k,
        above: "Cut hedges such as might, perhaps and somewhat. The author uses them less.",
        below: "The author hedges more than this, with words such as might, perhaps and somewhat.",
    },
    Rule {
        feature: "booster_per_1k",
        unit: Unit::Per1k,
        above: "More intensifiers (clearly, absolutely, definitely) than the author uses. Cut some.",
        below: "The author uses intensifiers (clearly, absolutely, definitely) more than this.",
    },
    Rule {
        feature: "mean_word_len",
        unit: Unit::Number,
        above: "Words run longer than the author's. Prefer the plainer synonym.",
        below: "Words run shorter than the author's. Choose the more exact word where it is longer.",
    },
    Rule {
        feature: "long_word_rate",
        unit: Unit::Words,
        above: "More words of seven letters or longer than the author uses. Prefer the shorter one.",
        below: "The author uses words of seven letters or longer more than this.",
    },
    Rule {
        feature: "polysyllable_rate",
        unit: Unit::Words,
        above: "More words of three syllables or longer than the author uses. Prefer the plainer one.",
        below: "The author uses words of three syllables or longer more than this.",
    },
    Rule {
        feature: "latinate_per_1k",
        unit: Unit::Per1k,
        above: "The vocabulary is more Latinate than the author's. Prefer 'use' to 'utilisation', 'start' to 'commencement'.",
        below: "The vocabulary is less Latinate than the author's. A more formal word fits in places.",
    },
];

/// Measurements a writer cannot act on directly. They follow from the subject or
/// from choices other rules name, so they are reported and never instructed.
const MEASUREMENTS: &[(&str, &str)] = &[
    ("mattr_100", "Variety of vocabulary"),
    ("mtld", "Range of vocabulary"),
    ("yules_k", "Repetition of vocabulary"),
    ("hapax_rate", "Share of words used once"),
    ("syllables_per_word", "Average syllables per word"),
    ("noun_rate", "Share of nouns"),
    ("verb_rate", "Share of verbs"),
    ("pron_rate", "Share of pronouns"),
    ("prep_rate", "Share of prepositions"),
    ("possessive_per_1k", "Rate of possessives"),
    ("code_per_1k", "Amount of code"),
    ("url_per_1k", "Number of links"),
];

fn find(feature: &str) -> Option<&'static Rule> {
    RULES.iter().find(|r| r.feature == feature)
}

/// Enough digits to compare, and no more.
fn num(x: f64) -> String {
    let s = match x.abs() {
        a if a >= 99.95 => format!("{x:.0}"),
        a if a >= 0.95 => format!("{x:.1}"),
        _ => format!("{x:.2}"),
    };
    match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => s,
    }
}

/// Draft and author each clearly lean, in opposite directions. One case in
/// either direction moves the value 0.17 from the middle.
fn opposed(d: &FeatureDeviation) -> bool {
    let lean = |x: f64| if (x - 0.5).abs() < 0.1 { 0.0 } else { (x - 0.5).signum() };
    lean(d.yours) * lean(d.author_mean) < 0.0
}

/// Expresses the gap in terms the writer can count, not in sigmas.
fn magnitude(d: &FeatureDeviation, unit: &Unit, words: u64) -> String {
    let share = |of: &str| {
        let pct = |x: f64| num(x * 100.0);
        if d.yours == 0.0 {
            format!("none in this draft, {}% of {of} in the author's writing", pct(d.author_mean))
        } else {
            format!("{}% of {of} here, {}% in the author's writing", pct(d.yours), pct(d.author_mean))
        }
    };
    let per_1k = |each: f64| {
        let gap = (d.yours - d.author_mean).abs() / each;
        let more = if d.direction == "above" { "fewer" } else { "more" };
        let by = match gap {
            g if g >= 0.95 => format!("{g:.0} {more}"),
            g if g >= 0.05 => format!("{g:.1} {more}"),
            _ => format!("slightly {more}"),
        };
        let here = (gap * words as f64 / 1000.0).round();
        let mut out = format!("{by} per 1,000 words");
        if here >= 1.0 {
            out += &format!(", about {here:.0} in a draft this long");
        }
        if d.yours == 0.0 {
            out = format!("none in this draft; {out}");
        }
        out
    };
    match unit {
        Unit::Per1k => per_1k(1.0),
        Unit::PairsPer1k => per_1k(2.0),
        Unit::Sentences => share("sentences"),
        Unit::Paragraphs => share("paragraphs"),
        Unit::Words => share("words"),
        Unit::Tokens => share("words and punctuation marks"),
        Unit::Preference | Unit::Number => format!(
            "{} here; the author averages {}, usually {} to {}",
            num(d.yours),
            num(d.author_mean),
            num(d.author_range[0]),
            num(d.author_range[1])
        ),
    }
}

/// The rule for a deviation worth an instruction, if there is one.
fn instruction(d: &FeatureDeviation) -> Option<&'static Rule> {
    find(&d.feature).filter(|r| !matches!(r.unit, Unit::Preference) || opposed(d))
}

/// What to do about one deviation, or what it measures when nothing can be done
/// about it directly.
pub fn fix_for(d: &FeatureDeviation, words: u64) -> String {
    let above = d.direction == "above";
    if d.z.abs() < 1.0 {
        let mag = magnitude(d, &Unit::Number, words);
        return format!("Within the author's usual variation: nothing to change ({mag}).");
    }
    if let Some(r) = instruction(d) {
        let advice = if above { r.above } else { r.below };
        return match r.unit {
            Unit::Preference => advice.to_string(),
            _ => format!("{advice} ({})", magnitude(d, &r.unit, words)),
        };
    }
    let mag = magnitude(d, &Unit::Number, words);
    if find(&d.feature).is_some() {
        return format!("No clear difference from the author's habit: nothing to change ({mag}).");
    }
    match MEASUREMENTS.iter().find(|(f, _)| *f == d.feature) {
        Some((_, name)) => format!(
            "{name} is {} than in the author's writing. This is a measurement, not something to edit directly ({mag}).",
            if above { "higher" } else { "lower" }
        ),
        None => format!(
            "{} {} toward the author's level ({mag}).",
            if above { "Reduce" } else { "Increase" },
            d.feature.replace('_', " ")
        ),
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
        // Within two sigmas is the author's own variation.
        if d.z.abs() < 2.0 || instruction(d).is_none() {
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
    fn every_interpretable_feature_is_an_instruction_or_a_measurement() {
        let columns: Vec<_> = crate::features::interpretable().collect();
        for (_, c) in &columns {
            let rules: Vec<_> = RULES.iter().filter(|r| r.feature == c.name).collect();
            let measured = MEASUREMENTS.iter().filter(|(f, _)| *f == c.name).count();
            assert_eq!(rules.len() + measured, 1, "{}", c.name);
            for text in rules.iter().flat_map(|r| [r.above, r.below]) {
                assert!(text.len() > 20, "{}: {text}", c.name);
                let lower = text.to_lowercase();
                assert!(!lower.contains("never") && !lower.contains("ever goes"), "{text}");
            }
            let d = dev(&c.name, c.family.as_str(), 0.9, 0.1, 4.0);
            assert_eq!(next_actions(&[d], 1000, 5).len(), rules.len(), "{}", c.name);
        }
        assert_eq!(columns.len(), RULES.len() + MEASUREMENTS.len(), "a rule for no feature");
    }

    #[test]
    fn a_feature_neither_uses_gets_no_instruction() {
        let f = fix_for(&dev("semicolon_per_1k", "punctuation", 0.0, 0.0, 0.0), 1000);
        assert!(f.contains("nothing to change"), "{f}");
    }

    #[test]
    fn none_is_said_only_of_a_draft_with_none() {
        for (feature, some) in [("question_sent_rate", 0.02), ("semicolon_per_1k", 0.5)] {
            let fix = |yours| fix_for(&dev(feature, "discourse", yours, 4.0 * some, -3.0), 1000);
            assert!(fix(0.0).contains("none in this draft"), "{}", fix(0.0));
            assert!(!fix(some).contains("none"), "{}", fix(some));
        }
    }

    #[test]
    fn rates_read_as_a_count_per_thousand_words() {
        let f = fix_for(&dev("semicolon_per_1k", "punctuation", 5.1, 2.0, 3.0), 2000);
        assert!(f.contains("(3 fewer per 1,000 words, about 6 in a draft this long)"), "{f}");
        let f = fix_for(&dev("paren_per_1k", "punctuation", 2.0, 8.0, -3.0), 300);
        assert!(f.contains("(3 more per 1,000 words, about 1 in"), "two marks are one aside: {f}");
        let f = fix_for(&dev("question_sent_rate", "discourse", 0.02, 0.1, -3.0), 300);
        assert!(f.contains("2% of sentences here, 10% in the author's writing"), "{f}");
    }

    #[test]
    fn a_habit_with_too_little_evidence_is_not_an_instruction() {
        // 0.5 is a draft with no quotes; 0.97 is the author's own habit with more cases.
        for yours in [0.5, 0.97] {
            let d = dev("curly_quote_pref", "structure", yours, 0.83, 5.0 * (yours - 0.83_f64).signum());
            assert!(next_actions(std::slice::from_ref(&d), 1000, 5).is_empty());
            assert!(fix_for(&d, 1000).starts_with("No clear difference"));
        }
        let d = dev("curly_quote_pref", "structure", 0.33, 0.83, -5.0);
        assert_eq!(next_actions(&[d], 1000, 5).len(), 1);
    }

    #[test]
    fn deviations_inside_the_authors_range_produce_no_instruction() {
        let devs = vec![dev("comma_per_1k", "punctuation", 41.0, 40.0, 0.4)];
        assert!(next_actions(&devs, 1000, 5).is_empty());
        assert!(next_actions(&[dev("dash_per_1k", "punctuation", 9.0, 4.0, 1.9)], 1000, 5).is_empty());
    }
}
