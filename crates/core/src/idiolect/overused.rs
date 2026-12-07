//! Words and phrases that machine-written drafts lean on.
//!
//! Only ever compared with one author's habits: plenty of people write "pivotal",
//! so finding one of these says nothing about who or what wrote a text.

use std::collections::HashMap;

/// One habit per entry, its forms separated by `|`, the first naming it in the
/// stored profile. Forms are as the tokenizer leaves them: lowercase, clitics
/// split off ("today 's"), five tokens at most. A hyphenated form also stands
/// for the same words without hyphens.
pub(super) const ENTRIES: &[&str] = &[
    "delve|delves|delved|delving",
    "tapestry|tapestries",
    "testament to",
    "worth noting",
    "important to note",
    "seamless|seamlessly",
    "leverage|leverages|leveraged|leveraging",
    "pivotal",
    "underscore|underscores|underscored|underscoring",
    "multifaceted|multi-faceted",
    "today 's world|today 's digital|today 's society",
    "fast-paced",
    "ever-evolving|ever-changing",
    "landscape of|digital landscape|competitive landscape",
    "realm|realms",
    "embark|embarks|embarked|embarking",
    "foster a|foster an|fosters a|fosters an|fostering",
    "harness the|harnesses the|harnessed the|harnessing the",
    "unlock the|unlocks the|unlocking the|unlock your|unlocking your",
    "unleash|unleashes|unleashed|unleashing",
    "elevate|elevates|elevated|elevating",
    "empower|empowers|empowered|empowering|empowerment",
    "streamline|streamlines|streamlined|streamlining",
    "optimize|optimizes|optimized|optimizing|optimise|optimises|optimised|optimising",
    "utilize|utilizes|utilized|utilizing|utilise|utilises|utilised|utilising",
    "facilitate|facilitates|facilitated|facilitating",
    "bolster|bolsters|bolstered|bolstering",
    "garner|garners|garnered|garnering",
    "showcase|showcases|showcased|showcasing",
    "spearhead|spearheads|spearheaded|spearheading",
    "navigate the|navigates the|navigated the|navigating the",
    "illuminate|illuminates|illuminated|illuminating",
    "elucidate|elucidates|elucidated|elucidating",
    "encompass|encompasses|encompassed|encompassing",
    "exemplify|exemplifies|exemplified|exemplifying",
    "resonate|resonates|resonated|resonating",
    "captivate|captivates|captivated|captivating",
    "transcend|transcends|transcended|transcending",
    "revolutionize|revolutionizes|revolutionized|revolutionizing|revolutionise|revolutionises|revolutionised|revolutionising",
    "intertwine|intertwines|intertwined|intertwining",
    "interplay",
    "intricate|intricately|intricacy|intricacies",
    "nuanced",
    "holistic|holistically",
    "robust|robustly|robustness",
    "comprehensive|comprehensively",
    "meticulous|meticulously",
    "vibrant|vibrantly",
    "bustling",
    "nestled",
    "crucial|crucially",
    "paramount",
    "indispensable",
    "invaluable",
    "transformative",
    "groundbreaking|ground-breaking",
    "cutting-edge",
    "state-of-the-art",
    "game-changer|game-changers|game-changing",
    "unparalleled",
    "unwavering",
    "profound|profoundly",
    "enduring",
    "ever-present",
    "timeless",
    "noteworthy",
    "commendable",
    "compelling|compellingly",
    "actionable",
    "data-driven",
    "user-friendly",
    "thought-provoking",
    "awe-inspiring",
    "innovative|innovatively",
    "dynamic|dynamically",
    "synergy|synergies|synergistic",
    "paradigm|paradigms",
    "cornerstone|cornerstones",
    "linchpin|linchpins",
    "beacon|beacons",
    "catalyst|catalysts",
    "roadmap|roadmaps",
    "best practices|best practice",
    "key takeaway|key takeaways",
    "deep-dive|deep-dives",
    "dive into|dives into|dove into|diving into",
    "dive deeper|dives deeper|diving deeper",
    "myriad",
    "plethora",
    "array of",
    "rich history|rich tradition",
    "a wealth of",
    "a vital role|a key role|a significant role|a central role",
    "stands as a|stand as a|serves as a|serve as a|served as a|serving as a",
    "a sense of",
    "at its core",
    "at the heart of",
    "forefront",
    "the intersection of",
    "in an era|in an age where",
    "in a world where",
    "in conclusion",
    "in summary",
    "in essence",
    "ultimately",
    "furthermore",
    "moreover",
    "additionally",
    "notably",
    "arguably",
    "undeniable|undeniably",
    "undoubtedly",
    "not just about|n't just about|not merely about",
    "when it comes to",
    "whether you 're a|whether you 're an|whether you are a|whether you are an",
    "look no further",
    "rest assured",
    "pave the way|paves the way|paved the way|paving the way",
    "test of time",
    "push the boundaries|pushes the boundaries|pushed the boundaries|pushing the boundaries",
    "strike a balance|strikes a balance|striking a balance|struck a balance",
    "shed light on|sheds light on|shedding light on",
    "double-edged sword",
    "delicate balance|delicate dance",
    "valuable insights|valuable insight",
    "lasting impact|lasting impression",
    "stark reminder|poignant reminder|powerful reminder",
    "hope this helps|hope this email finds you",
    "only time will tell",
];

pub(super) fn name(entry: &str) -> &str {
    entry.split('|').next().unwrap_or(entry)
}

/// How often each form of `entry` occurs among these n-grams.
pub(super) fn uses<'a>(
    entry: &'a str,
    ngrams: &'a HashMap<String, u32>,
) -> impl Iterator<Item = (String, u32)> + 'a {
    forms(entry).filter_map(|f| ngrams.get(&f).map(|n| (f, *n)))
}

fn forms(entry: &str) -> impl Iterator<Item = String> + '_ {
    entry.split('|').flat_map(|f| {
        let open = f.contains('-').then(|| f.replace('-', " "));
        std::iter::once(f.to_string()).chain(open)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_use_is_counted_twice() {
        let forms: Vec<String> = ENTRIES.iter().flat_map(|e| forms(e)).collect();
        for (i, f) in forms.iter().enumerate() {
            let padded = format!(" {f} ");
            for (j, g) in forms.iter().enumerate() {
                assert!(i == j || !padded.contains(&format!(" {g} ")), "'{f}' contains '{g}'");
            }
        }
    }

    #[test]
    fn every_form_is_one_the_tokenizer_can_produce() {
        for f in ENTRIES.iter().flat_map(|e| forms(e)) {
            let tokens = crate::segment::tokenize(&super::super::readable(&f));
            assert_eq!(tokens.join(" "), f);
            assert!(tokens.len() <= crate::phrases::MAX_N, "{f}");
        }
    }
}
