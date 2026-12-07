//! Fixed vocabularies.
//!
//! These lists are part of the feature schema: changing one changes
//! `schema_version()` and invalidates stored vectors, which is correct — a
//! profile built against a different word list is not comparable.

/// The function-word signature (§6.2).
///
/// Articles, prepositions, conjunctions, pronouns, auxiliaries, determiners and
/// particles. These carry almost no topical content and are produced largely
/// below the level of conscious choice, which is exactly why they are the
/// backbone of authorship attribution and why Burrows's Delta works at all.
/// Someone can decide to write about a different subject; they do not decide
/// how often they reach for "of" versus "'s".
pub const FUNCTION_WORDS: &[&str] = &[
    "a", "about", "above", "across", "after", "again", "against", "all", "almost", "alone",
    "along", "already", "also", "although", "always", "am", "among", "an", "and", "another",
    "any", "anybody", "anyone", "anything", "anyway", "are", "around", "as", "at", "away",
    "back", "be", "became", "because", "become", "been", "before", "behind", "being", "below",
    "beneath", "beside", "besides", "between", "beyond", "both", "but", "by", "can", "cannot",
    "could", "did", "do", "does", "doing", "done", "down", "during", "each", "either", "else",
    "enough", "even", "ever", "every", "everybody", "everyone", "everything", "except", "far",
    "few", "for", "from", "further", "get", "gets", "getting", "got", "had", "has", "have",
    "having", "he", "hence", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "however", "i", "if", "in", "indeed", "inside", "instead", "into", "is", "it", "its",
    "itself", "just", "least", "less", "let", "like", "little", "many", "may", "maybe", "me",
    "meanwhile", "might", "mine", "more", "moreover", "most", "much", "must", "my", "myself",
    "near", "nearly", "neither", "never", "nevertheless", "next", "no", "nobody", "none",
    "nor", "not", "nothing", "now", "of", "off", "often", "on", "once", "one", "only", "onto",
    "or", "other", "others", "otherwise", "ought", "our", "ours", "ourselves", "out", "outside",
    "over", "own", "past", "per", "perhaps", "quite", "rather", "really", "same", "seem",
    "seems", "several", "shall", "she", "should", "similarly", "since", "so", "some",
    "somebody", "somehow", "someone", "something", "sometimes", "somewhat", "somewhere",
    "still", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "thence", "there", "therefore", "these", "they", "this", "those", "though", "through",
    "throughout", "thus", "till", "to", "together", "too", "toward", "towards", "under",
    "unless", "unlike", "until", "up", "upon", "us", "used", "very", "was", "we", "well",
    "were", "what", "whatever", "when", "whenever", "where", "whereas", "wherever", "whether",
    "which", "while", "who", "whoever", "whom", "whose", "why", "will", "with", "within",
    "without", "would", "yet", "you", "your", "yours", "yourself", "yourselves",
];

/// PTB tags, in the tagger's own id order (§13.2). Fixed here rather than read
/// from the model so that the feature schema does not depend on a retrain.
pub const PTB_TAGS: &[&str] = &[
    "$", "''", ",", "-LRB-", "-RRB-", ".", ":", "ADD", "AFX", "CC", "CD", "DT", "EX", "FW",
    "GW", "HYPH", "IN", "JJ", "JJR", "JJS", "LS", "MD", "NFP", "NN", "NNP", "NNPS", "NNS",
    "PDT", "POS", "PRP", "PRP$", "RB", "RBR", "RBS", "RP", "SYM", "TO", "UH", "VB", "VBD",
    "VBG", "VBN", "VBP", "VBZ", "WDT", "WP", "WP$", "WRB", "``",
];

/// Softeners. A high hedge rate against a low booster rate is a recognisable
/// stance, and the ratio is more characteristic than either alone (§6.7).
pub const HEDGES: &[&str] = &[
    "apparently", "arguably", "assume", "assuming", "basically", "generally", "largely",
    "likely", "maybe", "might", "mostly", "often", "perhaps", "possibly", "presumably",
    "probably", "quite", "rather", "reportedly", "roughly", "seemingly", "seems", "somewhat",
    "sort", "kind", "suggest", "suggests", "suppose", "tends", "typically", "usually",
    "essentially", "relatively", "fairly", "slightly", "occasionally", "sometimes", "unclear",
];

/// Intensifiers and certainty markers.
pub const BOOSTERS: &[&str] = &[
    "absolutely", "always", "certainly", "clearly", "completely", "definitely", "entirely",
    "essential", "every", "exactly", "extremely", "hugely", "immensely", "indeed", "must",
    "never", "obviously", "particularly", "perfectly", "precisely", "profoundly", "really",
    "remarkably", "strongly", "surely", "totally", "truly", "undeniably", "undoubtedly",
    "utterly", "vastly", "very", "wholly", "incredibly", "massively", "genuinely",
];

/// Connectives. People carry a small, repeated, highly personal set of these,
/// which is why the inventory is measured as a distribution rather than a count.
pub const TRANSITIONS: &[&str] = &[
    "accordingly", "additionally", "afterwards", "also", "alternatively", "anyway",
    "besides", "consequently", "conversely", "finally", "first", "firstly", "further",
    "furthermore", "hence", "however", "instead", "likewise", "meanwhile", "moreover",
    "nevertheless", "nonetheless", "otherwise", "regardless", "second", "secondly",
    "similarly", "specifically", "still", "subsequently", "then", "therefore", "though",
    "thus", "ultimately", "yet",
];

/// Sentence openers that mark a conversational register.
pub const DISCOURSE_OPENERS: &[&str] = &[
    "look", "listen", "honestly", "frankly", "obviously", "basically", "anyway", "so",
    "well", "right", "okay", "ok", "sure", "yes", "no", "actually", "again", "now",
];

/// Latinate suffixes, as a proxy for register: Latinate vocabulary reads as
/// formal or academic, Germanic as plain or direct (§6.1).
pub const LATINATE_SUFFIXES: &[&str] = &[
    "tion", "sion", "ment", "ity", "ance", "ence", "ize", "ise", "ate", "ous", "ive", "ficat",
];

/// Forms of "be" and "get", for passive detection (§6.4).
pub const BE_FORMS: &[&str] = &[
    "be", "am", "is", "are", "was", "were", "been", "being", "get", "got", "gets", "getting",
];

/// Words that open a subordinate clause. Those that are as often prepositions
/// ("after", "as", "before", "since") are left out.
pub const SUBORDINATORS: &[&str] = &[
    "although", "because", "if", "lest", "that", "though", "unless", "whereas", "whether", "while",
];

pub const NUMBER_WORDS: &[&str] = &[
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand",
];

/// "Last year, sales and profits fell" is an adverbial, not a series.
pub const TIME_NOUNS: &[&str] = &[
    "yesterday", "today", "tomorrow", "tonight", "morning", "afternoon", "evening", "night", "day",
    "week", "month", "year", "time", "spring", "summer", "autumn", "fall", "winter",
];

pub const FIRST_SINGULAR: &[&str] = &["i", "me", "my", "mine", "myself"];
pub const FIRST_PLURAL: &[&str] = &["we", "us", "our", "ours", "ourselves"];
pub const SECOND_PERSON: &[&str] = &["you", "your", "yours", "yourself", "yourselves"];
pub const THIRD_PERSON: &[&str] = &[
    "he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs", "it", "its",
];

/// Every list that is not itself a block of named columns, for `schema_version`.
pub(super) const LEXICONS: &[&[&str]] = &[
    HEDGES,
    BOOSTERS,
    TRANSITIONS,
    DISCOURSE_OPENERS,
    LATINATE_SUFFIXES,
    BE_FORMS,
    SUBORDINATORS,
    NUMBER_WORDS,
    TIME_NOUNS,
    FIRST_SINGULAR,
    FIRST_PLURAL,
    SECOND_PERSON,
    THIRD_PERSON,
];
