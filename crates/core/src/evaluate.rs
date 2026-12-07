//! Book-group holdout: no held-out work contributes to its author's training.
//! This evaluates a fixed cosine-distance baseline, not calibrated probabilities.
use crate::{
    background::Background,
    calibrate::LeaveOneOut,
    error::{Error, Result},
    features, score,
    store::{
        manifest::{DocRecord, Filter},
        vectors::Vectors,
        Store,
    },
};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};

#[derive(Serialize)]
pub struct Evaluation {
    pub schema: &'static str,
    pub measure: &'static str,
    pub register: String,
    pub limitations: Vec<String>,
    pub books: Vec<BookResult>,
    pub macro_book_accuracy: Option<f64>,
    pub confusion: BTreeMap<String, BTreeMap<String, usize>>,
}
#[derive(Serialize)]
pub struct BookResult {
    pub author: String,
    pub group: String,
    pub test_documents: usize,
    pub training_documents: usize,
    pub training_words: u64,
    pub accuracy: Option<f64>,
    pub skipped_reason: Option<String>,
}
struct Corpus {
    name: String,
    docs: Vec<DocRecord>,
    groups: BTreeMap<String, String>,
    vectors: Vectors,
}

fn training(
    c: &Corpus,
    held_author: &str,
    held_group: &str,
    hashes: &HashSet<&str>,
) -> Vec<DocRecord> {
    c.docs
        .iter()
        .filter(|d| {
            !hashes.contains(d.sha.as_str())
                && !(c.name == held_author && c.groups.get(&d.sha).is_some_and(|g| g == held_group))
        })
        .cloned()
        .collect()
}

pub fn groups(st: &Store, names: &[String], register: &str) -> Result<Evaluation> {
    if register == "auto" {
        return Err(Error::Unsupported(
            "group evaluation requires an explicit register or 'whole'".into(),
        ));
    }
    let unique: HashSet<_> = names.iter().collect();
    if unique.len() != names.len() || names.len() < 2 {
        return Err(Error::Unsupported(
            "provide at least two distinct author profiles".into(),
        ));
    }
    let bg = Background::load(st.root())?;
    let mut corpora = Vec::new();
    for name in names {
        let ps = st.open_profile(name)?;
        let (since, until) = crate::profile::load(&ps)?.map_or((None, None), |p| (p.since, p.until));
        let docs = ps.manifest.list(&Filter {
            since,
            until,
            tag: (register != "whole").then(|| register.to_string()),
            include_short: false,
        })?;
        if docs.is_empty() {
            return Err(Error::Unsupported(format!(
                "{name} has no scored documents in register {register}"
            )));
        }
        let mut groups = BTreeMap::new();
        for d in &docs {
            let group = ps
                .manifest
                .meta(&format!("group:{}", d.sha))?
                .filter(|g| !g.trim().is_empty())
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "{name}: {} has no book group; supply group metadata using --batch",
                        d.title
                    ))
                })?;
            groups.insert(d.sha.clone(), group);
        }
        let vectors = Vectors::load(
            &ps.vectors_path(),
            features::schema_version(),
            features::N_FEATURES,
        )?;
        corpora.push(Corpus {
            name: name.clone(),
            docs,
            groups,
            vectors,
        });
    }
    let mut out = Evaluation { schema: "voice_analyzer.group_evaluation/1", measure: "fixed_background_standardized_delta_cosine_nearest_author", register: register.into(),
        limitations: vec!["Evaluates a fixed distance baseline, not the 0–100 calibration or an authorship probability.".into(),
        "All chapters of the test work are excluded from its author's training; exact test duplicates are excluded from every rival. Related editions must share a group identifier.".into(),
        "Rivals use their remaining corpus. Books receive equal weight in macro accuracy; training centroids remain word-weighted. A single-book author cannot be evaluated as a target.".into()],
        books: Vec::new(), macro_book_accuracy: None, confusion: BTreeMap::new() };
    out.limitations.extend(bg.adequacy());
    for c in &corpora {
        let groups: std::collections::BTreeSet<_> = c.groups.values().collect();
        for group in groups {
            let test: Vec<_> = c
                .docs
                .iter()
                .filter(|d| c.groups.get(&d.sha) == Some(group))
                .collect();
            let hashes: HashSet<_> = test.iter().map(|d| d.sha.as_str()).collect();
            let own = training(c, &c.name, group, &hashes);
            let mut result = BookResult {
                author: c.name.clone(),
                group: group.clone(),
                test_documents: test.len(),
                training_documents: own.len(),
                training_words: own.iter().map(|d| d.words).sum(),
                accuracy: None,
                skipped_reason: None,
            };
            let mut models = Vec::new();
            for rival in &corpora {
                let train = training(rival, &c.name, group, &hashes);
                let words: u64 = train.iter().map(|d| d.words).sum();
                if train.len() < 10 || words < 15_000 {
                    result.skipped_reason = Some(format!("{} has insufficient remaining training: {} documents / {words} words (need 10 / 15000)", rival.name, train.len()));
                    break;
                }
                let stats = LeaveOneOut::new(&train, &rival.vectors).stats_excluding(None);
                models.push((&rival.name, stats));
            }
            if result.skipped_reason.is_none() {
                let mut correct = 0;
                for d in &test {
                    let vector = c
                        .vectors
                        .row(d.row as usize)
                        .ok_or_else(|| Error::Corrupt(format!("missing vector for {}", d.sha)))?;
                    let mut ranks: Vec<_> = models
                        .iter()
                        .map(|(name, stats)| {
                            (
                                *name,
                                score::distances(vector, stats, &bg, d.words, 0).delta_cosine,
                            )
                        })
                        .collect();
                    ranks.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(b.0)));
                    let predicted = if (ranks[0].1 - ranks[1].1).abs() < 1e-12 {
                        "<tie>"
                    } else {
                        ranks[0].0.as_str()
                    };
                    if predicted == c.name {
                        correct += 1;
                    }
                    *out.confusion
                        .entry(c.name.clone())
                        .or_default()
                        .entry(predicted.into())
                        .or_default() += 1;
                }
                result.accuracy = Some(correct as f64 / test.len() as f64);
            }
            out.books.push(result);
        }
    }
    let values: Vec<_> = out.books.iter().filter_map(|b| b.accuracy).collect();
    if !values.is_empty() {
        out.macro_book_accuracy = Some(values.iter().sum::<f64>() / values.len() as f64);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holdout_removes_entire_work_and_cross_author_exact_duplicates() {
        fn doc(sha: &str) -> DocRecord {
            DocRecord {
                sha: sha.into(),
                source: String::new(),
                title: String::new(),
                tags: vec![],
                date: String::new(),
                words: 1000,
                sentences: 50,
                added_at: String::new(),
                row: 0,
                too_short: false,
                ext: "txt".into(),
                strip_quotes: false,
                keep_code: false,
            }
        }
        let c = Corpus {
            name: "author".into(),
            docs: vec![doc("a"), doc("b"), doc("c")],
            groups: [
                ("a".into(), "book1".into()),
                ("b".into(), "book1".into()),
                ("c".into(), "book2".into()),
            ]
            .into(),
            vectors: Vectors::new(features::schema_version(), features::N_FEATURES),
        };
        let hashes = HashSet::from(["a"]);
        assert_eq!(
            training(&c, "author", "book1", &hashes)
                .iter()
                .map(|d| d.sha.as_str())
                .collect::<Vec<_>>(),
            vec!["c"]
        );
        assert_eq!(
            training(&c, "other", "book1", &hashes)
                .iter()
                .map(|d| d.sha.as_str())
                .collect::<Vec<_>>(),
            vec!["b", "c"]
        );
    }
}
