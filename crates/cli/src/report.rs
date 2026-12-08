//! Human and JSON rendering. Terminal output when attached to a TTY, JSON when
//! asked for it explicitly.

use serde_json::json;
use voice_analyzer_core::calibrate::Calibration;
use voice_analyzer_core::error::Error;
use voice_analyzer_core::features::{self, Family};
use voice_analyzer_core::ingest::IngestReport;
use voice_analyzer_core::exemplars::Passage;
use voice_analyzer_core::profile::{FeatureStats, Profile, Stats};
use voice_analyzer_core::store::manifest::{DocRecord, Filter};
use voice_analyzer_core::store::{ProfileStore, Store};
use voice_analyzer_core::{profile, tagger};

const OK: u8 = 0;

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn list(store: &Store, as_json: bool) -> Result<u8, Error> {
    let names = store.list_profiles()?;
    let mut rows = Vec::new();
    for n in &names {
        let ps = store.open_profile(n)?;
        let (docs, words) = ps.manifest.totals()?;
        let built = profile::load(&ps)?.map(|p| p.built_at).unwrap_or_default();
        rows.push((n.clone(), docs, words, built));
    }

    if as_json {
        let v: Vec<_> = rows
            .iter()
            .map(|(n, d, w, b)| json!({"profile": n, "docs": d, "words": w, "built_at": b}))
            .collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(OK);
    }

    if rows.is_empty() {
        println!("no profiles yet — create one with:  voice_analyzer --create <name>");
        println!("store: {}", store.root().display());
        return Ok(OK);
    }
    println!(
        "{:<20} {:>7} {:>12}  {}",
        "PROFILE", "DOCS", "WORDS", "BUILT"
    );
    for (n, d, w, b) in rows {
        println!(
            "{:<20} {:>7} {:>12}  {}",
            n,
            d,
            thousands(w),
            if b.is_empty() { "-" } else { &b }
        );
    }
    println!("\nstore: {}", store.root().display());
    Ok(OK)
}

pub fn ls_corpus(ps: &ProfileStore, f: &Filter, tags: &[String], as_json: bool) -> Result<u8, Error> {
    let mut wide = f.clone();
    wide.include_short = true;
    let mut docs = ps.manifest.list(&wide)?;
    if !tags.is_empty() && !tags.iter().any(|t| t == "whole") {
        docs.retain(|d| d.tags.iter().any(|t| tags.contains(t)));
    }

    if as_json {
        let v: Vec<_> = docs
            .iter()
            .map(|d| {
                json!({
                    "sha": d.sha, "title": d.title, "source": d.source,
                    "tags": d.tags, "date": d.date, "words": d.words,
                    "sentences": d.sentences, "too_short": d.too_short,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(OK);
    }

    if docs.is_empty() {
        let which = if tags.is_empty() { "" } else { " with that tag" };
        println!("profile '{}' has no archived documents{which}", ps.name);
        return Ok(OK);
    }
    println!(
        "{:<12} {:<11} {:>7}  {:<22} {}",
        "SHA", "DATE", "WORDS", "TAGS", "TITLE"
    );
    for d in &docs {
        let mark = if d.too_short { " (short)" } else { "" };
        println!(
            "{:<12} {:<11} {:>7}  {:<22} {}{}",
            &d.sha[..10.min(d.sha.len())],
            d.date,
            d.words,
            d.tags.join(","),
            d.title,
            mark
        );
    }
    println!("\n{} documents", docs.len());
    Ok(OK)
}

pub fn ingest(
    r: &IngestReport,
    p: Option<&Profile>,
    cal: Option<&Calibration>,
    dry_run: bool,
    as_json: bool,
) -> Result<u8, Error> {
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "dry_run": dry_run,
                "added": r.added.len(),
                "words_added": r.words_added(),
                "duplicates": r.duplicates.len(),
                "too_short": r.too_short.len(),
                "skipped": r.skipped.iter().map(|(p, why)| json!({
                    "path": p.to_string_lossy(), "reason": why
                })).collect::<Vec<_>>(),
                "vectors": r.vectors.iter().map(|(p, v)| json!({
                    "path": p.to_string_lossy(),
                    "features": features::registry().iter().zip(v.iter())
                        .map(|(c, x)| (c.name.clone(), *x))
                        .collect::<std::collections::BTreeMap<_, _>>(),
                })).collect::<Vec<_>>(),
                "profile": p.map(|p| json!({
                    "docs": p.doc_count, "words": p.word_count,
                    "adequacy": p.adequacy(),
                    "below_scoring_floor": p.below_scoring_floor(),
                })),
                "calibration": cal.map(|c| json!({
                    "usable": c.usable, "auc": c.auc, "quality": c.quality(),
                    "recommended_threshold": c.recommended_threshold,
                })),
            }))?
        );
        return Ok(OK);
    }

    if dry_run && !r.vectors.is_empty() {
        println!("EXTRACTED FEATURES (nothing written)\n");
        for (path, v) in &r.vectors {
            println!("{}", path.display());
            let mut fam = "";
            for (i, col) in features::interpretable() {
                if col.family.as_str() != fam {
                    fam = col.family.as_str();
                    println!("  {}", fam.to_uppercase());
                }
                println!(
                    "    {:<26} {:>10.3}  {}",
                    col.name,
                    v.get(i).copied().unwrap_or(0.0),
                    col.unit
                );
            }
            let blocks = features::N_FEATURES - features::N_SCALAR;
            let nonzero = v[features::N_SCALAR..]
                .iter()
                .filter(|x| **x != 0.0)
                .count();
            println!(
                "    [{} comparison columns, {} non-zero]\n",
                blocks, nonzero
            );
        }
    }

    let verb = if dry_run { "would add" } else { "added" };
    println!(
        "{verb} {} documents ({} words)",
        r.added.len(),
        thousands(r.words_added())
    );
    if !r.duplicates.is_empty() {
        println!("  {} already archived (unchanged)", r.duplicates.len());
    }
    if !r.too_short.is_empty() {
        println!(
            "  {} below {} words: archived, excluded from the profile",
            r.too_short.len(),
            voice_analyzer_core::ingest::MIN_WORDS
        );
    }
    for (path, why) in &r.skipped {
        println!("  skipped {}: {why}", path.display());
    }

    if let Some(p) = p {
        println!(
            "\nprofile '{}': {} documents, {} words — {}",
            p.name,
            p.doc_count,
            thousands(p.word_count),
            p.adequacy()
        );
        coverage_advice(p);
    }
    if let Some(c) = cal {
        if c.usable {
            println!(
                "calibration: AUC {:.3} ({}), pass mark {} for a 400-word draft",
                c.auc,
                c.quality(),
                c.recommended_threshold
            );
        } else {
            for n in &c.notes {
                println!("calibration: {n}");
            }
        }
    }
    Ok(OK)
}

/// §5 step 9: say what the profile still needs, rather than leaving the user to
/// discover at scoring time that it was never going to work.
fn coverage_advice(p: &Profile) {
    if p.below_scoring_floor() {
        let docs_needed = 10usize.saturating_sub(p.doc_count);
        let words_needed = 15_000u64.saturating_sub(p.word_count);
        let mut parts = Vec::new();
        if docs_needed > 0 {
            parts.push(format!("{docs_needed} more documents"));
        }
        if words_needed > 0 {
            parts.push(format!("{} more words", thousands(words_needed)));
        }
        println!("  needs {} before a score is possible", parts.join(" and "));
    } else if p.doc_count < 20 || p.word_count < 50_000 {
        println!("  scores will carry `confidence: low` until 20 documents / 50,000 words");
    }
    let ready = p.tags.iter().filter(|t| t.register_ready).count();
    if ready < 2 {
        println!(
            "  {} register(s) ready; tag documents (--tag email, --tag essay) so registers \
             can be scored separately",
            ready
        );
    }
}

pub fn stats(
    ps: &ProfileStore,
    p: &Profile,
    register: Option<&str>,
    cal: Option<&Calibration>,
    as_json: bool,
    full: bool,
) -> Result<u8, Error> {
    let docs = ps.manifest.list(&Filter {
        since: p.since.clone(),
        until: p.until.clone(),
        tag: register.map(str::to_string),
        include_short: false,
    })?;
    let (mut doc_count, mut words, mut sentences) = (p.doc_count, p.word_count, p.sentence_count);
    let stats = feature_stats(p, register);
    if register.is_some() {
        doc_count = docs.len();
        words = docs.iter().map(|d| d.words).sum();
        sentences = docs.iter().map(|d| d.sentences).sum();
    }

    let marks = cal.filter(|c| c.usable).map(pass_marks);

    if as_json {
        let mut v = serde_json::to_value(p)?;
        v["doc_count"] = json!(doc_count);
        v["word_count"] = json!(words);
        v["sentence_count"] = json!(sentences);
        v["features"] = json!(stats);
        let mut cal = serde_json::to_value(cal)?;
        if !full {
            // Thousands of columns that exist to be compared, not read.
            v["features"] = json!(stats.get(..features::N_SCALAR).unwrap_or(stats));
            drop_key(&mut v, "registers", "features");
            drop_key(&mut cal, "by_length", "scalar");
        }
        if let Some(marks) = marks {
            cal["pass_marks"] = marks
                .iter()
                .map(|(words, pass, far5)| {
                    json!({"words": words, "pass_mark": pass, "score_at_far5": far5})
                })
                .collect();
        }
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"profile": v, "register_used": register, "calibration": cal})
            )?
        );
        return Ok(OK);
    }

    println!("profile      {}", p.name);
    println!(
        "corpus       {} documents, {} words, {} sentences",
        doc_count,
        thousands(words),
        thousands(sentences)
    );
    match register {
        Some(t) => println!("register     {t} (phrases below are the whole profile's)"),
        None => println!("adequacy     {}", p.adequacy()),
    }
    println!("built        {}", p.built_at);
    println!(
        "schema       features {:x}, tagger v{}",
        p.schema_version, p.tagger_version
    );
    if let (Some(a), Some(b)) = (
        docs.first().map(|d| d.date.clone()),
        docs.last().map(|d| d.date.clone()),
    ) {
        println!("date range   {a} .. {b}");
    }
    if let Some(s) = &p.since {
        println!("--since      {s}");
    }
    if let Some(u) = &p.until {
        println!("--until      {u}");
    }

    if !p.near_duplicate_sets.is_empty() {
        println!(
            "\nNEAR-DUPLICATES  {} documents, {} set(s); calibration treats each set as one work.\n\
             \x20 Each still counts in the averages. Keep one of a set and drop the rest: --forget SHA",
            p.near_duplicates,
            p.near_duplicate_sets.len()
        );
        let all = ps.manifest.list(&Filter::default())?;
        for set in p.near_duplicate_sets.iter().take(10) {
            let titles: Vec<String> = all
                .iter()
                .filter(|d| set.contains(&d.sha))
                .take(6)
                .map(|d| format!("{} {}", &d.sha[..10.min(d.sha.len())], d.title))
                .collect();
            let more = set.len() - titles.len();
            let more = if more > 0 { format!(" | and {more} more") } else { String::new() };
            println!("  - {}{more}", titles.join(" | "));
        }
        if p.near_duplicate_sets.len() > 10 {
            println!("  - and {} more sets (--json lists them)", p.near_duplicate_sets.len() - 10);
        }
    }

    if let Some(c) = cal {
        println!("\nCALIBRATION  (measured on passages of about 400 words, except the pass marks)");
        println!("  built            {}", c.built_at);
        println!(
            "  populations      {} passages by the author, {} by others",
            c.n_genuine, c.n_impostor
        );
        if let Some(marks) = &marks {
            println!("  ROC-AUC          {:.3}  ({})", c.auc, c.quality());
            println!("  equal-error rate {:.3}", c.eer);
            let each: Vec<String> =
                marks.iter().map(|(words, pass, _)| format!("{pass} at {words} words")).collect();
            println!(
                "  pass mark        {}\n{:19}(75% of the author's own passages of that length reach it)",
                each.join(", "),
                ""
            );
            println!(
                "  5% false-accept  {}   1% false-accept  {}",
                c.score_at_far5, c.score_at_far1
            );
            println!("  own-score spread {:.3}", c.genuine_sd);
        } else {
            println!("  UNUSABLE — no score will be produced");
        }
        for n in &c.notes {
            println!("  note: {n}");
        }
    } else if let Some(t) = register {
        println!("\nCALIBRATION\n  register '{t}' has no usable calibration of its own: -a gives no score");
    }

    if !p.idiolect.signatures.is_empty() {
        println!("\nSIGNATURE PHRASES  (used far more than writing in general)");
        for s in p
            .idiolect
            .signatures
            .iter()
            .filter(|s| !s.content_marker)
            .take(15)
        {
            println!(
                "  {:<34} {:>5.1}/10k  in {} documents",
                format!("\"{}\"", voice_analyzer_core::idiolect::readable(&s.text)),
                s.per_10k,
                s.docs
            );
        }
        let names: Vec<_> = p
            .idiolect
            .signatures
            .iter()
            .filter(|s| s.content_marker)
            .take(10)
            .map(|s| voice_analyzer_core::idiolect::readable(&s.text))
            .collect();
        if !names.is_empty() {
            println!(
                "\nCONTENT / NAME MARKERS (excluded from style advice)\n  {}",
                names.join(", ")
            );
        }
        if !p.idiolect.anti.is_empty() {
            println!("\nNEVER USED  (common elsewhere, absent here)");
            let anti = p.idiolect.anti.iter().take(18);
            let sample: Vec<String> =
                anti.map(|s| voice_analyzer_core::idiolect::readable(s)).collect();
            println!("  {}", sample.join(", "));
        }
    }

    if !p.tags.is_empty() {
        println!("\nREGISTERS");
        for t in &p.tags {
            println!(
                "  {:<16} {:>4} docs {:>9} words  {}",
                t.tag,
                t.docs,
                thousands(t.words),
                if t.register_ready {
                    "ready"
                } else {
                    "needs 8 docs / 5k words for a score"
                }
            );
        }
    }

    println!("\nVOICE PROFILE  (mean +/- the author's own variation, with 10th-90th range)");
    let mut current = "";
    // Only the interpretable families are printed. The function-word, POS-gram
    // and character-gram blocks are thousands of columns that exist to be
    // compared, not read; dumping them would bury the ones a person can act on.
    for (i, col) in features::interpretable() {
        let Some(s) = stats.get(i) else {
            continue;
        };
        let fam = col.family.as_str();
        if fam != current {
            println!("\n  {}", fam.to_uppercase());
            current = fam;
        }
        println!(
            "    {:<26} {:>9.3} +/- {:<8.3} [{:>8.3} .. {:>8.3}]  {}",
            col.name, s.mean, s.sd, s.p10, s.p90, col.unit
        );
    }

    let blocks = features::N_FEATURES - features::N_SCALAR;
    println!(
        "\n{} interpretable features across {} families, plus {} comparison columns \
         ({} function words, {} POS unigrams, {} POS-bigram buckets, {} char-gram buckets)",
        features::N_SCALAR,
        Family::INTERPRETABLE.len(),
        blocks,
        features::blocks::N_FUNCWORDS,
        features::blocks::N_POS,
        features::blocks::N_POS_BIGRAMS,
        features::blocks::N_CHARGRAMS,
    );
    println!("tagger: {} PTB tags", tagger::embedded().n_tags());
    Ok(OK)
}

/// Draft length, pass mark, and the score 5% of other people's writing reaches.
fn pass_marks(c: &Calibration) -> Vec<(u64, u8, u8)> {
    let lengths = c.by_length.iter().map(|f| f.words as u64);
    lengths.filter_map(|w| Some((w, c.pass_mark(w)?, c.far5(w)?))).collect()
}

/// Removes `key` from every object in the array `v[list]`, if there is one.
fn drop_key(v: &mut serde_json::Value, list: &str, key: &str) {
    for item in v.get_mut(list).and_then(|l| l.as_array_mut()).into_iter().flatten() {
        if let Some(o) = item.as_object_mut() {
            o.remove(key);
        }
    }
}

/// The columns of one register, or of the whole profile.
fn feature_stats<'a>(p: &'a Profile, register: Option<&str>) -> &'a [FeatureStats] {
    match register.and_then(|t| p.register(t)) {
        Some(r) => &r.features,
        None => &p.features,
    }
}

pub fn exemplars(
    p: &Profile,
    register: Option<&str>,
    found: &[Passage],
    as_json: bool,
) -> Result<u8, Error> {
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "voice_analyzer.exemplars/1",
                "profile": p.name,
                "register_used": register,
                "passages": found,
            }))?
        );
        return Ok(OK);
    }
    if found.is_empty() {
        println!("no passage in '{}' shares a subject with this text", p.name);
        return Ok(OK);
    }
    println!("Read these for the voice. Copied sentences are caught by the copying check.");
    for (i, e) in found.iter().enumerate() {
        println!(
            "\n--- {}. {} ({}, {} words)\n\n{}",
            i + 1,
            e.title,
            e.date,
            e.words,
            e.text
        );
    }
    Ok(OK)
}

pub fn background_stats(store: &Store, as_json: bool) -> Result<u8, Error> {
    let bg = voice_analyzer_core::background::Background::load(store.root())?;
    let notes = bg.adequacy();

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "source": bg.stats.source,
                "built_at": bg.stats.built_at,
                "is_bootstrap": bg.is_bootstrap,
                "docs": bg.stats.docs,
                "words": bg.stats.words,
                "authors": bg.stats.authors,
                "impostor_pool": bg.impostors.rows(),
                "machine_drafts": bg.impostors.rows() - bg.stats.docs,
                "passages": bg.windows.meta.len(),
                "adequacy": notes,
            }))?
        );
        return Ok(OK);
    }

    println!("source       {}", bg.stats.source);
    println!("built        {}", bg.stats.built_at);
    println!("documents    {}", thousands(bg.stats.docs as u64));
    println!("words        {}", thousands(bg.stats.words));
    println!(
        "compared     {} texts: these documents, and {} copies of generic machine drafts",
        thousands(bg.impostors.rows() as u64),
        bg.impostors.rows() - bg.stats.docs
    );
    if notes.is_empty() {
        println!("\nadequate for scoring");
    } else {
        println!("\nADEQUACY");
        for n in &notes {
            println!("  - {n}");
        }
        println!(
            "\nA thin or single-genre background degrades every score in ways the tool\n\
             cannot detect. Build one from your own reading:\n  \
             voice_analyzer --build-background ~/reading/"
        );
    }
    Ok(OK)
}

/// A coarse visual for a passage score. Ten cells, so the eye can find the
/// weak passage without reading numbers.
fn heat(score: u8) -> String {
    const CELLS: usize = 10;
    let filled = ((score as usize * CELLS) + 50) / 100;
    let ch = if score >= 80 {
        '\u{2588}'
    } else if score >= 55 {
        '\u{2593}'
    } else if score >= 30 {
        '\u{2592}'
    } else {
        '\u{2591}'
    };
    let mut out: String = std::iter::repeat(ch).take(filled).collect();
    out.push_str(&"\u{00b7}".repeat(CELLS - filled));
    out
}

#[allow(clippy::too_many_arguments)]
pub fn analyze(
    path: &std::path::Path,
    p: &Profile,
    bg: &voice_analyzer_core::background::Background,
    cal: Option<&Calibration>,
    r: &voice_analyzer_core::score::Scored,
    no_score: Option<&str>,
    revised: &[DocRecord],
    rivals: &[(String, Option<u8>)],
    as_json: bool,
) -> Result<(), Error> {
    let below_floor = p.below_scoring_floor();
    let d = &r.distances;
    let pass_mark = cal.and_then(|c| c.pass_mark(d.words));

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "voice_analyzer.analysis/2",
                "profile": p.name,
                "candidate": path.to_string_lossy(),
                "score": r.score,
                "no_score_reason": no_score,
                "style_score": r.style_score,
                "copy_penalty": r.copy_penalty,
                "passage_mean_ci95": r.passage_mean_ci95,
                "register_selection": r.register_selection,
                "comparison_basis": "uncapped_style_score_same_register",
                "ci95": r.ci95,
                "confidence": r.confidence,
                "threshold": r.threshold,
                "pass_mark": pass_mark,
                "passed": r.passed,
                "generic_prose": r.generic_prose,
                "register_used": r.register_used,
                "register_calibrated": r.register_calibrated,
                "below_scoring_floor": below_floor,
                "words": d.words,
                "components": r.raw,
                "families": d.families,
                "top_deviations": d.top_deviations,
                "next_actions": r.next_actions,
                "loop_advice": r.loop_advice,
                "passages": r.chunks,
                "verbatim": r.verbatim,
                "revises": revised.iter().map(|d| &d.sha).collect::<Vec<_>>(),
                "phrases": r.phrases,
                "verify": r.verify,
                "against": rivals.iter().map(|(n, s)| json!({"profile": n, "score": s}))
                    .collect::<Vec<_>>(),
                "discrimination": voice_analyzer_core::score::discrimination(r.style_score, rivals).map(|(m, v)| json!({
                    "margin": m, "verdict": v
                })),
                "calibration": cal.map(|c| json!({
                    "usable": c.usable,
                    "auc": c.auc,
                    "quality": c.quality(),
                    "recommended_threshold": pass_mark,
                    "score_at_far5": c.far5(d.words),
                    "genuine_deviation_p90": c.at(d.words, |f| f.deviation_p90),
                })),
                "background": {
                    "is_bootstrap": d.background_is_bootstrap,
                    "docs": bg.stats.docs,
                    "limitations": bg.adequacy(),
                },
            }))?
        );
        return Ok(());
    }

    println!("candidate    {}", path.display());
    println!(
        "profile      {} ({} docs, {} words)",
        p.name,
        p.doc_count,
        thousands(p.word_count)
    );
    println!("length       {} words", thousands(d.words));
    if let Some(selection) = &r.register_selection {
        println!("selection    {selection}");
    }
    match (&r.register_used, r.register_calibrated) {
        (Some(t), true) => println!("register     {t} (own calibration)"),
        (Some(t), false) => {
            println!("register     {t} (no usable register calibration; diagnostics only)")
        }
        (None, _) => println!("register     whole profile"),
    }
    for d in revised {
        println!(
            "revising     {} '{}' (left out of the copying check)",
            &d.sha[..10.min(d.sha.len())],
            d.title
        );
    }
    println!();

    match r.score {
        Some(s) => {
            println!("SCORE  {s}/100   confidence: {}", r.confidence);
            println!("       [{:<34}]", "=".repeat((s as usize) / 3));
            if let Some(style) = r.style_score {
                println!(
                    "       uncapped style score: {style}; copying penalty: {}",
                    r.copy_penalty.unwrap_or(0)
                );
            }
            if let Some(ci) = r.passage_mean_ci95 {
                println!(
                    "       95% bootstrap interval of mean passage scores: {}..{}",
                    ci[0], ci[1]
                );
            }
            if let (Some(t), Some(mark)) = (r.threshold, pass_mark) {
                let verdict = if r.passed == Some(true) {
                    "PASSED"
                } else {
                    "not reached"
                };
                let own = format!("pass mark {mark} for {} words", thousands(d.words));
                if t == mark {
                    println!("       {own} — {verdict}");
                } else {
                    println!("       threshold {t} — {verdict} (the profile's {own})");
                }
            }
            println!("       Scores are model estimates, not evidence of authorship; copying penalties affect SCORE only.");
            if r.generic_prose {
                println!(
                    "\n       WARNING: this also scores well against unrelated writers. It is\n\
                     \x20      passing by being unremarkable, not by being characteristic."
                );
            }
        }
        None => {
            println!("NO SCORE\n  {}.", no_score.unwrap_or("no reason recorded"));
            println!("  The deviations below need only per-feature means, so they still apply.");
        }
    }

    if let Some(v) = &r.verify {
        let verdict = match v.verdict {
            "holds" => "HOLDS — every redraw agrees with the first score",
            "soft" => "SOFT — provisional; a redraw fell on the other side of the pass mark",
            _ => "OVERFIT — several redraws fell below the pass mark; do not trust this draft",
        };
        println!(
            "\nVERIFY  5 redraws of the uncapped style score; the one that disagrees most: {} ({:+})\n        {verdict}",
            v.score, v.gap
        );
        println!(
            "        pass mark met on every draw: {}",
            if v.threshold_holds { "yes" } else { "no" }
        );
    }

    if !rivals.is_empty() {
        println!("\nAGAINST OTHER PROFILES");
        for (name, s) in rivals {
            println!(
                "  {:<20} {}",
                name,
                s.map(|v| format!("{v}/100"))
                    .unwrap_or_else(|| "no score".into())
            );
        }
        match voice_analyzer_core::score::discrimination(r.style_score, rivals) {
            Some((margin, "weak")) => println!(
                "  margin {margin} — WEAK. This text matches other profiles nearly as well,\n\
                 \x20 which means it is scoring on being unremarkable rather than on being\n\
                 \x20 characteristic of anyone."
            ),
            Some((margin, v)) => println!("  margin {margin} — {v}"),
            None => {}
        }
        println!(
            "  (each score is calibrated against its own profile's populations, so the\n\
             \x20 comparison is meaningful but not exact)"
        );
    }

    if let Some(v) = &r.verbatim {
        if v.capped {
            println!(
                "\nVERBATIM COPYING  {:.1}% of this draft's 8-word runs appear in the corpus\n\
                 \x20 ({} of {}). The score is capped at {}. Reproducing the author's sentences\n\
                 \x20 is not matching their voice — rewrite the copied passages. If this draft is\n\
                 \x20 a new version of an archived piece, name every archived version: --revises SHA|PATH",
                v.share * 100.0,
                v.matched,
                v.total,
                voice_analyzer_core::verbatim::CAPPED_SCORE
            );
        }
    }

    if let Some(ph) = &r.phrases {
        if !ph.overused.is_empty() {
            println!("\nOVERUSED SIGNATURES  (this is what pastiche looks like)");
            for f in &ph.overused {
                println!(
                    "  \"{}\" x{} — {}",
                    voice_analyzer_core::idiolect::readable(&f.phrase),
                    f.yours,
                    f.note
                );
            }
        }
        if !ph.missing_signatures.is_empty() {
            println!("\nSIGNATURE PHRASES THE AUTHOR USES AND THIS DRAFT DOES NOT");
            for f in &ph.missing_signatures {
                println!(
                    "  \"{}\" — {:.1} per 10k words",
                    voice_analyzer_core::idiolect::readable(&f.phrase),
                    f.author_per_10k
                );
            }
        }
        if !ph.unlike_author.is_empty() {
            println!("\nWORDS THE AUTHOR NEVER USES");
            for f in &ph.unlike_author {
                println!(
                    "  \"{}\" x{} — {}",
                    voice_analyzer_core::idiolect::readable(&f.phrase),
                    f.yours,
                    f.note
                );
            }
        }
    }

    if !r.next_actions.is_empty() {
        println!("\nDO THIS FIRST");
        for (i, a) in r.next_actions.iter().enumerate() {
            println!("  {}. {a}", i + 1);
        }
    }
    println!("\n{}", r.loop_advice);

    println!("\nCOMPONENTS  (lower distance is closer; impostor is a win rate)");
    println!("  burrows delta       {:>8.3}", r.raw.delta);
    println!("  cosine delta        {:>8.3}", r.raw.delta_cosine);
    println!("  weighted deviation  {:>8.3}", r.raw.deviation);
    println!(
        "  impostor wins       {:>8.3}   of {} rounds against 25 other writers",
        r.raw.impostor,
        voice_analyzer_core::score::IMPOSTOR_ROUNDS
    );

    println!("\nBY FAMILY  (mean deviation in the author's own sigmas)");
    for f in &d.families {
        let bar = "#".repeat(((f.deviation * 6.0).round() as usize).min(40));
        println!(
            "  {:<16} {:>6.2}  w={:.2}  {:<40} {} features",
            f.family, f.deviation, f.weight, bar, f.features
        );
    }

    if !r.chunks.is_empty() {
        println!("\nPASSAGE HEAT MAP");
        let worst = r
            .chunks
            .iter()
            .enumerate()
            .min_by_key(|(_, c)| c.score)
            .map(|(i, _)| i);
        for (i, c) in r.chunks.iter().enumerate() {
            let mark = if Some(i) == worst { "  <- weakest" } else { "" };
            println!(
                "  {:>5}-{:<5} {} {:>3}  {}{}",
                c.start_word,
                c.end_word,
                heat(c.score),
                c.score,
                c.excerpt,
                mark
            );
        }
    }

    println!("\nRANKED DEVIATIONS");
    for t in &d.top_deviations {
        println!(
            "  {:<26} {:>9.3} vs {:<9.3} {:>+6.1} sigma  [{}]",
            t.feature, t.yours, t.author_mean, t.z, t.family
        );
        if let Some(f) = &t.fix {
            println!("      {f}");
        }
    }

    if d.background_is_bootstrap {
        println!(
            "\nNote: z-scored against the bootstrap background corpus. Build one from your\n\
             own reading for better-grounded numbers (--build-background)."
        );
    }
    Ok(())
}

pub fn compare(
    p: &Profile,
    scored: &[(std::path::PathBuf, voice_analyzer_core::score::Scored)],
    as_json: bool,
) -> Result<u8, Error> {
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "voice_analyzer.compare/2",
                "profile": p.name,
                "candidates": scored.iter().map(|(path, r)| json!({
                    "candidate": path.to_string_lossy(),
                    "score": r.score,
                    "style_score": r.style_score,
                    "copy_penalty": r.copy_penalty,
                    "register_used": r.register_used,
                    "register_selection": r.register_selection,
                    "words": r.distances.words,
                    "components": r.raw,
                    "families": r.distances.families,
                })).collect::<Vec<_>>(),
            }))?
        );
        return Ok(OK);
    }

    println!("profile      {}\n", p.name);
    println!(
        "{:<40} {:>7} {:>10} {:>12}",
        "CANDIDATE", "SCORE", "WORDS", "DEVIATION"
    );
    for (path, r) in scored {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| path.to_string_lossy().to_string());
        println!(
            "{:<40} {:>7} {:>10} {:>12.3}",
            name,
            r.score.map(|s| s.to_string()).unwrap_or_else(|| "-".into()),
            thousands(r.distances.words),
            r.raw.deviation
        );
    }

    // Where the two differ is more useful than which one wins: it says what to
    // carry across from one draft to the other.
    if scored.len() == 2 {
        let (a, b) = (&scored[0].1, &scored[1].1);
        println!("\nWHERE THEY DIFFER  (deviation in the author's own sigmas)");
        println!(
            "  {:<16} {:>10} {:>10} {:>10}",
            "FAMILY", "FIRST", "SECOND", "DIFF"
        );
        let mut rows: Vec<(String, f64, f64)> = Vec::new();
        for fa in &a.distances.families {
            if let Some(fb) = b.distances.families.iter().find(|f| f.family == fa.family) {
                rows.push((fa.family.clone(), fa.deviation, fb.deviation));
            }
        }
        rows.sort_by(|x, y| {
            (y.1 - y.2)
                .abs()
                .partial_cmp(&(x.1 - x.2).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (fam, x, y) in rows {
            println!("  {:<16} {:>10.2} {:>10.2} {:>+10.2}", fam, x, y, y - x);
        }
        match (a.score, b.score) {
            (Some(x), Some(y)) if x != y => println!(
                "\nThe {} draft is closer. The families above with the largest difference are\n\
                 what to carry across from it.",
                if x > y { "first" } else { "second" }
            ),
            (Some(_), Some(_)) => println!("\nThe two drafts score the same."),
            _ => {}
        }
    }
    Ok(OK)
}

/// A draft to explain, with the author's statistics at its length.
pub struct Draft {
    pub vector: Vec<f32>,
    pub words: u64,
    pub author: Stats,
    /// False when there is no calibration, and `author` describes whole documents.
    pub length_matched: bool,
}

pub fn explain(
    p: &Profile,
    register: Option<&str>,
    what: &str,
    candidate: Option<&Draft>,
    as_json: bool,
) -> Result<u8, Error> {
    let want = what.to_lowercase();
    let stats = feature_stats(p, register);
    // Accept either a family name or a single feature.
    let cols: Vec<(usize, &voice_analyzer_core::features::Column)> = features::interpretable()
        .filter(|(_, c)| c.family.as_str() == want || c.name == want)
        .collect();

    if cols.is_empty() {
        let families: Vec<&str> = voice_analyzer_core::features::Family::INTERPRETABLE
            .iter()
            .map(|f| f.as_str())
            .collect();
        return Err(Error::Unsupported(format!(
            "no feature or family called '{what}'. Families: {}. \
             Feature names appear in --stats and in the analysis output.",
            families.join(", ")
        )));
    }

    if as_json {
        let rows: Vec<_> = cols
            .iter()
            .filter_map(|(i, c)| {
                let mut st = serde_json::to_value(stats.get(*i)?).ok()?;
                if let Some(d) = candidate {
                    let a = &d.author;
                    st = json!({"mean": a.mean[*i], "sd": a.sd[*i], "p10": a.p10[*i], "p90": a.p90[*i]});
                }
                Some(json!({
                    "feature": c.name, "family": c.family.as_str(), "unit": c.unit,
                    "author_mean": st["mean"], "author_sd": st["sd"],
                    "author_p10": st["p10"], "author_p50": st["p50"], "author_p90": st["p90"],
                    "yours": candidate.map(|d| d.vector.get(*i).copied().unwrap_or(0.0)),
                }))
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"profile": p.name, "register_used": register, "features": rows}))?
        );
        return Ok(OK);
    }

    println!("profile      {}", p.name);
    if let Some(t) = register {
        println!("register     {t}");
    }
    println!("explaining   {what}\n");
    match candidate {
        Some(Draft { vector, words, author, length_matched }) => {
            println!(
                "candidate    {} words, next to the author's own {}\n",
                thousands(*words),
                if *length_matched { "passages of that length" } else { "whole documents" }
            );
            println!(
                "  {:<26} {:>10} {:>10} {:>18}  {}",
                "FEATURE", "YOURS", "AUTHOR", "AUTHOR 10-90", "UNIT"
            );
            for (i, c) in &cols {
                let mine = vector.get(*i).copied().unwrap_or(0.0) as f64;
                let (p10, p90) = (author.p10[*i], author.p90[*i]);
                let inside = mine >= p10 && mine <= p90;
                println!(
                    "  {:<26} {:>10.3} {:>10.3} {:>8.3}..{:<8.3} {} {}",
                    c.name,
                    mine,
                    author.mean[*i],
                    p10,
                    p90,
                    if inside { "in range " } else { "OUT      " },
                    c.unit
                );
            }
        }
        None => {
            println!(
                "  {:<26} {:>10} {:>10} {:>18}  {}",
                "FEATURE", "MEAN", "SD", "10th-90th", "UNIT"
            );
            for (i, c) in &cols {
                let Some(st) = stats.get(*i) else {
                    continue;
                };
                println!(
                    "  {:<26} {:>10.3} {:>10.3} {:>8.3}..{:<8.3}  {}",
                    c.name, st.mean, st.sd, st.p10, st.p90, c.unit
                );
            }
            println!("\n  Pass -a <file> to see a candidate's values against these.");
        }
    }
    Ok(OK)
}
