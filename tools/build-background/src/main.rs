//! Builds the bootstrap background corpus embedded in the binary (§7.4).
//!
//! Source: the UD treebanks already on disk for M0. They are a reasonable
//! bootstrap — genuinely multi-author and multi-genre (web text, forums,
//! academic prose, fiction, how-to) — and far better than public-domain
//! pre-1929 prose, against which all modern writing looks strange.
//!
//! It is still a bootstrap. D4 is that the real background gets built from the
//! user's own reading with `--build-background`, and reports say which is in use.
//!
//!   cargo run --release -p build-background -- data/treebanks assets

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use voice_analyzer_core::background;
use voice_analyzer_core::tagger;

/// Reconstructs one text per `# newdoc` from the `# text =` comment lines.
fn documents(path: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    let reader = BufReader::new(File::open(path)?);
    let mut docs = Vec::new();
    let mut cur = String::new();
    for line in reader.lines() {
        let line = line?;
        if line.starts_with("# newdoc") {
            if !cur.trim().is_empty() {
                docs.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("# text = ") {
            cur.push_str(rest);
            cur.push('\n');
        }
        if line.starts_with("# newpar") {
            cur.push('\n');
        }
    }
    if !cur.trim().is_empty() {
        docs.push(cur);
    }
    Ok(docs)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = PathBuf::from(args.first().cloned().unwrap_or("data/treebanks".into()));
    let out = PathBuf::from(args.get(1).cloned().unwrap_or("assets".into()));

    let mut texts = Vec::new();
    let mut per_source: BTreeMap<String, usize> = BTreeMap::new();
    for tb in ["ewt", "gum"] {
        for split in ["train", "dev", "test"] {
            let p = data.join(tb).join(format!("en_{tb}-ud-{split}.conllu"));
            if !p.exists() {
                continue;
            }
            let d = documents(&p)?;
            *per_source.entry(tb.to_string()).or_insert(0) += d.len();
            texts.extend(d);
        }
    }
    if texts.is_empty() {
        return Err("no treebank documents found; pass the data/treebanks directory".into());
    }
    println!("source documents: {per_source:?}  total {}", texts.len());

    let tagger = tagger::embedded();
    let started = std::time::Instant::now();
    // Copies of a draft are adjacent, after every treebank document.
    let drafts = background::machine_drafts();
    let copies = background::MACHINE_DRAFT_COPIES;
    let drafts: Vec<String> = drafts.into_iter().flat_map(|d| vec![d; copies]).collect();
    let all: Vec<String> = texts.iter().chain(&drafts).cloned().collect();
    let mut windows = background::windows_from_texts(&all, &tagger);

    // Built apart, so that the phrase table and common list stay human writing.
    let built = background::vectors_from_texts(texts, &tagger);
    let (mut vectors, skipped) = (built.vectors, built.skipped);
    let drafted = background::vectors_from_texts(drafts, &tagger);
    let words = built.words + drafted.words / copies as u64;
    let people = vectors.rows();
    for row in (0..drafted.vectors.rows()).filter_map(|r| drafted.vectors.row(r)) {
        vectors.push(row);
    }
    let source = |row: usize| if row < people { row } else { people + (row - people) / copies };
    for m in &mut windows.meta {
        m.source = source(m.source as usize) as u32;
    }
    println!(
        "vectorized {people} documents and {} machine drafts ({} words, {skipped} below the \
         length floor) in {:.1}s",
        drafted.vectors.rows() / copies,
        words,
        started.elapsed().as_secs_f64()
    );

    // Each UD document is a separate source text, so distinct documents is a
    // sound lower bound on distinct authors -- the number §7.4 cares about most.
    let mut stats = background::build(
        "UD English EWT + GUM + machine drafts (bootstrap)",
        people,
        words,
        &vectors,
    );
    stats.sources = (0..vectors.rows()).map(|r| source(r) as u32).collect();
    stats.docs = people + drafted.vectors.rows() / copies;
    // The common head, as text. Single words and short phrases only: longer
    // n-grams are too specific to be things "everyone writes".
    let mut common: Vec<(String, u32)> = built
        .phrases
        .iter()
        .filter(|(p, c)| **c >= 20 && p.split(' ').count() <= 2)
        .map(|(p, c)| (p.clone(), *c))
        .collect();
    common.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    common.truncate(1500);
    stats.common = common;

    std::fs::create_dir_all(&out)?;
    let sp = out.join("background_stats.json");
    std::fs::write(&sp, serde_json::to_string(&stats)?)?;
    // The same matrix serves as the impostor pool for §8.3 in M4.
    let ip = out.join("background_impostors.bin");
    vectors.save(&ip).map_err(|e| e.to_string())?;

    let wp = out.join("background_windows.bin");
    windows.vectors.save(&wp).map_err(|e| e.to_string())?;
    let mp = out.join("background_windows.json");
    std::fs::write(&mp, serde_json::to_string(&windows.meta)?)?;
    for length in voice_analyzer_core::calibrate::windows::LENGTHS {
        let of_length = windows.meta.iter().filter(|m| m.length as usize == length);
        println!("{} passages of {length} words", of_length.count());
    }

    // The phrase table for §6.8 keyness. Pruned to phrases seen at least 3
    // times and capped at 60k by frequency: a phrase absent from the table is
    // treated as near-zero expectation, which is what makes it a signature.
    let table = voice_analyzer_core::phrases::PhraseTable::build(
        &built.phrases,
        built.phrase_total,
        built.docs,
        3,
        60_000,
    );
    let pp = out.join("background_phrases.bin");
    std::fs::write(&pp, table.to_bytes())?;
    println!(
        "wrote {} ({} phrases from {} total n-grams)",
        pp.display(),
        table.len(),
        table.total
    );

    println!(
        "wrote {} and {} ({} features x {} documents)",
        sp.display(),
        ip.display(),
        stats.mean.len(),
        stats.docs
    );
    Ok(())
}
