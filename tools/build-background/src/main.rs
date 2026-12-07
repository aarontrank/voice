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

    let started = std::time::Instant::now();
    let (bg, skipped) = background::from_texts(
        "UD English EWT + GUM (bootstrap)",
        &texts,
        None,
        &tagger::embedded(),
    );
    println!(
        "vectorized {} documents ({} words, {skipped} below the length floor) and {} copies of \
         machine drafts in {:.1}s",
        bg.stats.docs,
        bg.stats.words,
        bg.impostors.rows() - bg.stats.docs,
        started.elapsed().as_secs_f64()
    );

    std::fs::create_dir_all(&out)?;
    let sp = out.join("background_stats.json");
    std::fs::write(&sp, serde_json::to_string(&bg.stats)?)?;
    // The same matrix serves as the impostor pool for §8.3 in M4.
    let ip = out.join("background_impostors.bin");
    bg.impostors.save(&ip).map_err(|e| e.to_string())?;

    let wp = out.join("background_windows.bin");
    bg.windows.vectors.save(&wp).map_err(|e| e.to_string())?;
    let mp = out.join("background_windows.json");
    std::fs::write(&mp, serde_json::to_string(&bg.windows.meta)?)?;
    for length in voice_analyzer_core::calibrate::windows::LENGTHS {
        let of_length = bg.windows.meta.iter().filter(|m| m.length as usize == length);
        println!("{} passages of {length} words", of_length.count());
    }

    let pp = out.join("background_phrases.bin");
    std::fs::write(&pp, bg.phrases.to_bytes())?;
    println!(
        "wrote {} ({} phrases from {} total n-grams)",
        pp.display(),
        bg.phrases.len(),
        bg.phrases.total
    );

    println!(
        "wrote {} and {} ({} features x {} texts)",
        sp.display(),
        ip.display(),
        bg.stats.mean.len(),
        bg.impostors.rows()
    );
    Ok(())
}
