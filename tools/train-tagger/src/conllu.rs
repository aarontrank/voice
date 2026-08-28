//! Minimal CoNLL-U reader. Only the columns the tagger needs.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

#[derive(Default, Clone)]
pub struct RawSentence {
    pub words: Vec<String>,
    pub tags: Vec<String>,
}

/// Reads surface forms (col 2) and PTB XPOS tags (col 5).
///
/// Two kinds of line are skipped deliberately: multiword-token ranges (`1-2`,
/// the contracted forms UD lists alongside their parts) and empty nodes (`1.1`,
/// used in enhanced dependencies). Including either would double-count tokens
/// and corrupt the tag distribution.
pub fn read(path: &Path) -> io::Result<Vec<RawSentence>> {
    let reader = BufReader::new(File::open(path)?);
    let mut out = Vec::new();
    let mut cur = RawSentence::default();

    for line in reader.lines() {
        let line = line?;
        let t = line.trim_end();
        if t.is_empty() {
            if !cur.words.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if t.starts_with('#') {
            continue;
        }
        let mut cols = t.split('\t');
        let id = cols.next().unwrap_or("");
        if id.is_empty() || id.contains('-') || id.contains('.') {
            continue;
        }
        let form = cols.next().unwrap_or("");
        let _lemma = cols.next();
        let _upos = cols.next();
        let xpos = cols.next().unwrap_or("_");
        if form.is_empty() || xpos == "_" {
            continue;
        }
        cur.words.push(form.to_string());
        cur.tags.push(xpos.to_string());
    }
    if !cur.words.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

pub fn read_many(paths: &[std::path::PathBuf]) -> io::Result<Vec<RawSentence>> {
    let mut all = Vec::new();
    for p in paths {
        all.extend(read(p)?);
    }
    Ok(all)
}
