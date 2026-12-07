//! Passages of the author's own writing, cut to the lengths drafts come in.

use crate::doc::Doc;
use crate::error::Result;
use crate::store::manifest::DocRecord;
use crate::store::vectors::Vectors;
use crate::store::ProfileStore;
use crate::tagger::Tagger;
use rayon::prelude::*;

/// Draft lengths, in words, that get a calibration of their own.
pub const LENGTHS: [usize; 5] = [100, 200, 400, 800, 1600];
const PER_LENGTH: usize = 60;

/// Shares out `want` picks over documents that each have `room` for so many:
/// everyone gets one before anyone gets two, and a last round that cannot reach
/// everyone is spaced evenly.
pub fn spread(room: &[usize], want: usize) -> Vec<usize> {
    let mut take = vec![0; room.len()];
    let mut left = want;
    loop {
        let open: Vec<usize> = (0..room.len()).filter(|i| take[*i] < room[*i]).collect();
        let n = open.len().min(left);
        if n == 0 {
            return take;
        }
        for k in 0..n {
            take[open[(2 * k + 1) * open.len() / (2 * n)]] += 1;
        }
        left -= n;
    }
}

/// One passage: which of `docs` it came from, the length it stands for, and its
/// feature vector.
pub struct Own {
    pub doc: usize,
    pub length: usize,
    pub vector: Vec<f32>,
}

/// Cuts up to 60 passages per length from `docs`. The same corpus always gives
/// the same passages.
pub fn cut(
    store: &ProfileStore,
    docs: &[DocRecord],
    vectors: &Vectors,
    tagger: &Tagger<'_>,
) -> Result<Vec<Own>> {
    let counts = LENGTHS.map(|length| {
        let room: Vec<usize> = docs.iter().map(|d| d.words as usize / length).collect();
        spread(&room, PER_LENGTH)
    });
    let passages_of = |(i, doc): &(usize, Doc)| {
        let mut out = Vec::new();
        let Some(parent) = vectors.row(docs[*i].row as usize) else {
            return out;
        };
        let prefix = docs[*i].sha.get(..8).unwrap_or("");
        let phase = u32::from_str_radix(prefix, 16).unwrap_or(0) as f64 / 4_294_967_296.0;
        for (length, count) in LENGTHS.iter().zip(&counts) {
            for (a, b) in doc.passages(*length, count[*i], phase) {
                out.push(Own {
                    doc: *i,
                    length: *length,
                    vector: Doc::window_vector(&doc.window(a, b), parent, tagger),
                });
            }
        }
        out
    };
    let picked: Vec<usize> = (0..docs.len())
        .filter(|i| counts.iter().any(|c| c[*i] > 0))
        .collect();
    let mut own = Vec::new();
    // In batches: the store cannot be read from several threads, and a corpus of
    // books does not fit in memory parsed.
    for batch in picked.chunks(32) {
        let mut parsed = Vec::new();
        for i in batch {
            parsed.push((*i, crate::parsed_cache::load(store, &docs[*i], tagger)?));
        }
        own.par_extend(parsed.par_iter().flat_map_iter(passages_of));
    }
    Ok(own)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_reaches_every_document_before_repeating_one() {
        assert_eq!(spread(&[9, 0, 1, 9], 5), [2, 0, 1, 2]);
        assert_eq!(spread(&[1, 1], 5), [1, 1], "no more than there is room for");
        assert_eq!(spread(&[], 5), [0usize; 0]);
        let many = spread(&[3; 10], 3);
        assert_eq!(many, [0, 1, 0, 0, 0, 1, 0, 0, 1, 0], "evenly spaced");
    }
}
