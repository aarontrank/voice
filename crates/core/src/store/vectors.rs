//! The per-document feature matrix.
//!
//! §4 specified an mmap'd matrix, on the reasoning that leave-one-out
//! calibration touches every vector N times and must not re-parse JSON. The
//! flat binary format delivers that; the mmap does not, at this scale. A
//! thousand documents at 46 features is 184 KB — it lives in L2 cache after one
//! read, and mmap would buy nothing while costing the crate its
//! `forbid(unsafe_code)` guarantee (memmap2's map is unsafe: the file can be
//! mutated underneath a live mapping).
//!
//! So: one read into a `Vec<f32>`, same format, same O(1) row access, no unsafe.
//! If a corpus ever reaches a size where this matters, the format is unchanged
//! and swapping in a mapping is a local edit.

use crate::error::{io, Error, Result};
use std::path::Path;

const MAGIC: [u8; 8] = *b"VAVEC\0\0\x01";
const HEADER: usize = 24;

pub struct Vectors {
    pub schema: u64,
    pub cols: usize,
    data: Vec<f32>,
}

impl Vectors {
    pub fn new(schema: u64, cols: usize) -> Self {
        Vectors {
            schema,
            cols,
            data: Vec::new(),
        }
    }

    pub fn rows(&self) -> usize {
        if self.cols == 0 {
            0
        } else {
            self.data.len() / self.cols
        }
    }

    pub fn row(&self, i: usize) -> Option<&[f32]> {
        let s = i.checked_mul(self.cols)?;
        self.data.get(s..s + self.cols)
    }

    pub fn push(&mut self, v: &[f32]) -> usize {
        debug_assert_eq!(v.len(), self.cols);
        let idx = self.rows();
        self.data.extend_from_slice(v);
        idx
    }

    pub fn set(&mut self, i: usize, v: &[f32]) {
        let s = i * self.cols;
        if let Some(dst) = self.data.get_mut(s..s + self.cols) {
            dst.copy_from_slice(v);
        }
    }

    /// Drops rows by index, preserving order. Returns old-row -> new-row for the
    /// survivors so the manifest can be updated in the same transaction.
    pub fn compact(&mut self, drop: &[usize]) -> Vec<(usize, usize)> {
        let mut mapping = Vec::new();
        let mut out: Vec<f32> = Vec::with_capacity(self.data.len());
        let mut new_idx = 0usize;
        for old in 0..self.rows() {
            if drop.contains(&old) {
                continue;
            }
            if let Some(r) = self.row(old) {
                out.extend_from_slice(r);
            }
            mapping.push((old, new_idx));
            new_idx += 1;
        }
        self.data = out;
        mapping
    }

    pub fn load(path: &Path, expect_schema: u64, cols: usize) -> Result<Self> {
        if !path.exists() {
            return Ok(Vectors::new(expect_schema, cols));
        }
        let bytes = io(std::fs::read(path), path)?;
        Self::from_bytes(&bytes, expect_schema, cols)
            .map_err(|e| match e {
                Error::Corrupt(m) => Error::Corrupt(format!("{}: {m}", path.display())),
                other => other,
            })
    }

    pub fn from_bytes(bytes: &[u8], expect_schema: u64, _cols: usize) -> Result<Self> {
        let path = Path::new("<embedded>");
        let _ = path;
        if bytes.len() < HEADER {
            return Err(Error::Corrupt("vector matrix is truncated".into()));
        }
        if bytes[..8] != MAGIC {
            return Err(Error::Corrupt("vector matrix has bad magic".into()));
        }
        let schema = u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default());
        let file_cols = u32::from_le_bytes(bytes[16..20].try_into().unwrap_or_default()) as usize;
        let n_rows = u32::from_le_bytes(bytes[20..24].try_into().unwrap_or_default()) as usize;

        if schema != expect_schema {
            return Err(Error::SchemaMismatch {
                stored: schema,
                current: expect_schema,
            });
        }
        let want = n_rows.saturating_mul(file_cols).saturating_mul(4);
        if bytes.len() < HEADER + want {
            return Err(Error::Corrupt(format!(
                "header claims {n_rows} rows x {file_cols} cols, data is too small"
            )));
        }
        let mut data = Vec::with_capacity(n_rows * file_cols);
        for chunk in bytes[HEADER..HEADER + want].chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Vectors {
            schema,
            cols: file_cols,
            data,
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut out = Vec::with_capacity(HEADER + self.data.len() * 4);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&self.schema.to_le_bytes());
        out.extend_from_slice(&(self.cols as u32).to_le_bytes());
        out.extend_from_slice(&(self.rows() as u32).to_le_bytes());
        for x in &self.data {
            out.extend_from_slice(&x.to_le_bytes());
        }
        // Write to a sibling temp file and rename: an interrupted save must not
        // leave a half-written matrix that the next run reports as corrupt.
        let tmp = path.with_extension("bin.tmp");
        io(std::fs::write(&tmp, &out), &tmp)?;
        io(std::fs::rename(&tmp, path), path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_schema_guard() {
        let dir = std::env::temp_dir().join(format!("va-vec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("vectors.bin");

        let mut v = Vectors::new(0xABCD, 3);
        assert_eq!(v.push(&[1.0, 2.0, 3.0]), 0);
        assert_eq!(v.push(&[4.0, 5.0, 6.0]), 1);
        v.save(&p).unwrap();

        let r = Vectors::load(&p, 0xABCD, 3).unwrap();
        assert_eq!(r.rows(), 2);
        assert_eq!(r.row(1), Some(&[4.0, 5.0, 6.0][..]));
        assert_eq!(r.row(9), None);

        // A changed registry must be refused, not silently misread.
        assert!(matches!(
            Vectors::load(&p, 0x1234, 3),
            Err(Error::SchemaMismatch { .. })
        ));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn compaction_remaps_rows() {
        let mut v = Vectors::new(1, 2);
        v.push(&[0.0, 0.0]);
        v.push(&[1.0, 1.0]);
        v.push(&[2.0, 2.0]);
        let map = v.compact(&[1]);
        assert_eq!(v.rows(), 2);
        assert_eq!(map, vec![(0, 0), (2, 1)]);
        assert_eq!(v.row(1), Some(&[2.0, 2.0][..]));
    }

    #[test]
    fn missing_file_is_an_empty_matrix() {
        let v = Vectors::load(Path::new("/nonexistent/vectors.bin"), 7, 4).unwrap();
        assert_eq!(v.rows(), 0);
        assert_eq!(v.schema, 7);
    }
}
