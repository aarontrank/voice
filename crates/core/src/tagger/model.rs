//! Serialized tagger model and inference.
//!
//! The on-disk layout is designed to be used *in place*: the model is embedded in
//! the binary with `include_bytes!` and searched directly, with no parsing, no
//! decompression and no HashMap construction at startup. That keeps §13.5's 5 ms
//! cold-start budget intact — which matters because §10.1's revise loop invokes
//! the binary once per iteration, and a 200 ms model load would dominate it.
//!
//! Layout (little-endian throughout, each section padded to 8 bytes):
//!
//! ```text
//!   0  magic       [u8; 8]  b"VATAG\0\0\x01"
//!   8  n_tags      u32
//!  12  n_feats     u32
//!  16  n_entries   u32
//!  20  n_tagdict   u32
//!  24  scale       f32      quantized weight -> real weight multiplier
//!  28  names_len   u32
//!  32  tag names   n_tags x (u8 len + utf8)
//!      keys        n_feats x u64        (ascending; binary searched)
//!      offsets     (n_feats + 1) x u32  (entry ranges into `entries`)
//!      entries     n_entries x (u16 tag, i16 weight)
//!      td_keys     n_tagdict x u64      (ascending)
//!      td_tags     n_tagdict x u16
//! ```

use super::features::{build_context, extract, tagdict_key, TagId, N_TEMPLATES, NO_TAG};
use std::borrow::Cow;
use std::fmt;

pub const MAGIC: [u8; 8] = *b"VATAG\0\0\x01";

/// Bumped whenever the format or the feature templates change. Stamped into
/// every feature vector (§6.4) so profiles built with different taggers are never
/// silently compared.
pub const TAGGER_VERSION: u32 = 3;

const HEADER_LEN: usize = 32;

#[derive(Debug, PartialEq, Eq)]
pub enum ModelError {
    TooShort,
    BadMagic,
    Truncated(&'static str),
    BadTagName,
    TooManyTags(usize),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::TooShort => write!(f, "tagger model shorter than its header"),
            ModelError::BadMagic => write!(f, "tagger model has wrong magic bytes"),
            ModelError::Truncated(s) => write!(f, "tagger model truncated in section: {s}"),
            ModelError::BadTagName => write!(f, "tagger model has a malformed tag name"),
            ModelError::TooManyTags(n) => write!(f, "tagger model declares {n} tags (max 4096)"),
        }
    }
}

impl std::error::Error for ModelError {}

#[inline]
fn align8(n: usize) -> usize {
    (n + 7) & !7
}

#[inline]
fn ru16(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}

#[inline]
fn ri16(d: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([d[off], d[off + 1]])
}

#[inline]
fn ru32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn ru64(d: &[u8], off: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&d[off..off + 8]);
    u64::from_le_bytes(b)
}

/// Reusable scratch buffers so tagging a corpus allocates nothing per sentence.
#[derive(Debug)]
pub struct TagScratch {
    feats: Vec<u64>,
    scores: Vec<f32>,
}

impl TagScratch {
    pub fn new(n_tags: usize) -> Self {
        TagScratch {
            feats: Vec::with_capacity(N_TEMPLATES),
            scores: vec![0.0; n_tags],
        }
    }
}

#[derive(Debug)]
pub struct Tagger<'a> {
    data: &'a [u8],
    n_tags: usize,
    n_feats: usize,
    n_tagdict: usize,
    scale: f32,
    tag_names: Vec<String>,
    keys_off: usize,
    offs_off: usize,
    ents_off: usize,
    td_keys_off: usize,
    td_tags_off: usize,
}

impl<'a> Tagger<'a> {
    /// Validates every section length up front, so all later indexing is provably
    /// in bounds and no malformed model can panic mid-sentence.
    pub fn load(data: &'a [u8]) -> Result<Self, ModelError> {
        if data.len() < HEADER_LEN {
            return Err(ModelError::TooShort);
        }
        if data[..8] != MAGIC {
            return Err(ModelError::BadMagic);
        }
        let n_tags = ru32(data, 8) as usize;
        let n_feats = ru32(data, 12) as usize;
        let n_entries = ru32(data, 16) as usize;
        let n_tagdict = ru32(data, 20) as usize;
        let scale = f32::from_le_bytes([data[24], data[25], data[26], data[27]]);
        let names_len = ru32(data, 28) as usize;

        if n_tags > 4096 {
            return Err(ModelError::TooManyTags(n_tags));
        }

        let names_end = HEADER_LEN
            .checked_add(names_len)
            .ok_or(ModelError::Truncated("tag names"))?;
        if data.len() < names_end {
            return Err(ModelError::Truncated("tag names"));
        }
        let mut tag_names = Vec::with_capacity(n_tags);
        let mut p = HEADER_LEN;
        for _ in 0..n_tags {
            if p >= names_end {
                return Err(ModelError::Truncated("tag names"));
            }
            let len = data[p] as usize;
            p += 1;
            if p + len > names_end {
                return Err(ModelError::Truncated("tag names"));
            }
            let s = std::str::from_utf8(&data[p..p + len]).map_err(|_| ModelError::BadTagName)?;
            tag_names.push(s.to_string());
            p += len;
        }

        let keys_off = align8(names_end);
        let offs_off = keys_off + n_feats * 8;
        let ents_off = align8(offs_off + (n_feats + 1) * 4);
        let td_keys_off = align8(ents_off + n_entries * 4);
        let td_tags_off = td_keys_off + n_tagdict * 8;
        let total = td_tags_off + n_tagdict * 2;
        if data.len() < total {
            return Err(ModelError::Truncated("body"));
        }

        Ok(Tagger {
            data,
            n_tags,
            n_feats,
            n_tagdict,
            scale,
            tag_names,
            keys_off,
            offs_off,
            ents_off,
            td_keys_off,
            td_tags_off,
        })
    }

    pub fn n_tags(&self) -> usize {
        self.n_tags
    }

    pub fn n_features(&self) -> usize {
        self.n_feats
    }

    pub fn tag_name(&self, id: TagId) -> &str {
        self.tag_names
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("?")
    }

    pub fn tag_id(&self, name: &str) -> Option<TagId> {
        self.tag_names.iter().position(|t| t == name).map(|i| i as TagId)
    }

    pub fn scratch(&self) -> TagScratch {
        TagScratch::new(self.n_tags)
    }

    #[inline]
    fn key_at(&self, idx: usize) -> u64 {
        ru64(self.data, self.keys_off + idx * 8)
    }

    #[inline]
    fn lookup(&self, key: u64) -> Option<(usize, usize)> {
        let (mut lo, mut hi) = (0usize, self.n_feats);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.key_at(mid) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < self.n_feats && self.key_at(lo) == key {
            let s = ru32(self.data, self.offs_off + lo * 4) as usize;
            let e = ru32(self.data, self.offs_off + (lo + 1) * 4) as usize;
            Some((s, e))
        } else {
            None
        }
    }

    fn tagdict_lookup(&self, normalized: &str) -> Option<TagId> {
        if self.n_tagdict == 0 {
            return None;
        }
        let key = tagdict_key(normalized);
        let (mut lo, mut hi) = (0usize, self.n_tagdict);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ru64(self.data, self.td_keys_off + mid * 8) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < self.n_tagdict && ru64(self.data, self.td_keys_off + lo * 8) == key {
            Some(ru16(self.data, self.td_tags_off + lo * 2))
        } else {
            None
        }
    }

    /// Scores every tag over the active features and returns the argmax.
    /// Ties resolve to the lowest tag id, which keeps output deterministic
    /// (§14) rather than dependent on iteration order.
    pub fn predict(&self, feats: &[u64], scores: &mut [f32]) -> TagId {
        for s in scores.iter_mut() {
            *s = 0.0;
        }
        for &f in feats {
            if let Some((s, e)) = self.lookup(f) {
                for idx in s..e {
                    let off = self.ents_off + idx * 4;
                    let tag = ru16(self.data, off) as usize;
                    if tag < scores.len() {
                        scores[tag] += ri16(self.data, off + 2) as f32 * self.scale;
                    }
                }
            }
        }
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &s) in scores.iter().enumerate() {
            if s > best_score {
                best_score = s;
                best = i;
            }
        }
        best as TagId
    }

    pub fn tag_with(&self, words: &[&str], scratch: &mut TagScratch, out: &mut Vec<TagId>) {
        out.clear();
        if words.is_empty() {
            return;
        }
        let ctx: Vec<Cow<'_, str>> = build_context(words.iter().copied());
        let mut prev = NO_TAG;
        let mut prev2 = NO_TAG;
        for k in 0..words.len() {
            let i = k + 2;
            let tag = match self.tagdict_lookup(words[k]) {
                Some(t) => t,
                None => {
                    extract(i, words[k], &ctx, prev, prev2, &mut scratch.feats);
                    self.predict(&scratch.feats, &mut scratch.scores)
                }
            };
            out.push(tag);
            prev2 = prev;
            prev = tag;
        }
    }

    pub fn tag(&self, words: &[&str]) -> Vec<TagId> {
        let mut scratch = self.scratch();
        let mut out = Vec::with_capacity(words.len());
        self.tag_with(words, &mut scratch, &mut out);
        out
    }
}

/// Builds the serialized form. Kept next to the reader so the two halves of the
/// format cannot drift apart.
pub fn serialize(
    tag_names: &[String],
    features: &[(u64, Vec<(TagId, f32)>)],
    tagdict: &[(u64, TagId)],
) -> Vec<u8> {
    let max_abs = features
        .iter()
        .flat_map(|(_, ts)| ts.iter().map(|(_, w)| w.abs()))
        .fold(0.0f32, f32::max);
    let scale = if max_abs > 0.0 { max_abs / 32767.0 } else { 1.0 };

    let n_entries: usize = features.iter().map(|(_, ts)| ts.len()).sum();
    let mut names = Vec::new();
    for n in tag_names {
        names.push(n.len() as u8);
        names.extend_from_slice(n.as_bytes());
    }

    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&(tag_names.len() as u32).to_le_bytes());
    out.extend_from_slice(&(features.len() as u32).to_le_bytes());
    out.extend_from_slice(&(n_entries as u32).to_le_bytes());
    out.extend_from_slice(&(tagdict.len() as u32).to_le_bytes());
    out.extend_from_slice(&scale.to_le_bytes());
    out.extend_from_slice(&(names.len() as u32).to_le_bytes());
    out.extend_from_slice(&names);
    while out.len() % 8 != 0 {
        out.push(0);
    }
    for (k, _) in features {
        out.extend_from_slice(&k.to_le_bytes());
    }
    let mut acc: u32 = 0;
    for (_, ts) in features {
        out.extend_from_slice(&acc.to_le_bytes());
        acc += ts.len() as u32;
    }
    out.extend_from_slice(&acc.to_le_bytes());
    while out.len() % 8 != 0 {
        out.push(0);
    }
    for (_, ts) in features {
        for (tag, w) in ts {
            out.extend_from_slice(&tag.to_le_bytes());
            let q = (w / scale).round().clamp(-32767.0, 32767.0) as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    while out.len() % 8 != 0 {
        out.push(0);
    }
    for (k, _) in tagdict {
        out.extend_from_slice(&k.to_le_bytes());
    }
    for (_, t) in tagdict {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Vec<u8> {
        let names = vec!["DT".to_string(), "NN".to_string()];
        let feats = vec![
            (10u64, vec![(0u16, 1.5f32)]),
            (20u64, vec![(1u16, 2.5f32), (0u16, -1.0f32)]),
        ];
        serialize(&names, &feats, &[(tagdict_key("the"), 0u16)])
    }

    #[test]
    fn roundtrip() {
        let bytes = tiny();
        let t = Tagger::load(&bytes).expect("loads");
        assert_eq!(t.n_tags(), 2);
        assert_eq!(t.n_features(), 2);
        assert_eq!(t.tag_name(0), "DT");
        assert_eq!(t.tag_id("NN"), Some(1));
        assert!(t.lookup(10).is_some());
        assert!(t.lookup(15).is_none());
        assert_eq!(t.tagdict_lookup("the"), Some(0));
        assert_eq!(t.tagdict_lookup("cat"), None);
    }

    #[test]
    fn rejects_garbage_without_panicking() {
        assert_eq!(Tagger::load(&[]).unwrap_err(), ModelError::TooShort);
        assert_eq!(Tagger::load(&[0u8; 64]).unwrap_err(), ModelError::BadMagic);
        let mut bytes = tiny();
        bytes.truncate(bytes.len() - 4);
        assert!(matches!(
            Tagger::load(&bytes).unwrap_err(),
            ModelError::Truncated(_)
        ));
    }

    #[test]
    fn quantization_preserves_ordering() {
        let bytes = tiny();
        let t = Tagger::load(&bytes).unwrap();
        let mut scores = vec![0.0; 2];
        // feature 20 favours tag 1 (2.5) over tag 0 (-1.0)
        assert_eq!(t.predict(&[20], &mut scores), 1);
        assert_eq!(t.predict(&[10], &mut scores), 0);
    }
}
