//! Deterministic FNV-1a.
//!
//! The stdlib hasher is randomly seeded per process, so it cannot be used here:
//! feature keys are baked into the model file at training time and looked up at
//! inference time, possibly by a different build on a different day. The hash has
//! to be a fixed function of the bytes, forever.

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Builder-style FNV-1a so feature keys can be composed without allocating.
#[derive(Clone, Copy)]
pub struct Fnv(u64);

impl Fnv {
    #[inline]
    pub fn new() -> Self {
        Fnv(FNV_OFFSET)
    }

    #[inline]
    pub fn byte(mut self, b: u8) -> Self {
        self.0 ^= b as u64;
        self.0 = self.0.wrapping_mul(FNV_PRIME);
        self
    }

    #[inline]
    pub fn bytes(mut self, bs: &[u8]) -> Self {
        for &b in bs {
            self = self.byte(b);
        }
        self
    }

    #[inline]
    pub fn text(self, s: &str) -> Self {
        self.bytes(s.as_bytes())
    }

    #[inline]
    pub fn u16v(self, v: u16) -> Self {
        self.byte((v & 0xff) as u8).byte((v >> 8) as u8)
    }

    #[inline]
    pub fn get(self) -> u64 {
        self.0
    }
}

impl Default for Fnv {
    fn default() -> Self {
        Self::new()
    }
}
