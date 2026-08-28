//! A small deterministic PRNG.
//!
//! §14 requires that the same input produce a byte-identical score across runs
//! and thread counts, which rules out any platform or thread-local generator.
//! SplitMix64 is pure integer arithmetic with no platform dependence, so a seed
//! fixes the sequence everywhere. That determinism is not a nicety: the impostor
//! scorer samples random feature subsets, and if those differed between runs an
//! agent could not tell a real improvement from sampling noise.

pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n`, rejecting the biased tail rather than taking a modulus.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let n64 = n as u64;
        let limit = u64::MAX - (u64::MAX % n64);
        loop {
            let x = self.next_u64();
            if x < limit {
                return (x % n64) as usize;
            }
        }
    }

    /// Partial Fisher-Yates: fills `out` with `out.len()` distinct values drawn
    /// from `0..n` without materializing the whole permutation.
    pub fn sample(&mut self, n: usize, out: &mut Vec<usize>) {
        let k = out.capacity().min(n);
        out.clear();
        if k == 0 || n == 0 {
            return;
        }
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.below(n - i);
            pool.swap(i, j);
            out.push(pool[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_deterministic_for_a_seed() {
        let a: Vec<u64> = (0..8).map(|_| SplitMix64::new(42).next_u64()).collect();
        assert!(a.iter().all(|x| *x == a[0]), "fresh seeds must agree");
        let mut r1 = SplitMix64::new(7);
        let mut r2 = SplitMix64::new(7);
        for _ in 0..100 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = SplitMix64::new(1);
        let mut b = SplitMix64::new(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn below_is_in_range() {
        let mut r = SplitMix64::new(99);
        for n in [1usize, 2, 7, 1389] {
            for _ in 0..200 {
                assert!(r.below(n) < n);
            }
        }
        assert_eq!(r.below(0), 0);
    }

    #[test]
    fn sample_is_distinct_and_sized() {
        let mut r = SplitMix64::new(5);
        let mut out = Vec::with_capacity(50);
        r.sample(200, &mut out);
        assert_eq!(out.len(), 50);
        let mut sorted = out.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 50, "sample must not repeat indices");
        assert!(out.iter().all(|i| *i < 200));

        // Asking for more than exist yields everything, not a hang.
        let mut small = Vec::with_capacity(10);
        r.sample(3, &mut small);
        assert_eq!(small.len(), 3);
    }
}
