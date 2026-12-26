//! Some places of a genome yield more molecules than others, for reasons beyond chance and GC content. Their size is
//! learned at three scales. Which places are rich is not learned, as it belongs to one genome. A fixed pattern along
//! each contig stands in for it, so that repeated simulations agree as repeated runs of one library do.

use crate::fasta::{gc_percent, Contig};

/// Sizes of the windows that share one factor.
pub const SCALES: [usize; 3] = [100, 1000, 10_000];
/// Largest factor. Places are drawn and kept in proportion to their factor.
const TOP: f64 = 4.0;

/// Middles of molecules by contig and window of the finest scale, counted for two random halves.
pub struct Middles(Vec<Vec<[u32; 2]>>);

impl Middles {
    pub fn new(reference: &[Contig]) -> Self { Middles(reference.iter().map(|_| Vec::new()).collect()) }

    pub fn add(&mut self, reference: &[Contig], contig: usize, place: usize, half: bool) {
        let row = &mut self.0[contig];
        if row.is_empty() { row.resize(reference[contig].seq.len() / SCALES[0] + 1, [0; 2]) }
        row[place / SCALES[0]][half as usize] += 1;
    }
}

/// Spread of the factors at each scale. Only variation that both halves share counts, which excludes chance. `recovery`
/// holds the known effect of GC percent.
pub fn learn(middles: &Middles, reference: &[Contig], recovery: &[f32], length: usize) -> [f32; 3] {
    let largest = SCALES[2];
    let mut shared = [(0f64, 0f64); 3];
    for (middles, contig) in middles.0.iter().zip(reference) {
        let mut blocks = vec![0u32; contig.seq.len() / largest];
        for (i, m) in middles.iter().enumerate() { if let Some(x) = blocks.get_mut(i * SCALES[0] / largest) { *x += m[0] + m[1] } }
        let mut filled: Vec<u32> = blocks.iter().copied().filter(|&x| x > 0).collect();
        if filled.len() < 5 { continue }
        filled.sort_unstable();
        let usual = filled[filled.len() / 2] as f64;
        // Edges of the sequenced region, deletions and collapsed repeats say nothing about the library.
        let fair: Vec<bool> = blocks.iter().map(|&x| (0.3 * usual..3.0 * usual).contains(&(x as f64))).collect();
        // Long molecules reach across the edge of a sequenced region, so its last two blocks are incomplete.
        let use_block = |b: usize| b >= 2 && b + 2 < fair.len() && fair[b - 2..=b + 2].iter().all(|&x| x);
        for (s, &size) in SCALES.iter().enumerate() {
            let mut counts = vec![[0f64; 2]; fair.len() * largest / size];
            for (i, m) in middles.iter().enumerate() { if let Some(x) = counts.get_mut(i * SCALES[0] / size) { for h in 0..2 { x[h] += m[h] as f64 } } }
            let rows: Vec<[f64; 2]> = counts.iter().enumerate().filter(|(i, _)| use_block(i * size / largest)).map(|(i, x)| {
                let middle = i * size + size / 2;
                let around = &contig.seq[middle.saturating_sub(length / 2)..(middle + length / 2 + 1).min(contig.seq.len())];
                let expected = gc_percent(around).map_or(1.0, |g| recovery[g] as f64).max(0.05);
                [x[0] / expected, x[1] / expected]
            }).collect();
            let mean = [0, 1].map(|h| rows.iter().map(|x| x[h]).sum::<f64>() / rows.len().max(1) as f64);
            if mean[0] <= 0.0 || mean[1] <= 0.0 { continue }
            // Every contig counts by its size.
            shared[s].0 += rows.iter().map(|x| (x[0] / mean[0] - 1.0) * (x[1] / mean[1] - 1.0)).sum::<f64>() * size as f64;
            shared[s].1 += (rows.len() * size) as f64;
        }
    }
    split(shared.map(|(sum, n)| if n > 0.0 { (sum / n).max(0.0) } else { 0.0 }))
}

/// Divides the variance seen in windows of each size among the scales. Finer factors average out in larger windows.
fn split(seen: [f64; 3]) -> [f32; 3] {
    let (r, q) = ((SCALES[1] / SCALES[0]) as f64, (SCALES[2] / SCALES[1]) as f64);
    // seen[0] = a + b + c, seen[1] = a / r + b + c, seen[2] = a / (r q) + b / q + c
    let a = ((seen[0] - seen[1]) / (1.0 - 1.0 / r)).max(0.0);
    let b = ((seen[1] - seen[2] - a / r * (1.0 - 1.0 / q)) / (1.0 - 1.0 / q)).max(0.0);
    let c = (seen[2] - a / (r * q) - b / q).max(0.0);
    [a, b, c].map(|v| (1.0 + v).ln().sqrt().min(1.5) as f32)
}

/// Chance to keep a molecule with its middle here.
pub fn keep(spread: &[f32; 3], contig: u64, middle: usize) -> f64 {
    let mut log = 0.0;
    for (s, (&spread, size)) in spread.iter().zip(SCALES).enumerate() {
        if spread > 0.0 { log += spread as f64 * normal(contig ^ ((s as u64 + 1) << 60), (middle / size) as u64) - 0.5 * (spread as f64).powi(2) }
    }
    (log.exp() / TOP).min(1.0)
}

/// The same number for the same contig in every simulation.
pub fn name(contig: &str) -> u64 {
    contig.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3))
}

/// Standard normal value of a place.
fn normal(contig: u64, place: u64) -> f64 {
    let mix = |x: u64| {
        let z = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let a = mix(contig.wrapping_add(place.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15));
    let unit = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64;
    (-2.0 * (1.0 - unit(a)).ln()).sqrt() * (std::f64::consts::TAU * unit(mix(a.wrapping_add(1)))).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn variance_is_divided_among_scales() {
        let (a, b, c) = (0.09, 0.04, 0.01);
        let s = split([a + b + c, a / 10.0 + b + c, a / 100.0 + b / 10.0 + c]);
        for (s, v) in s.iter().zip([a, b, c]) { assert!((*s as f64 - (1.0f64 + v).ln().sqrt()).abs() < 1e-6) }
        assert_eq!(split([0.0; 3]), [0.0; 3]);
    }

    #[test]
    fn written_unevenness_is_learned_back() {
        let mut rng = Rng::new(4, 0);
        let reference = [Contig { name: "x".into(), seq: (0..3_000_000).map(|_| b"ACGT"[rng.below(4)]).collect() }];
        for spread in [[0.0; 3], [0.3, 0.2, 0.15]] {
            let (mut middles, mut n) = (Middles::new(&reference), 0);
            while n < 400_000 {
                let at = rng.below(3_000_000);
                if rng.unit() < keep(&spread, name("x"), at) { middles.add(&reference, 0, at, rng.below(2) == 0); n += 1 }
            }
            let found = learn(&middles, &reference, &[1.0; 101], 400);
            assert!(found.iter().zip(spread).all(|(a, b)| (a - b).abs() < 0.04), "{found:?} {spread:?}");
        }
    }
}
