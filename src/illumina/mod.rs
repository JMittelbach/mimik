pub mod simulate;
pub mod train;

use crate::fasta::code;
use crate::net::{Net, EXTRA, ROWS};
use serde::{Deserialize, Serialize};

/// Reads fall into levels of mean quality.
pub const LEVELS: usize = 32;
/// Cycles sharing one correction of the error rate.
pub const BIN: usize = 10;
/// Fragment length groups of 100 bases. Long fragments sequence worse.
pub const SPANS: usize = 16;
/// Low-quality suffixes are grouped in tens of cycles, with zero for none.
pub const TAILS: usize = 27;
/// Collapsed length relative to that suffix, in tenths.
pub const RATIOS: usize = 20;
/// Homopolymer lengths are pooled from here on.
pub const RUN: usize = 16;

/// Paired Illumina model. Flat tables are indexed left to right as documented.
#[derive(Serialize, Deserialize)]
pub struct Illumina {
    pub reads: u64,
    pub mean_identity: f64,
    /// Supported cycles per mate, native length first.
    pub lengths: Vec<usize>,
    /// Weight by fragment length in bases, including fragments shorter than a read.
    pub insert: Vec<f32>,
    /// Relative recovery by fragment GC percent.
    pub gc: Vec<f32>,
    /// Joint weight of both mates' quality level, [fragment length group][level 1][level 2].
    pub level: Vec<f32>,
    pub alphabet: Vec<u8>,
    /// Writes qualities, one tick per cycle.
    pub net: Net,
    /// Probability of N by quality.
    pub no_call: Vec<f32>,
    /// Substitution probability [mate][level][quality][previous base][base], in read orientation.
    pub sub: Vec<f32>,
    /// Multiplies `sub` by [quality group][cycle bin].
    pub cycle: Vec<f32>,
    /// Shape of the gamma factor by which whole reads exceed or undercut their expected errors.
    pub spread: f32,
    /// Substituted base [quality group][previous base][base][called base].
    pub called: Vec<f32>,
    /// Chance by low-quality suffix length that the end of a read collapses, so that errors far exceed
    /// its reported qualities. Aligners usually clip these bases.
    pub tail: Vec<f32>,
    pub tail_ratio: Vec<f32>,
    /// Substitution probability inside a collapsed end by quality group.
    pub tail_sub: Vec<f32>,
    /// Events per template base by homopolymer length.
    pub ins: Vec<f32>,
    pub del: Vec<f32>,
    /// Weight by event size, starting at one.
    pub ins_size: Vec<f32>,
    pub del_size: Vec<f32>,
}

pub fn quality_group(q: u8) -> usize {
    match q { 0..=19 => 0, 20..=29 => 1, 30..=36 => 2, _ => 3 }
}
pub const GROUPS: usize = 4;

/// Length of the suffix in which qualities below 20 outweigh those above, for qualities in cycle order.
pub fn low_suffix(qual: impl DoubleEndedIterator<Item = u8>) -> usize {
    let (mut sum, mut best, mut length) = (0i32, 0i32, 0);
    for (i, q) in qual.rev().enumerate() {
        sum += 20 - q as i32;
        if sum > best {
            (best, length) = (sum, i + 1);
        }
    }
    length
}

pub fn span(fragment: usize) -> usize {
    (fragment / 100).min(SPANS - 1)
}

pub fn tail_group(suffix: usize) -> usize {
    suffix.div_ceil(10).min(TAILS - 1)
}

/// Upper share of reads in level `i`. Steps are finer at the bottom, where most errors sit.
pub fn share(i: usize) -> f64 {
    ((i + 1) as f64 / LEVELS as f64).powf(1.5)
}

/// Bases read when a fragment ends before the read does.
pub const ADAPTER: [&[u8]; 2] = [b"AGATCGGAAGAGCACACGTCTGAACTCCAGTCA", b"AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT"];
/// The network has no use for rows that depend on more than the cycle.
pub const NONE: [u16; EXTRA] = [0; EXTRA];

const CYCLE: usize = 5 * 64;

/// Size of the tick table for this many cycles and quality values.
pub fn entries(cycles: usize, values: usize) -> usize {
    CYCLE + 2 * cycles + 2 * (values + 1) + 2 * LEVELS
}

/// Table rows of one cycle. `template` holds what the molecule offers from the first cycle on, `last` the two
/// previous qualities with `values` for none.
pub fn rows(template: &[u8], cycle: usize, mate: usize, level: usize, last: [usize; 2], cycles: usize, values: usize) -> [u16; ROWS] {
    let base = |j: isize| usize::try_from(cycle as isize + j).ok().and_then(|p| template.get(p)).map_or(0, |&b| code(b) % 4);
    let three = |a, b, c| (base(a) * 4 + base(b)) * 4 + base(c);
    let quality = CYCLE + 2 * cycles;
    [
        three(-2, -1, 0), 64 + three(-5, -4, -3), 128 + three(-8, -7, -6), 192 + three(1, 2, 3), 256 + three(-1, 0, 1),
        CYCLE + mate * cycles + cycle, quality + last[0], quality + values + 1 + last[1],
        quality + 2 * (values + 1) + mate * LEVELS + level,
    ].map(|x| x as u16)
}

/// Extends a template by the adapter and the dark cycles after it.
pub fn extend(template: &mut Vec<u8>, mate: usize, cycles: usize) {
    template.extend_from_slice(ADAPTER[mate]);
    if template.len() < cycles + 3 { template.resize(cycles + 3, b'A') }
}

impl Illumina {
    pub fn bins(&self) -> usize {
        self.lengths[0].div_ceil(BIN)
    }

    pub fn check(&self) -> std::result::Result<(), &'static str> {
        let k = self.alphabet.len();
        if k == 0 || self.lengths.is_empty() || self.lengths.iter().any(|&l| l == 0 || l > self.lengths[0]) {
            return Err("no qualities or read lengths");
        }
        let sizes = [
            (self.gc.len(), 101),
            (self.level.len(), SPANS * LEVELS * LEVELS),
            (self.net.entries, entries(self.lengths[0], k)),
            (self.net.extras, 1),
            (self.net.values, k),
            (self.no_call.len(), k),
            (self.sub.len(), 2 * LEVELS * k * 16),
            (self.called.len(), GROUPS * 64),
            (self.cycle.len(), GROUPS * self.bins()),
            (self.ins.len(), RUN),
            (self.del.len(), RUN),
            (self.tail.len(), TAILS),
            (self.tail_ratio.len(), RATIOS),
            (self.tail_sub.len(), GROUPS),
        ];
        if sizes.iter().any(|(a, b)| a != b) || !self.net.check() {
            return Err("tables are incomplete");
        }
        let all = [&self.insert, &self.gc, &self.level, &self.no_call, &self.sub,
            &self.called, &self.ins, &self.del, &self.ins_size, &self.del_size, &self.tail, &self.tail_ratio, &self.tail_sub, &self.cycle];
        if all.iter().any(|t| t.iter().any(|x| !x.is_finite() || *x < 0.0)) {
            return Err("tables contain invalid values");
        }
        if !self.spread.is_finite() || self.spread <= 0.0 {
            return Err("read variation is invalid");
        }
        if [&self.insert, &self.gc, &self.level, &self.ins_size, &self.del_size].iter().any(|t| t.iter().sum::<f32>() <= 0.0) {
            return Err("a required distribution is empty");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_stay_inside_their_tables() {
        let mut t = b"TTTT".to_vec();
        extend(&mut t, 1, 20);
        assert_eq!((&t[4..8], t.len()), (&b"AGAT"[..], 37));
        assert_eq!(rows(&t, 0, 0, 0, [5, 5], 20, 5)[..6], [3, 64, 128, 192 + 63, 256 + 15, 320]);
        let top = rows(&t, 19, 1, LEVELS - 1, [5, 5], 20, 5);
        assert_eq!((top[5], top[6], top[7], top[8] as usize), (359, 365, 371, entries(20, 5) - 1));
    }

    #[test]
    fn suffix_stops_at_good_cycles() {
        assert_eq!(low_suffix([40, 40, 10, 10, 10].into_iter()), 3);
        assert_eq!(low_suffix([10, 10, 40, 40].into_iter()), 0);
        assert_eq!(low_suffix([10, 25, 10].into_iter()), 3); // one better cycle does not end it
        assert_eq!((tail_group(0), tail_group(1), tail_group(10), tail_group(11), tail_group(9999)), (0, 1, 1, 2, TAILS - 1));
    }
}
