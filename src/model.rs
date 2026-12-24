use crate::Result;
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const FORMAT: u32 = 4;
/// Upper share of reads in each quality class. Fine steps at the bottom, where most errors sit.
pub const SHARES: [f64; 10] = [0.01, 0.03, 0.06, 0.1, 0.16, 0.25, 0.4, 0.6, 0.8, 1.0];
pub const CLASSES: usize = SHARES.len();
/// Cycles sharing one quality transition table.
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
pub struct Model {
    pub format: u32,
    pub mimik: String,
    pub platform: String,
    pub reads: u64,
    pub mean_identity: f64,
    /// Supported cycles per mate, native length first.
    pub lengths: Vec<usize>,
    /// Weight by fragment length in bases, including fragments shorter than a read.
    pub insert: Vec<f32>,
    /// Relative recovery by fragment GC percent.
    pub gc: Vec<f32>,
    /// Joint weight of both mates' quality class, [fragment length group][class 1][class 2].
    pub class: Vec<f32>,
    pub alphabet: Vec<u8>,
    /// [mate][class][quality]
    pub first: Vec<f32>,
    /// [mate][class][cycle bin][previous quality][quality]
    pub next: Vec<f32>,
    /// Probability of N by quality.
    pub no_call: Vec<f32>,
    /// Substitution probability [mate][class][quality][previous base][base], in read orientation.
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

impl Model {
    pub fn bins(&self) -> usize {
        self.lengths[0].div_ceil(BIN)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut out = GzEncoder::new(BufWriter::new(File::create(path)?), Compression::default());
        serde_json::to_writer(&mut out, self)?;
        out.finish()?.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bad = |why: String| format!("Cannot use model {}: {why}", path.display());
        let file = File::open(path).map_err(|e| bad(e.to_string()))?;
        let mut text = String::new();
        BufReader::new(GzDecoder::new(file)).read_to_string(&mut text).map_err(|e| bad(e.to_string()))?;
        let head: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        if head["format"] != FORMAT {
            return Err(bad(format!("format {} is not supported by this version. Train it again.", head["format"])).into());
        }
        let m: Model = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        m.check().map_err(|e| bad(e.into()))?;
        Ok(m)
    }

    fn check(&self) -> std::result::Result<(), &'static str> {
        let k = self.alphabet.len();
        if k == 0 || self.lengths.is_empty() || self.lengths.iter().any(|&l| l == 0 || l > self.lengths[0]) {
            return Err("no qualities or read lengths");
        }
        let sizes = [
            (self.gc.len(), 101),
            (self.class.len(), SPANS * CLASSES * CLASSES),
            (self.first.len(), 2 * CLASSES * k),
            (self.next.len(), 2 * CLASSES * self.bins() * k * k),
            (self.no_call.len(), k),
            (self.sub.len(), 2 * CLASSES * k * 16),
            (self.called.len(), GROUPS * 64),
            (self.cycle.len(), GROUPS * self.bins()),
            (self.ins.len(), RUN),
            (self.del.len(), RUN),
            (self.tail.len(), TAILS),
            (self.tail_ratio.len(), RATIOS),
            (self.tail_sub.len(), GROUPS),
        ];
        if sizes.iter().any(|(a, b)| a != b) {
            return Err("tables are incomplete");
        }
        let all = [&self.insert, &self.gc, &self.class, &self.first, &self.next, &self.no_call, &self.sub,
            &self.called, &self.ins, &self.del, &self.ins_size, &self.del_size, &self.tail, &self.tail_ratio, &self.tail_sub, &self.cycle];
        if all.iter().any(|t| t.iter().any(|x| !x.is_finite() || *x < 0.0)) {
            return Err("tables contain invalid values");
        }
        if !self.spread.is_finite() || self.spread <= 0.0 {
            return Err("read variation is invalid");
        }
        if [&self.insert, &self.gc, &self.class, &self.ins_size, &self.del_size].iter().any(|t| t.iter().sum::<f32>() <= 0.0) {
            return Err("a required distribution is empty");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_stops_at_good_cycles() {
        assert_eq!(low_suffix([40, 40, 10, 10, 10].into_iter()), 3);
        assert_eq!(low_suffix([10, 10, 40, 40].into_iter()), 0);
        assert_eq!(low_suffix([10, 25, 10].into_iter()), 3); // one better cycle does not end it
        assert_eq!((tail_group(0), tail_group(1), tail_group(10), tail_group(11), tail_group(9999)), (0, 1, 1, 2, TAILS - 1));
    }
}
