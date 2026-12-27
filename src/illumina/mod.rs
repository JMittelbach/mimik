pub mod flaws;
pub mod simulate;
pub mod train;

use crate::fasta::code;
use crate::model::{alphabet, chances, drawable};
use crate::net::{draw, Net, EXTRA, ROWS};
use crate::rng::Rng;
use crate::site::SPREADS;
use serde::{Deserialize, Serialize};

/// Numbers the network remembers. Twice as many did not help.
pub const MEMORY: usize = 32;
/// Reads fall into levels of mean quality, see `split`.
pub const LEVELS: usize = 32;
/// Reads differ in their number of errors far more than their qualities tell. Classes hold 0, 1, 2, 3 to 4, 5 to 8, 9 to
/// 16 and so on, the last one more than 128 errors.
pub const CLEAN: usize = 10;
pub fn clean(errors: usize) -> usize {
    if errors < 3 { errors } else { ((errors - 1).ilog2() as usize + 2).min(CLEAN - 1) }
}

/// Most errors that are told apart in one read.
pub const MOST: usize = 256;

/// Draws the number of errors of a read of this class. `number` weighs reads by their errors.
pub fn number(number: &[f32], class: usize, rng: &mut Rng) -> usize {
    if class < 3 { return class }
    let low = (1 << (class - 2)) + 1;
    let part = number.get(low..number.len().min(if class + 1 < CLEAN { 2 * low - 1 } else { usize::MAX })).unwrap_or(&[]);
    if part.iter().any(|&x| x > 0.0) { low + draw(part, rng) } else { low }
}

/// Errors still to come at each cycle, with that of the cycle itself. `wrong` lists the cycles with an error.
pub fn ahead(wrong: &[usize], cycles: usize) -> Vec<usize> {
    let mut left = vec![0; cycles];
    for &w in wrong { left[..=w].iter_mut().for_each(|x| *x += 1) }
    left
}

/// Fragment length groups of 100 bases. Long fragments sequence worse.
pub const SPANS: usize = 16;
/// Some reads collapse at one cycle and stay poor to their end. Rows of that part carry this class instead.
pub const FALLEN: usize = CLEAN + 1;
/// Where that happens, in equal parts of the read. The last entry means nowhere.
pub const FALLS: usize = 32;
/// Homopolymer lengths are pooled from here on.
pub const RUN: usize = 16;
/// Longest reads.
pub const CYCLES: usize = 1000;

/// Paired Illumina model. Flat tables are indexed left to right as documented.
#[derive(Serialize, Deserialize)]
pub struct Illumina {
    pub reads: u64,
    pub mean_identity: f64,
    /// Bases each mate reads when the fragment ends before the read does.
    pub adapter: [Vec<u8>; 2],
    /// Supported cycles per mate, native length first.
    pub lengths: Vec<usize>,
    /// Weight by fragment length in bases, including fragments shorter than a read.
    pub insert: Vec<f32>,
    /// Relative recovery by fragment GC percent.
    pub gc: Vec<f32>,
    /// Spread of coverage and of errors from place to place, see `uneven` and `site`.
    pub uneven: [f32; 3],
    pub site: [f32; SPREADS],
    /// Factors for the odds of a wrong base, [collapsed], and for the qualities, [collapsed][wrong][quality]. With them written
    /// reads hold as many errors at each quality as real ones, whatever the network missed.
    pub lift: [f32; 2],
    pub tilt: Vec<f32>,
    /// Joint weight of both mates' quality level, [fragment length group][level 1][level 2].
    pub level: Vec<f32>,
    /// Class of a read by its number of errors, [mate][level][class].
    pub clean: Vec<f32>,
    /// Where a read collapses, [mate][level][part of the read].
    pub fall: Vec<f32>,
    pub alphabet: Vec<u8>,
    /// Writes called bases and qualities, one tick per cycle.
    pub net: Net<MEMORY>,
    /// Probability of N by quality.
    pub no_call: Vec<f32>,
    /// Events per template base by homopolymer length.
    pub ins: Vec<f32>,
    pub del: Vec<f32>,
    /// Weight by event size, starting at one.
    pub ins_size: Vec<f32>,
    pub del_size: Vec<f32>,
    /// Chance that a base of the molecule itself is another one, [base][other]. Empty where nothing could be learned, and in
    /// models made before 27 December 2026.
    #[serde(default)]
    pub flaws: Vec<f32>,
    /// Weight of reads by their number of errors. With it a class means the errors still to come at a cycle. Without it, as in
    /// models made before 27 December 2026, it means those of the whole read, which then often got one more or less.
    #[serde(default)]
    pub number: Vec<f32>,
}

pub fn span(fragment: usize) -> usize {
    (fragment / 100).min(SPANS - 1)
}

/// TruSeq adapters, for data with too few short fragments to learn from. The last base repeats.
pub const ADAPTER: [&[u8]; 2] = [b"AGATCGGAAGAGCACACGTCTGAACTCCAGTCA", b"AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGTA"];

/// What happened to a base before its quality is drawn.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Call { Right, Wrong, Extra, AfterGap }

/// Quality table: the event, then the called base.
pub const EXTRAS: usize = 4 + 4;
pub fn extra(call: Call, base: usize) -> [u16; EXTRA] {
    [call as u16, 4 + base as u16]
}

const CYCLE: usize = 5 * 64;

/// Size of the tick table for this many cycles and quality values.
pub fn entries(cycles: usize, values: usize) -> usize {
    CYCLE + 2 * cycles + 5 * (values + 1) + 2 * LEVELS + CLEAN + 2
}

/// Every three neighbouring bases of a template as one number, starting `BEFORE` bases ahead of it. Unknown ones count as A.
pub fn trios(template: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut x = 0;
    let bases = template.iter().map(|&b| code(b) as u8 % 4).chain([0; 2]);
    out.resize(BEFORE - 2, 0);
    out.extend(bases.map(|b| { x = (x * 4 + b) % 64; x }));
}
const BEFORE: usize = 8;

/// Table rows of one cycle. `trio` comes from `trios` of what the molecule offers from the first cycle on and `at` is the
/// base that is due. `class` is `CLEAN` where the errors of a read are not known and `FALLEN` once it has collapsed. `last` gives the two previous qualities with `values` for none, `call` what happened in the cycle before.
#[allow(clippy::too_many_arguments)]
pub fn rows(trio: &[u8], at: usize, cycle: usize, mate: usize, level: usize, class: usize, last: [usize; 2], call: Call, cycles: usize, values: usize) -> [u16; ROWS] {
    let three = |j: usize| trio.get(at + j).map_or(0, |&x| x as usize);
    let quality = CYCLE + 2 * cycles;
    [
        three(BEFORE - 2), 64 + three(BEFORE - 5), 128 + three(0), 192 + three(BEFORE + 1), 256 + three(BEFORE - 1),
        CYCLE + mate * cycles + cycle, quality + call as usize * (values + 1) + last[0], quality + 4 * (values + 1) + last[1],
        quality + 5 * (values + 1) + mate * LEVELS + level, quality + 5 * (values + 1) + 2 * LEVELS + class,
    ].map(|x| x as u16)
}

/// Extends a template by the adapter and whatever the instrument reports after it.
pub fn extend(template: &mut Vec<u8>, adapter: &[u8], cycles: usize) {
    template.extend_from_slice(adapter);
    if template.len() < cycles + ROOM { template.resize(cycles + ROOM, adapter[adapter.len() - 1]) }
}
/// Template kept beyond the last cycle for deletions and for the bases ahead.
pub const ROOM: usize = 60;

impl Illumina {
    pub fn check(&self) -> std::result::Result<(), &'static str> {
        let k = self.alphabet.len();
        if !alphabet(&self.alphabet) {
            return Err("base qualities are invalid");
        }
        if !self.lengths.first().is_some_and(|&l| l <= CYCLES) || self.lengths.contains(&0) || self.lengths.windows(2).any(|x| x[0] <= x[1]) {
            return Err("read lengths are invalid");
        }
        let sizes = [
            (self.gc.len(), 101),
            (self.level.len(), SPANS * LEVELS * LEVELS),
            (self.net.entries, entries(self.lengths[0], k)),
            (self.net.extras, EXTRAS),
            (self.net.values, k),
            (self.clean.len(), 2 * LEVELS * CLEAN),
            (self.fall.len(), 2 * LEVELS * (FALLS + 1)),
            (self.no_call.len(), k),
            (self.ins.len(), RUN),
            (self.del.len(), RUN),
        ];
        if self.adapter.iter().any(|a| a.is_empty() || a.iter().any(|b| !b"ACGT".contains(b))) {
            return Err("adapters are invalid");
        }
        if sizes.iter().any(|(a, b)| a != b) || !self.net.check() {
            return Err("tables are incomplete");
        }
        if ![&self.no_call, &self.ins, &self.del].iter().all(|t| chances(t)) || self.ins.iter().zip(&self.del).any(|(a, b)| a + b > 1.0) {
            return Err("chances are invalid");
        }
        if !self.number.is_empty() && (self.number.len() > MOST + 1 || !drawable(&self.number, self.number.len())) {
            return Err("numbers of errors are invalid");
        }
        if !flaws::check(&self.flaws) {
            return Err("flaws of molecules are invalid");
        }
        if self.uneven.iter().chain(&self.site).any(|x| !(0.0..=2.0).contains(x)) {
            return Err("unevenness is invalid");
        }
        if self.tilt.len() != simulate::SLOTS * self.alphabet.len() || self.lift.iter().chain(&self.tilt).any(|x| !x.is_finite() || *x <= 0.0) {
            return Err("calibration is invalid");
        }
        let whole = |t: &[f32]| !t.is_empty() && drawable(t, t.len());
        if self.insert.len() < 2 || ![&self.insert[1..], &self.gc, &self.ins_size, &self.del_size].iter().all(|t| whole(t)) || self.ins_size.len().max(self.del_size.len()) > 256
            || !drawable(&self.level, LEVELS * LEVELS) || !drawable(&self.clean, CLEAN) || !drawable(&self.fall, FALLS + 1) {
            return Err("a distribution is empty or invalid");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_gets_as_many_errors_as_its_class_says() {
        assert_eq!(ahead(&[1, 3], 5), [2, 2, 1, 1, 0]);
        assert_eq!(ahead(&[], 3), [0; 3]);
        let (weights, mut rng) = (vec![1.0; MOST + 1], Rng::new(4, 0));
        for class in 0..CLEAN {
            let drawn: Vec<usize> = (0..3000).map(|_| number(&weights, class, &mut rng)).collect();
            assert!(drawn.iter().all(|&n| clean(n) == class), "{class}");
            // Every number of the class occurs.
            let all = (0..=MOST).filter(|&n| clean(n) == class).count();
            assert_eq!(drawn.iter().collect::<std::collections::HashSet<_>>().len(), all, "{class}");
        }
        // A class that no read showed gives its lowest number.
        assert_eq!([number(&[1.0, 1.0], 4, &mut rng), number(&[0.0; 9], 3, &mut rng)], [5, 3]);
    }

    #[test]
    fn rows_stay_inside_their_tables() {
        let mut t = b"TTTT".to_vec();
        extend(&mut t, ADAPTER[1], 20);
        assert_eq!((&t[4..8], t[t.len() - 1], t.len()), (&b"AGAT"[..], b'A', 20 + ROOM));
        let mut trio = Vec::new();
        trios(b"ACGT", &mut trio);
        assert_eq!(trio, [0, 0, 0, 0, 0, 0, 0, 1, 6, 27, 44, 48]); // ..., AAA, AAC, ACG, CGT, GTA, TAA
        trios(&t, &mut trio);
        let t = trio;
        assert_eq!(rows(&t, 0, 0, 0, 0, 0, [5, 5], Call::Right, 20, 5), [3, 64, 128, 192 + 63, 256 + 15, 320, 365, 389, 390, 454]);
        let top = rows(&t, 19, 19, 1, LEVELS - 1, FALLEN, [5, 5], Call::AfterGap, 20, 5);
        assert_eq!((top[5], top[6], top[7], top[9] as usize), (359, 383, 389, entries(20, 5) - 1));
        // After a deletion the bases move on while the cycle does not.
        assert_eq!(rows(&t, 1, 0, 0, 0, 0, [5, 5], Call::Right, 20, 5)[3], 192 + 60);
    }

    #[test]
    fn error_classes_double() {
        assert_eq!([0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 500].map(clean), [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9]);
    }
}
