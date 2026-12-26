//! Genome sampling, scheduling and output shared by every platform.

use crate::fasta::Contig;
use crate::rng::Rng;
use crate::Result;
use flate2::{write::GzEncoder, Compression};
use rayon::prelude::*;
use std::io::Write;

pub type Out = Box<dyn Write>;
/// Compressed records per output file with their totals.
pub type Block = std::result::Result<(Vec<Vec<u8>>, Totals), String>;

#[derive(Default, Clone, Copy)]
pub struct Totals {
    pub reads: u64,
    /// Read bases that stand on a reference base, right or wrong. Adapters, inserted bases and ragged ends do not.
    pub genomic: u64,
    /// Sum over the reads that hold any aligned base, and their number.
    pub identity: f64,
    pub scored: u64,
}

impl Totals {
    /// Counts one written read.
    pub fn read(&mut self, genomic: usize, right: usize, aligned: usize) {
        self.reads += 1;
        self.genomic += genomic as u64;
        if aligned > 0 {
            self.identity += right as f64 / aligned as f64;
            self.scored += 1;
        }
    }
    fn add(&mut self, o: &Totals) {
        self.reads += o.reads;
        self.genomic += o.genomic;
        self.identity += o.identity;
        self.scored += o.scored;
    }
    pub fn mean_identity(&self) -> f64 {
        self.identity / self.scored.max(1) as f64
    }
}

pub struct Place<'a> {
    pub hap: usize,
    /// Number that stands for the contig name.
    pub key: u64,
    pub contig: &'a Contig,
    /// Longest stretch without unknown bases.
    pub longest: usize,
}

/// What a simulation can read: stretches of known bases that hold the shortest usable read. Contigs are drawn by these
/// bases, and depth means depth over them. Everything else is left out of both.
pub struct Genome<'a> {
    pub places: Vec<Place<'a>>,
    ends: Vec<usize>,
    /// Bases per haplotype that can be read.
    pub size: f64,
    pub shortest: usize,
    /// Sequences that yield no read at all, and all known bases that cannot be read.
    pub left_out: (usize, usize),
}

impl<'a> Genome<'a> {
    pub fn new(haplotypes: &'a [Vec<Contig>], shortest: usize) -> Result<Self> {
        let (mut places, mut ends, mut sum, mut left_out) = (Vec::new(), Vec::new(), 0, (0, 0));
        for (hap, contigs) in haplotypes.iter().enumerate() {
            for contig in contigs {
                let n = contig.usable(shortest);
                left_out = (left_out.0 + (n == 0) as usize, left_out.1 + contig.usable(1) - n);
                if n == 0 { continue }
                sum += n;
                places.push(Place { hap: hap + 1, key: crate::uneven::name(&contig.name), contig, longest: contig.longest() });
                ends.push(sum);
            }
        }
        if places.is_empty() {
            return Err(format!("No reference sequence has {shortest} known bases in a row, the shortest usable length.").into());
        }
        Ok(Genome { places, ends, size: sum as f64 / haplotypes.len() as f64, shortest, left_out })
    }

    /// Share of all known bases that cannot be read.
    pub fn missing(&self) -> f64 {
        let out = self.left_out.1 as f64;
        out / (out + *self.ends.last().unwrap() as f64)
    }

    pub fn index(&self, rng: &mut Rng) -> usize {
        let u = rng.below(*self.ends.last().unwrap());
        self.ends.partition_point(|&e| e <= u)
    }

    pub fn pick(&self, rng: &mut Rng) -> &Place<'a> {
        &self.places[self.index(rng)]
    }
}

/// Start of `n` known bases that `keep` accepts. Where few places fit, one of them is drawn without asking `keep`.
pub fn start(contig: &Contig, n: usize, rng: &mut Rng, keep: impl Fn(usize) -> f64) -> Option<usize> {
    for _ in 0..40_000 {
        let s = rng.below(contig.seq.len() - n + 1);
        if rng.unit() < keep(s) && contig.all_known(s..s + n) { return Some(s) }
    }
    any(contig, n, rng)
}

/// Start of `n` known bases, all places alike.
pub fn anywhere(contig: &Contig, n: usize, rng: &mut Rng) -> Option<usize> {
    for _ in 0..100 {
        let s = rng.below(contig.seq.len() - n + 1);
        if contig.all_known(s..s + n) { return Some(s) }
    }
    any(contig, n, rng)
}

fn any(contig: &Contig, n: usize, rng: &mut Rng) -> Option<usize> {
    let fits = contig.places(n);
    if fits == 0 { return None }
    contig.place(n, rng.below(fits))
}

/// Concatenated gzip members form one valid file.
pub fn compress(text: Vec<u8>) -> Vec<u8> {
    let mut z = GzEncoder::new(Vec::with_capacity(text.len() / 2), Compression::new(4));
    z.write_all(&text).unwrap();
    z.finish().unwrap()
}

/// Runs independently seeded blocks in parallel and writes them in order.
pub fn run(blocks: u64, seed: u64, out: &mut [Out], mut progress: impl FnMut(f64),
           work: impl Fn(u64, &mut Rng) -> Block + Sync) -> Result<Totals> {
    let batch = rayon::current_num_threads() as u64 * 4;
    let mut totals = Totals::default();
    let mut at = 0;
    while at < blocks {
        let end = (at + batch).min(blocks);
        // Finished blocks wait only for their own batch, which bounds memory.
        let done: Vec<_> = (at..end).into_par_iter().map(|b| work(b, &mut Rng::new(seed, b))).collect();
        for r in done {
            let (text, t) = r?;
            totals.add(&t);
            for (o, x) in out.iter_mut().zip(&text) {
                o.write_all(x)?;
            }
        }
        at = end;
        progress(at as f64 / blocks as f64);
    }
    Ok(totals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_start_only_where_all_bases_are_known() {
        let mut seq = vec![b'N'; 100_000];
        seq[50_000..50_010].copy_from_slice(b"ACGTACGTAC");
        let mut rng = Rng::new(1, 1);
        let contig = Contig::new("x".into(), seq);
        for _ in 0..3 { assert!((50_000..=50_002).contains(&start(&contig, 8, &mut rng, |_| 0.0).unwrap())) }
        assert_eq!(start(&contig, 11, &mut rng, |_| 1.0), None);
    }

    #[test]
    fn depth_and_sampling_share_the_same_bases() {
        let contig = |name: &str, seq: &[u8]| Contig::new(name.into(), seq.to_vec());
        // Stretches of 4 and 6 bases, a contig that is too short, one of gaps only, and one whose bases are too scattered.
        let one = || vec![contig("a", b"ACGTNACGTACNN"), contig("short", b"ACG"), contig("gap", b"NNNNNNNNN"), contig("bits", b"ACNGTNACNGTNAC")];
        let two = vec![contig("a", b"ACGTACGTAC"), contig("b", b"ACGTACGT")];
        let haplotypes = [one(), two];
        let g = Genome::new(&haplotypes, 5).unwrap();
        assert_eq!(g.places.iter().map(|p| (p.hap, &p.contig.name[..], p.longest)).collect::<Vec<_>>(), [(1, "a", 6), (2, "a", 10), (2, "b", 8)]);
        assert_eq!((g.size, g.left_out), ((6.0 + 18.0) / 2.0, (3, 4 + 3 + 10)));
        assert!((g.missing() - 17.0 / 41.0).abs() < 1e-12);
        // Every contig is drawn as often as its share of the bases that count.
        let (mut rng, mut seen) = (Rng::new(1, 2), [0; 3]);
        for _ in 0..24_000 { seen[g.index(&mut rng)] += 1 }
        assert!(seen.iter().zip([6_000, 10_000, 8_000]).all(|(&n, x)| (n as i32 - x).abs() < 400), "{seen:?}");
        let scattered = [vec![contig("bits", b"ACNGT")]];
        assert!(Genome::new(&scattered, 5).is_err());
    }
}
