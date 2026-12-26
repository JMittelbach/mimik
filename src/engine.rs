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

/// Contigs weighted by known bases, so gaps receive no share.
pub struct Genome<'a> {
    pub places: Vec<Place<'a>>,
    ends: Vec<usize>,
}

impl<'a> Genome<'a> {
    pub fn new(haplotypes: &'a [Vec<Contig>], shortest: usize) -> Result<Self> {
        let (mut places, mut ends, mut known) = (Vec::new(), Vec::new(), 0);
        for (hap, contigs) in haplotypes.iter().enumerate() {
            for contig in contigs {
                let stretches = contig.seq.split(|&b| b == b'N').map(<[u8]>::len);
                let (n, longest) = stretches.fold((0, 0), |x, n| (x.0 + n, x.1.max(n)));
                if contig.seq.len() >= shortest && n * 2 > contig.seq.len().min(2 * shortest) {
                    known += n;
                    places.push(Place { hap: hap + 1, key: crate::uneven::name(&contig.name), contig, longest });
                    ends.push(known);
                }
            }
        }
        if places.is_empty() {
            return Err(format!("No reference sequence has {shortest} known bases, the shortest usable length.").into());
        }
        Ok(Genome { places, ends })
    }

    pub fn index(&self, rng: &mut Rng) -> usize {
        let u = rng.below(*self.ends.last().unwrap());
        self.ends.partition_point(|&e| e <= u)
    }

    pub fn pick(&self, rng: &mut Rng) -> &Place<'a> {
        &self.places[self.index(rng)]
    }
}

/// Start of `n` known bases that `keep` accepts. Where few places fit they are listed and drawn without asking `keep`.
pub fn start(seq: &[u8], n: usize, rng: &mut Rng, keep: impl Fn(usize) -> f64) -> Option<usize> {
    for _ in 0..40_000 {
        let s = rng.below(seq.len() - n + 1);
        if rng.unit() < keep(s) && !seq[s..s + n].contains(&b'N') { return Some(s) }
    }
    let mut known = 0;
    let fits: Vec<usize> = seq.iter().enumerate().filter_map(|(i, &b)| {
        known = if b == b'N' { 0 } else { known + 1 };
        (known >= n).then(|| i + 1 - n)
    }).collect();
    (!fits.is_empty()).then(|| fits[rng.below(fits.len())])
}

/// Mean known bases per haplotype. Unknown bases yield no reads, so they do not count towards depth.
pub fn genome(haplotypes: &[Vec<Contig>]) -> f64 {
    let known: usize = haplotypes.iter().flatten().map(|c| c.seq.iter().filter(|&&b| b != b'N').count()).sum();
    known as f64 / haplotypes.len() as f64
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
        for _ in 0..3 { assert!((50_000..=50_002).contains(&start(&seq, 8, &mut rng, |_| 0.0).unwrap())) }
        assert_eq!(start(&seq, 11, &mut rng, |_| 1.0), None);
        let contigs = [vec![Contig { name: "c".into(), seq: b"ACGTNACGTACNN".to_vec() }]];
        assert_eq!(Genome::new(&contigs, 5).unwrap().places[0].longest, 6);
    }
}
