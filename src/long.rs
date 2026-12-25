//! Long reads with base qualities. Errors are counted per homopolymer run, because an extra or missing base
//! cannot be placed inside one and its risk depends on the length of the whole run. The network takes one tick per
//! run. It sees six bases on either side, what happened before and how good the read is overall.

use crate::align::align;
use crate::bam::{mean, normalise, part, scan, split, Read};
use crate::engine::{self, compress, genome, Block, Genome, Out, Totals};
use crate::fasta::{code, complement, masks_variants, Contig};
use crate::net::{draw, Data, Mark, Net, Seen, State, Tick, EXTRA, PARTS, ROWS, SKIP};
use crate::rng::{Alias, Rng};
use crate::Result;
use noodles::sam::alignment::record::cigar::op::Kind;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::Range;
use std::path::Path;

/// Stretches of this many reference bases have a quality level of their own, because quality drifts along a read.
const STRETCH: usize = 500;
/// Stretches fall into levels of mean quality, whole reads into groups, see `split`.
const LEVELS: usize = 32;
const READS: usize = 16;
/// Equally large groups of read lengths. Longer HiFi molecules get fewer passes, short nanopore reads are worse.
const SPANS: usize = 8;
/// Longest run with a table row of its own.
const RUN: usize = 24;
const SIZES: usize = 10;
/// Length changes and foreign stretches from here on share one outcome and draw their size from a table.
const LARGE: usize = 3;
/// See `tag`.
const TAGS: usize = 42;
/// Outcomes of the previous run, the last one for the start of a read.
const PAST: usize = 29;
/// Longest stretch of unrelated bases at a read end. Longer clips are structural variation or chimeras.
const RAGGED: usize = 100;
/// Most folded reads kept.
const FOLDS: usize = 5000;
const LENGTHS: usize = 200;
/// Numbers the network remembers.
const MEMORY: usize = 64;
/// Runs used to train the network and passes over them.
const SAMPLE: f64 = 12e6;
const ROUNDS: usize = 4;
/// Bases written in each of so many rounds to correct the frequencies of outcomes.
const TRIALS: usize = 8_000_000;
const CORRECTIONS: usize = 8;

/// First row of each feature in the tick table. Five triplets of bases come first.
const OWN: usize = 5 * 64;
const LAST: usize = OWN + 4 * (RUN + 1);
const LEVEL: usize = LAST + PAST;
const QUALITY: usize = LEVEL + LEVELS;

fn run_group(n: usize) -> usize {
    match n { 0..=1 => 0, 2 => 1, 3..=4 => 2, 5..=7 => 3, _ => 4 }
}
const RUNS: usize = 5;

#[derive(Serialize, Deserialize)]
pub struct Long {
    pub reads: u64,
    pub mean_identity: f64,
    /// Read length range and weights in equal logarithmic steps.
    pub shortest: usize,
    pub longest: usize,
    pub lengths: Vec<f32>,
    /// Longest run seen often enough to learn from, by base. Longer ones behave like it.
    pub cap: [usize; 4],
    /// Weight of sizes from `LARGE` on, [longer or shorter][run group][size].
    pub size: Vec<f32>,
    /// Weight of foreign stretches from two bases on.
    pub foreign: Vec<f32>,
    /// Chance of unrelated bases at the start and end of a read, their number and qualities [previous quality][quality].
    pub ragged: Vec<f32>,
    pub ragged_size: Vec<f32>,
    pub ragged_quality: Vec<f32>,
    /// Share of reads that fold back, and seen folds as relative length, bases missed at the turn and read group.
    pub fold: f32,
    pub folds: Vec<(f32, u16, u8)>,
    /// Edges of the length groups and the weight of each read group within them, [length group][read group].
    pub spans: Vec<usize>,
    pub groups: Vec<f32>,
    /// Quality level of the next stretch, [read group][level before, last for the first stretch][level].
    pub drift: Vec<f32>,
    pub alphabet: Vec<u8>,
    /// Multiplies the odds of a wrong base, so that written reads hold as many as real ones.
    pub doubt: f32,
    pub net: Net<MEMORY>,
}

impl Long {
    pub fn check(&self) -> std::result::Result<(), &'static str> {
        let k = self.alphabet.len();
        let sizes = [
            (self.lengths.len(), LENGTHS), (self.size.len(), 2 * RUNS * SIZES), (self.foreign.len(), SIZES), (self.ragged.len(), 2),
            (self.ragged_size.len(), 2 * RAGGED), (self.ragged_quality.len(), (k + 1) * k), (self.drift.len(), READS * (LEVELS + 1) * LEVELS),
            (self.spans.len(), SPANS - 1), (self.groups.len(), SPANS * READS),
            (self.net.entries, QUALITY + k + 1), (self.net.extras, TAGS + k + 1), (self.net.values, k),
        ];
        if k == 0 || sizes.iter().any(|(a, b)| a != b) || self.shortest == 0 || self.longest < self.shortest || !self.net.check() {
            return Err("tables are incomplete");
        }
        let all = [&self.lengths, &self.size, &self.foreign, &self.ragged, &self.ragged_size, &self.ragged_quality, &self.drift, &self.groups];
        if !self.doubt.is_finite() || self.doubt <= 0.0 || self.cap.iter().any(|&c| c == 0 || c > RUN) || all.iter().any(|t| t.iter().any(|x| !x.is_finite() || *x < 0.0)) {
            return Err("tables contain invalid values");
        }
        if !(0.0..=1.0).contains(&self.fold) || (self.fold > 0.0 && self.folds.is_empty())
            || self.folds.iter().any(|f| !(0.0..=1.0).contains(&f.0) || f.2 as usize >= READS) {
            return Err("folded reads are invalid");
        }
        Ok(())
    }

    fn length(&self, u: f64) -> f64 {
        self.shortest as f64 * (self.longest as f64 / self.shortest as f64).powf(u)
    }
}

/// Sizes of ragged ends: exact up to 50 bases, then in steps of 10% up to about 5,000.
fn ragged_edge(i: usize) -> usize {
    if i < RAGGED / 2 { i + 1 } else { ((RAGGED / 2 + 1) as f64 * 1.1f64.powi((i - RAGGED / 2) as i32)) as usize }
}

/// The stretch that holds a base, by its distance from the start of a molecule of `len` bases.
fn stretch(distance: usize, len: usize) -> usize {
    (distance / STRETCH).min(stretches(len) - 1)
}

fn stretches(len: usize) -> usize {
    ((len + STRETCH / 2) / STRETCH).max(1)
}

/// Table rows for the run `at..at + len` in reading direction. Missing neighbours count as A.
fn context(seq: &[u8], at: usize, len: usize, reverse: bool, cap: &[usize; 4]) -> [u16; 6] {
    let base = |p: Option<usize>| p.and_then(|p| seq.get(p)).map_or(0, |&b| {
        code(if reverse { complement(b) } else { b }).min(3)
    });
    // Neighbours by distance, before and after the run as it is read.
    let side = |j: usize, before: bool| base(if before != reverse { at.checked_sub(j) } else { Some(at + len - 1 + j) });
    let three = |j: [usize; 3], before: bool| j.iter().fold(0, |x, &j| x * 4 + side(j, before));
    let own = base(Some(at));
    [
        three([3, 2, 1], true), 64 + three([6, 5, 4], true), 128 + three([1, 2, 3], false), 192 + three([4, 5, 6], false),
        256 + (side(1, true) * 4 + own) * 4 + side(1, false), OWN + own * (RUN + 1) + len.min(cap[own]),
    ].map(|x| x as u16)
}

/// Combines the outcome of one run into a table row for the next.
fn past(change: i32, sub: bool, foreign: bool) -> usize {
    (change.clamp(-(LARGE as i32), LARGE as i32) + LARGE as i32) as usize * 4 + 2 * sub as usize + foreign as usize
}

fn rows(context: [u16; 6], past: usize, level: usize, quality: usize) -> [u16; ROWS] {
    let mut out = [0; ROWS];
    out[..6].copy_from_slice(&context);
    out[6] = (LAST + past) as u16;
    out[7] = (LEVEL + level) as u16;
    out[8] = (QUALITY + quality) as u16;
    out[9] = out[8];
    out
}

/// What one read shows for one reference run.
#[derive(Default, Clone)]
pub struct Step {
    pub start: usize,
    pub len: usize,
    pub base: u8,
    pub gained: usize,
    pub lost: usize,
    /// First substitution as (position, called base).
    pub sub: Option<(usize, u8)>,
    pub foreign: usize,
}

impl Step {
    fn change(&self) -> i32 {
        self.gained as i32 - self.lost as i32
    }

    /// The three outcomes of the network, with bases turned to the read by `turn`.
    fn outcome(&self, turn: impl Fn(u8) -> u8) -> [u8; 3] {
        let most = LARGE as i32;
        [(self.change().clamp(-most, most) + most) as u8, turn(self.sub.map_or(self.base, |(_, b)| b)), self.foreign.min(2) as u8]
    }
}

/// Role of one read base.
#[derive(Clone, Copy, PartialEq)]
pub enum Role { Run, Sub, Foreign }

/// Splits an alignment into reference runs. `bases` gives (query index, step, role) for every aligned read base.
pub fn walk(r: &Read, seq: &[u8], steps: &mut Vec<Step>, bases: &mut Vec<(usize, usize, Role)>) {
    steps.clear();
    bases.clear();
    let end = r.start + r.ops.iter().filter(|(k, _)| k.consumes_reference()).map(|(_, n)| n).sum::<usize>();
    if end > seq.len() {
        return;
    }
    let mut p = r.start;
    while p < end {
        let len = seq[p..end].iter().take_while(|&&b| b == seq[p]).count();
        steps.push(Step { start: p, len, base: seq[p], ..Default::default() });
        p += len;
    }
    let (mut p, mut i, mut s) = (r.start, 0, 0);
    let forward = |p: usize, s: &mut usize, steps: &[Step]| {
        while *s + 1 < steps.len() && p >= steps[*s].start + steps[*s].len {
            *s += 1;
        }
    };
    for &(kind, n) in &r.ops {
        match kind {
            Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => for j in 0..n {
                forward(p + j, &mut s, steps);
                let b = r.seq[i + j];
                let same = b == steps[s].base;
                if !same && steps[s].sub.is_none() {
                    steps[s].sub = Some((p + j, b));
                }
                bases.push((i + j, s, if same { Role::Run } else { Role::Sub }));
            },
            Kind::Insertion => {
                forward(p, &mut s, steps);
                let extra = &r.seq[i..i + n];
                // Aligners place an extra base at either edge of its run.
                let own = |s: usize| extra.iter().all(|&b| b == steps[s].base);
                let at = if own(s) { Some(s) } else if s > 0 && steps[s].start == p && own(s - 1) { Some(s - 1) } else { None };
                match at {
                    Some(x) => steps[x].gained += n,
                    None => steps[s].foreign += n,
                }
                bases.extend((i..i + n).map(|q| (q, at.unwrap_or(s), if at.is_some() { Role::Run } else { Role::Foreign })));
            }
            Kind::Deletion => for j in 0..n {
                forward(p + j, &mut s, steps);
                steps[s].lost += 1;
            },
            _ => {}
        }
        if kind.consumes_reference() { p += n }
        if kind.consumes_read() { i += n }
    }
}

/// What the quality of a read base depends on. The first base of a run carries the doubt about its length, so it
/// is kept by length. Later bases follow their position. `n` counts the bases read for a run of `len`.
fn tag(role: Role, len: usize, at: usize, n: usize, wrong: bool) -> usize {
    match role {
        Role::Sub => 40,
        Role::Foreign => 41,
        Role::Run if at == 0 => 2 * (match len { 0..=8 => len.max(1) - 1, 9..=10 => 8, 11..=13 => 9, _ => 10 }) + wrong as usize,
        Role::Run => {
            let position = if at + 1 >= n { 2 } else { (at > 2) as usize };
            22 + (match len { 0..=4 => 0, 5..=7 => 1, _ => 2 } * 3 + position) * 2 + wrong as usize
        }
    }
}

/// Stretch of a step in reading direction.
fn place(steps: &[Step], j: usize, reverse: bool) -> usize {
    let (a, b) = (steps[0].start, steps[steps.len() - 1].start + steps[steps.len() - 1].len);
    stretch(if reverse { b - steps[j].start - steps[j].len } else { steps[j].start - a }, b - a)
}

/// Mean quality of every stretch in reading direction. An empty stretch repeats the one before.
fn means_of(r: &Read, steps: &[Step], bases: &[(usize, usize, Role)]) -> Vec<f64> {
    let last = &steps[steps.len() - 1];
    let mut sum = vec![(0.0, 0.0); stretches(last.start + last.len - steps[0].start)];
    for &(q, j, _) in bases {
        let x = &mut sum[place(steps, j, r.reverse)];
        *x = (x.0 + r.qual[q] as f64, x.1 + 1.0);
    }
    let mut before = 0.0;
    sum.iter().map(|x| { if x.1 > 0.0 { before = x.0 / x.1 } before }).collect()
}

/// A random piece with this share of `n` places. Pieces of all reads represent the few poor ones, which hold a large
/// part of all errors, far better than a sample of whole reads.
fn piece(n: usize, share: f64, rng: &mut Rng) -> Range<usize> {
    let size = ((n as f64 * share + rng.unit()) as usize).min(n);
    let start = rng.below(n - size + 1);
    start..start + size
}

/// Adds the steps `wanted` of a walked alignment to the training data, all in reading direction.
#[allow(clippy::too_many_arguments)]
fn collect(r: &Read, seq: &[u8], steps: &[Step], bases: &[(usize, usize, Role)], known: impl Fn(usize) -> bool,
           index: &[usize; 94], values: usize, levels: &[usize], cap: &[usize; 4], wanted: Range<usize>, out: &mut Data) {
    out.starts.push(out.ticks.len() as u32);
    let turn = |b: u8| code(if r.reverse { complement(b) } else { b }).min(3) as u8;
    let base = |j: usize| bases[if r.reverse { bases.len() - 1 - j } else { j }];
    let (mut at, mut gone, mut last, mut before) = (0, false, values, PAST - 1);
    for i in 0..wanted.end {
        let j = if r.reverse { steps.len() - 1 - i } else { i };
        let s = &steps[j];
        let begin = at;
        while at < bases.len() && base(at).1 == j { at += 1 }
        let context = context(seq, s.start, s.len, r.reverse, cap);
        let inside = i >= wanted.start;
        if inside { out.ticks.push(Tick {
            rows: rows(context, before, levels[place(steps, j, r.reverse)], last),
            outcome: s.outcome(turn),
            known: known(j),
            at: out.marks.len() as u32,
        }) }
        let own = (begin..at).filter(|&x| base(x).2 != Role::Foreign).count();
        let mut k = 0;
        for x in begin..at {
            let (q, _, role) = base(x);
            let value = index[(r.qual[q] as usize).min(93)];
            let tag = tag(role, s.len, k, own, s.change() != 0 || (gone && k == 0));
            if inside { out.marks.push(Mark { extra: extra(tag, last), value: if known(j) { value as u8 } else { SKIP } }) }
            last = value;
            k += (role != Role::Foreign) as usize;
        }
        gone = begin == at;
        before = past(s.change(), s.sub.is_some(), s.foreign > 0);
    }
}

fn extra(tag: usize, last: usize) -> [u16; EXTRA] {
    [tag as u16, (TAGS + last) as u16]
}

/// Evenly spaced entries when there are too many.
fn thin(folds: Vec<(f32, u16, u8)>) -> Vec<(f32, u16, u8)> {
    let step = folds.len().div_ceil(FOLDS).max(1);
    folds.into_iter().step_by(step).collect()
}

/// Rare moves borrow from all moves of their own read group, which keeps poor reads poor along their whole length.
fn smooth(drift: &mut [f32]) {
    for group in drift.chunks_mut((LEVELS + 1) * LEVELS) {
        let mut all = vec![0.01 / LEVELS as f32; LEVELS];
        group.iter().enumerate().for_each(|(i, x)| all[i % LEVELS] += x);
        normalise(&mut all);
        group.iter_mut().enumerate().for_each(|(i, x)| *x += 2.0 * all[i % LEVELS]);
        group.chunks_mut(LEVELS).for_each(normalise);
    }
}

fn usable(r: &Read) -> bool {
    r.mapq >= 20 && !r.hard && r.seq.len() >= 100
}

/// Depth and one difference on each strand. Long runs also count the more accurate half of the reads.
type Allele = (i64, [u32; 2], [u32; 2]);

/// Whether the sample itself differs here. Variants appear on both strands, while errors that recur at one place
/// mostly do so on one. Long runs fail often, so there only the more accurate reads decide.
fn variant(len: usize, all: [u32; 2], best: [u32; 2], alleles: &[Allele]) -> bool {
    let long = len > 4;
    let depth = if long { best } else { all };
    alleles.iter().any(|a| {
        let n = if long { a.2 } else { a.1 };
        n[0] + n[1] >= 3 && (0..2).all(|s| n[s] as f64 >= if long { 0.3 } else { 0.2 } * depth[s].max(1) as f64)
    })
}

fn allele(s: &Step) -> Option<i64> {
    if let Some((p, b)) = s.sub {
        Some(1000 + ((p - s.start) * 4 + code(b).min(3)) as i64)
    } else if s.foreign > 0 {
        Some(-1000 - s.foreign as i64)
    } else {
        (s.change() != 0).then(|| (s.change() as i64).clamp(-99, 99))
    }
}

pub fn train(bam: &Path, reference: &[Contig]) -> Result<Long> {
    // Pass one finds read lengths, qualities and the read quality that marks the better 60%.
    let mut means = vec![0u64; 94 * 64];
    let mut lengths: Vec<u32> = Vec::new();
    let mut used = [false; 94];
    let mut aligned = 0f64;
    scan(bam, reference, false, |r| {
        if r.hard { return }
        lengths.push(r.seq.len() as u32);
        if usable(r) {
            aligned += r.seq.len() as f64;
            means[(mean(r.aligned()) * 64.0) as usize] += 1;
            r.qual.iter().for_each(|&q| used[(q as usize).min(93)] = true);
        }
    })?;
    let total: u64 = means.iter().sum();
    if total < 200 {
        return Err(format!("Only {total} usable long reads. Training needs at least 200.").into());
    }
    let alphabet: Vec<u8> = (0..94).filter(|&q| used[q as usize]).collect();
    if alphabet.len() < 3 {
        return Err("Base qualities carry no information. Reads such as PacBio CLR are not supported yet.".into());
    }
    let mut index = [0usize; 94];
    alphabet.iter().enumerate().for_each(|(i, &q)| index[q as usize] = i);
    let mut below = 0;
    let bar = means.iter().position(|&n| { below += n; below as f64 > 0.4 * total as f64 }).unwrap_or(0);
    let better = |r: &Read| (mean(r.aligned()) * 64.0) as usize > bar;

    // Pass two collects every difference to find variants.
    let mut local = vec![0u64; 94 * 64];
    let mut found: HashMap<(usize, usize), (usize, Vec<Allele>)> = HashMap::new();
    // Depth by [forward, reverse] for all reads, then for the better ones.
    let mut depth: Vec<[Vec<i32>; 4]> = reference.iter().map(|_| std::array::from_fn(|_| Vec::new())).collect();
    let (mut steps, mut bases) = (Vec::new(), Vec::new());
    scan(bam, reference, false, |r| {
        if !usable(r) { return }
        let (good, strand) = (better(r), r.reverse as usize);
        let seq = &reference[r.contig].seq;
        walk(r, seq, &mut steps, &mut bases);
        let Some(last) = steps.last() else { return };
        means_of(r, &steps, &bases).iter().for_each(|x| local[(x * 64.0) as usize] += 1);
        for (which, d) in depth[r.contig].iter_mut().enumerate() {
            if d.is_empty() { d.resize(seq.len() + 1, 0) }
            if which == strand || (good && which == 2 + strand) {
                d[r.start] += 1;
                d[last.start + last.len] -= 1;
            }
        }
        for s in &steps {
            if let Some(a) = allele(s) {
                let list = &mut found.entry((r.contig, s.start)).or_insert_with(|| (s.len, Vec::new())).1;
                let i = list.iter().position(|x| x.0 == a).unwrap_or_else(|| { list.push((a, [0; 2], [0; 2])); list.len() - 1 });
                list[i].1[strand] += 1;
                list[i].2[strand] += good as u32;
            }
        }
    })?;
    for d in depth.iter_mut().flatten() {
        for i in 1..d.len() { d[i] += d[i - 1] }
    }
    let at = |c: usize, p: usize, i: usize| [depth[c][i][p] as u32, depth[c][i + 1][p] as u32];
    let masked = masks_variants(reference);
    let variants: HashSet<(usize, usize)> = found.iter().filter(|_| !masked)
        .filter(|(&(c, p), (len, list))| variant(*len, at(c, p, 0), at(c, p, 2), list)).map(|(&k, _)| k).collect();
    drop(found);

    // Pass three keeps a random part of the reads for the network and measures the rest from all of them.
    let k = alphabet.len();
    let (groups, cuts) = (split(&means, READS), split(&local, LEVELS));
    let mut drift = vec![0f32; READS * (LEVELS + 1) * LEVELS];
    lengths.sort_unstable();
    let spans: Vec<usize> = (1..SPANS).map(|i| lengths[i * lengths.len() / SPANS] as usize).collect();
    let mut quality = vec![0.1f32; SPANS * READS];
    let keep = (SAMPLE * 1.35 / aligned).min(1.0);
    let mut rng = Rng::new(1, 0);
    let mut data = Data::default();
    let mut lengths_seen = [[0u64; RUN + 1]; 4];
    let (mut size, mut foreign) = (vec![0f32; 2 * RUNS * SIZES], vec![0f32; SIZES]);
    let (mut ragged, mut ragged_seen, mut ragged_size, mut ragged_quality) = ([0f32; 2], 0f32, vec![0f32; 2 * RAGGED], vec![0f32; (k + 1) * k]);
    let mut clips: Vec<Vec<u8>> = Vec::new();
    let mut folds = Vec::new();
    let mut trials: Vec<(Vec<u8>, usize, usize)> = Vec::new();
    let (mut identity, mut reads) = (0.0, 0u64);
    scan(bam, reference, false, |r| {
        if !usable(r) { return }
        let seq = &reference[r.contig].seq;
        walk(r, seq, &mut steps, &mut bases);
        if steps.len() < 3 { return }
        reads += 1;
        let ends = steps.len() - 1;
        // Partial runs at read ends, thinly covered sites and the neighbours of unknown bases teach nothing.
        let known = |j: usize| {
            let s = &steps[j];
            let covered = at(r.contig, s.start, 0);
            let open = j > 0 && j < ends && covered[0] + covered[1] >= 8 && covered[0].min(covered[1]) >= 3
                && [j - 1, j, j + 1].iter().all(|&i| code(steps[i].base) < 4);
            open && ![j - 1, j, j + 1].iter().any(|&i| variants.contains(&(r.contig, steps[i].start)))
        };
        let (mut good, mut bad) = (0.0, 0.0);
        for (j, s) in steps.iter().enumerate() {
            if !known(j) { continue }
            lengths_seen[code(if r.reverse { complement(s.base) } else { s.base })][s.len.min(RUN)] += 1;
            let n = s.change().unsigned_abs() as usize;
            if n >= LARGE { size[((s.change() < 0) as usize * RUNS + run_group(s.len)) * SIZES + (n - LARGE).min(SIZES - 1)] += 1.0 }
            if s.foreign >= 2 { foreign[(s.foreign - 2).min(SIZES - 1)] += 1.0 }
            let wrong = s.sub.is_some() as u8 as f64;
            good += (s.len as f64 - s.change().min(0).unsigned_abs() as f64 - wrong).max(0.0);
            bad += s.change().unsigned_abs() as f64 + s.foreign as f64 + wrong;
        }
        if good + bad > 0.0 { identity += good / (good + bad) }
        let levels: Vec<usize> = means_of(r, &steps, &bases).iter().map(|&x| part(&cuts, x)).collect();
        let (group, mut before) = (part(&groups, mean(r.aligned())), LEVELS);
        quality[spans.partition_point(|&x| x <= r.seq.len()) * READS + group] += 1.0;
        for &level in &levels {
            drift[(group * (LEVELS + 1) + before) * LEVELS + level] += 1.0;
            before = level;
        }
        let wanted = piece(steps.len(), keep, &mut rng);
        if !wanted.is_empty() { collect(r, seq, &steps, &bases, known, &index, k, &levels, &[RUN; 4], wanted, &mut data) }
        let source = &seq[steps[0].start..steps[ends].start + steps[ends].len];
        let wanted = piece(source.len(), TRIALS as f64 / aligned, &mut rng);
        if !wanted.is_empty() {
            // Unknown bases become random ones.
            let from = if r.reverse { source.len() - wanted.end } else { wanted.start };
            let mut t: Vec<u8> = source[wanted].iter().map(|&b| if code(b) > 3 { b"ACGT"[rng.below(4)] } else { b }).collect();
            if r.reverse { t = t.iter().rev().map(|&b| complement(b)).collect() }
            trials.push((t, from, source.len()));
        }
        if let Some(f) = r.fold { folds.push((f.ratio, f.skip as u16, part(&groups, f.quality) as u8)) }
        // An alignment that stops at the edge of the reference clips good bases.
        if r.fold.is_none() && r.start >= 200 && steps[ends].start + 200 < seq.len() {
            ragged_seen += 1.0;
            let (n, usual) = (r.ops.len(), mean(r.aligned()));
            for (at, (kind, size)) in [(0, r.ops[0]), (1, r.ops[n - 1])] {
                if kind != Kind::SoftClip || size >= ragged_edge(RAGGED) { continue }
                let clip = if at == 0 { &r.qual[..size] } else { &r.qual[r.qual.len() - size..] };
                // Long clips of good bases come from a sample that differs from the reference.
                if size <= 100 || mean(clip) < usual / 2.0 {
                    let end = at ^ r.reverse as usize;
                    ragged[end] += 1.0;
                    ragged_size[end * RAGGED + (1..RAGGED).find(|&i| size < ragged_edge(i)).unwrap_or(RAGGED) - 1] += 1.0;
                    let turn = |q: &u8| index[(*q as usize).min(93)] as u8;
                    clips.push(if r.reverse { clip.iter().rev().map(turn).collect() } else { clip.iter().map(turn).collect() });
                }
            }
        }
    })?;
    if data.ticks.iter().filter(|t| t.known).count() < 300_000 {
        return Err("Too little sequence is covered at 8x or more to separate errors from variants. Use a deeper BAM or region.".into());
    }
    // A row needs about 300 runs to be learned.
    let cap = lengths_seen.map(|n| (1..=RUN).rev().find(|&l| n[l..].iter().sum::<u64>() >= 300).unwrap_or(1));
    for t in &mut data.ticks {
        let own = t.rows[5] as usize - OWN;
        t.rows[5] = (OWN + own / (RUN + 1) * (RUN + 1) + (own % (RUN + 1)).min(cap[own / (RUN + 1)])) as u16;
    }
    data.close();
    let net = Net::train(&data, QUALITY + k + 1, TAGS + k + 1, k, ROUNDS, |round, loss| {
        if std::env::var_os("MIMIK_LOSS").is_some() { eprintln!("round {round} errors {:.5} qualities {:.5}", loss[0], loss[1]) }
    });
    for row in size.chunks_mut(SIZES).chain([&mut foreign[..]]) {
        row.iter_mut().enumerate().for_each(|(i, x)| *x += 1.0 / (i + 1).pow(2) as f32);
        normalise(row);
    }

    smooth(&mut drift);
    for clip in &clips {
        let mut prev = k;
        for &q in clip {
            ragged_quality[prev * k + q as usize] += 1.0;
            prev = q as usize;
        }
    }
    ragged_quality.iter_mut().for_each(|x| *x += 0.01);
    ragged_quality.chunks_mut(k).for_each(normalise);
    for row in ragged_size.chunks_mut(RAGGED) { row[0] += 1.0; normalise(row) }
    // The outermost 0.1% are dropped. They would stretch the range for a handful of reads.
    let edge = lengths.len() / 1000;
    let kept = &lengths[edge..lengths.len() - edge];
    let (shortest, longest) = (kept[0].max(1) as usize, kept[kept.len() - 1] as usize + 1);
    let mut histogram = vec![0f32; LENGTHS];
    for &n in kept {
        let x = (n as f64 / shortest as f64).ln() / (longest as f64 / shortest as f64).ln();
        histogram[((x * LENGTHS as f64) as usize).min(LENGTHS - 1)] += 1.0;
    }
    normalise(&mut histogram);
    let mut model = Long {
        reads, mean_identity: identity / reads.max(1) as f64, shortest, longest, lengths: histogram, cap, size, foreign,
        ragged: ragged.iter().map(|x| x / ragged_seen.max(1.0)).collect(), ragged_size, ragged_quality, drift, alphabet, net, doubt: 1.0,
        fold: folds.len() as f32 / reads.max(1) as f32, folds: thin(folds),
        spans, groups: { quality.chunks_mut(READS).for_each(normalise); quality },
    };
    let mut real = data.seen(k);
    real.wrong = data.ticks.iter().filter(|t| t.known && t.outcome[1] as usize != (t.rows[5] as usize - OWN) / (RUN + 1)).count() as u64;
    for _ in 0..CORRECTIONS {
        let t = Tables::new(&model);
        let written = trials.par_iter().enumerate().map(|(i, (template, from, length))| {
            let mut seen = Seen::new(k);
            let mut r = Read::default();
            let mut path = Vec::new();
            sequence(&model, &t, template, Order { from: *from, length: *length, group: None, ends: [true; 2] }, &mut r.seq, &mut r.qual, Some(&mut path), &mut seen, &mut Rng::new(2, i as u64));
            recount(template, r, &path, &mut seen);
            seen
        }).reduce(|| Seen::new(k), Seen::merge);
        if std::env::var_os("MIMIK_LOSS").is_some() {
            let share = |s: &Seen| s.errors.map(|x| (1e6 * x as f64 / s.errors[..7].iter().sum::<u64>() as f64) as u64);
            let mean = |s: &Seen| s.qualities.iter().zip(&model.alphabet).map(|(&n, &q)| n as f64 * q as f64).sum::<f64>() / s.qualities.iter().sum::<u64>() as f64;
            eprintln!("outcomes per million real {:?} {:.2} written {:?} {:.2} wrong {} of {} and {} of {}", share(&real), mean(&real), share(&written), mean(&written),
                real.wrong, real.errors[..7].iter().sum::<u64>(), written.wrong, written.errors[..7].iter().sum::<u64>());
        }
        model.net.correct(&real, &written);
        let rate = |s: &Seen| (s.wrong + 1) as f32 / s.errors[..PARTS[1]].iter().sum::<u64>().max(1) as f32;
        model.doubt *= (rate(&real) / rate(&written)).sqrt();
    }
    Ok(model)
}

/// Reads per independently seeded block.
const BLOCK: usize = 64;

pub struct Job<'a> {
    pub model: &'a Long,
    pub haplotypes: &'a [Vec<Contig>],
    pub coverage: f64,
    pub seed: u64,
}

struct Tables {
    size: Alias,
    foreign: Alias,
    ragged_size: Alias,
    ragged_quality: Alias,
    drift: Alias,
    groups: Alias,
}

impl Tables {
    fn new(m: &Long) -> Self {
        Tables {
            size: Alias::new(&m.size, SIZES),
            foreign: Alias::new(&m.foreign, SIZES),
            ragged_size: Alias::new(&m.ragged_size, RAGGED),
            ragged_quality: Alias::new(&m.ragged_quality, m.alphabet.len()),
            drift: Alias::new(&m.drift, LEVELS),
            groups: Alias::new(&m.groups, READS),
        }
    }
}

pub fn run(job: &Job, out: &mut [Out], progress: impl FnMut(f64)) -> Result<Totals> {
    let m = job.model;
    let t = Tables::new(m);
    let places = Genome::new(job.haplotypes, m.shortest.min(1000))?;
    // Choosing every molecule first fixes the exact depth independently of threads.
    let lengths = Alias::new(&m.lengths, LENGTHS);
    let target = (job.coverage * genome(job.haplotypes)).round() as u64;
    let mut rng = Rng::new(job.seed, u64::MAX);
    let (mut plan, mut sum) = (Vec::new(), 0u64);
    while sum < target {
        let place = places.index(&mut rng);
        let n = m.length((lengths.sample(0, &mut rng) as f64 + rng.unit()) / LENGTHS as f64) as usize;
        let n = n.clamp(1, places.places[place].contig.seq.len());
        // The last read is kept when that brings the total closer.
        if sum + n as u64 / 2 > target && !plan.is_empty() { break }
        sum += n as u64;
        plan.push((place as u32, n as u32));
    }
    engine::run(plan.len().div_ceil(BLOCK) as u64, job.seed, out, progress, |b, rng| {
        let first = b as usize * BLOCK;
        block(m, &t, &places, first, &plan[first..(first + BLOCK).min(plan.len())], rng)
    })
}

fn block(m: &Long, t: &Tables, places: &Genome, first: usize, plan: &[(u32, u32)], rng: &mut Rng) -> Block {
    let mut text = Vec::new();
    let mut totals = Totals::default();
    let (mut template, mut seq, mut qual) = (Vec::new(), Vec::new(), Vec::new());
    let mut seen = Seen::new(m.alphabet.len());
    for (i, &(place, n)) in plan.iter().enumerate() {
        let (place, total) = (&places.places[place as usize], n as usize);
        let fold = (rng.unit() < m.fold as f64).then(|| m.folds[rng.below(m.folds.len())]);
        let n = fold.map_or(total, |f| ((total as f64 / (1.0 + f.0 as f64)) as usize).max(1));
        let whole = &place.contig.seq;
        let start = (0..10_000).map(|_| rng.below(whole.len() - n + 1)).find(|&s| !whole[s..s + n].contains(&b'N'))
            .ok_or_else(|| format!("Could not place a {n} base read on {}. It may contain too many unknown bases.", place.contig.name))?;
        let forward = rng.next() >> 63 == 0;
        template.clear();
        if forward {
            template.extend_from_slice(&whole[start..start + n]);
        } else {
            template.extend(whole[start..start + n].iter().rev().map(|&b| complement(b)));
        }
        seq.clear();
        qual.clear();
        write!(text, "@read_{} hap={} ref={}:{}-{}", first + i + 1, place.hap, place.contig.name, start + 1, start + n).unwrap();
        let sign = |forward: bool| if forward { "+" } else { "-" };
        let mut strand = sign(forward).to_string();
        // A read that folds back repeats the end of its molecule along the other strand.
        let back = fold.map(|f| (turn(n, total - n, f.1 as usize), f.2 as usize)).filter(|b| !b.0.is_empty());
        let (mut right, mut aligned) = sequence(m, t, &template, Order { from: 0, length: n, group: None, ends: [true, back.is_none()] }, &mut seq, &mut qual, None, &mut seen, rng);
        if let Some((part, group)) = back {
            let (a, b) = if forward { (start + part.start, start + part.end) } else { (start + n - part.end, start + n - part.start) };
            write!(text, ",{}:{}-{}", place.contig.name, a + 1, b).unwrap();
            strand = format!("{strand},{}", sign(!forward));
            template = template[part].iter().rev().map(|&b| complement(b)).collect();
            let more = sequence(m, t, &template, Order { from: 0, length: template.len(), group: Some(group), ends: [false, true] }, &mut seq, &mut qual, None, &mut seen, rng);
            right += more.0;
            aligned += more.1;
        }
        writeln!(text, " strand={strand}").unwrap();
        text.extend_from_slice(&seq);
        text.extend_from_slice(b"\n+\n");
        text.extend_from_slice(&qual);
        text.push(b'\n');
        totals.reads += 1;
        totals.genomic += total as u64;
        totals.identity += right as f64 / aligned.max(1) as f64;
        totals.scored += 1;
    }
    Ok((vec![compress(text)], totals))
}

/// The part of a molecule of `n` bases that a fold reads again, `size` bases long and `skip` before the end.
fn turn(n: usize, size: usize, skip: usize) -> Range<usize> {
    let end = n.saturating_sub(skip);
    end.saturating_sub(size)..end
}

/// Replaces the errors written by those that an aligner reports.
fn recount(template: &[u8], mut r: Read, path: &[usize], seen: &mut Seen) {
    let (first, end) = (path[0], path[template.len()]);
    r.seq = r.seq[first..end].to_vec();
    r.ops = align(template, &r.seq, &path.iter().map(|x| x - first).collect::<Vec<_>>());
    let (mut steps, mut bases) = (Vec::new(), Vec::new());
    walk(&r, template, &mut steps, &mut bases);
    seen.errors = Default::default();
    seen.wrong = 0;
    for s in &steps {
        s.outcome(|b| code(b) as u8).iter().enumerate().for_each(|(i, &x)| seen.errors[PARTS[i] + x as usize] += 1);
        seen.wrong += s.sub.is_some() as u64;
    }
}

/// A base that belongs to neither neighbour. One that did would only lengthen a run.
fn stranger(before: u8, after: u8, rng: &mut Rng) -> u8 {
    loop {
        let b = b"ACGT"[rng.below(4)];
        if b != before && b != after { return b }
    }
}

/// How to write a template that is all or part of a read.
struct Order {
    /// Where the template starts in the whole read and the length of that. Quality differs between start and middle.
    from: usize,
    length: usize,
    /// Read group, drawn by length when not given.
    group: Option<usize>,
    /// Whether the start and end may be ragged.
    ends: [bool; 2],
}

/// Appends a template to a read. Returns matching bases and aligned columns.
/// `path` receives the read position of every template base and the end.
#[allow(clippy::too_many_arguments)]
fn sequence(m: &Long, t: &Tables, template: &[u8], order: Order, seq: &mut Vec<u8>, qual: &mut Vec<u8>,
            mut path: Option<&mut Vec<usize>>, seen: &mut Seen, rng: &mut Rng) -> (usize, usize) {
    let values = m.alphabet.len();
    let span = m.spans.partition_point(|&x| x <= order.length);
    let (group, mut level) = (order.group.unwrap_or_else(|| t.groups.sample(span, rng)), LEVELS);
    let levels: Vec<usize> = (0..stretches(order.length)).map(|_| {
        level = t.drift.sample(group * (LEVELS + 1) + level, rng);
        level
    }).collect();
    let mut state = State::default();
    let (mut right, mut aligned, mut last, mut before, mut gone) = (0, 0, values, PAST - 1, false);
    let (mut odds, mut weights) = ([0f32; 14], [0f32; 94]);
    let ragged = |end: usize, seq: &mut Vec<u8>, qual: &mut Vec<u8>, rng: &mut Rng| {
        if order.ends[end] && rng.unit() < m.ragged[end] as f64 {
            let mut prev = values;
            let i = t.ragged_size.sample(end, rng);
            for _ in 0..ragged_edge(i) + rng.below(ragged_edge(i + 1) - ragged_edge(i)) {
                prev = t.ragged_quality.sample(prev, rng);
                seq.push(b"ACGT"[rng.below(4)]);
                qual.push(m.alphabet[prev] + 33);
            }
        }
    };
    ragged(0, seq, qual, rng);
    let mut p = 0;
    while p < template.len() {
        let base = template[p];
        let begin = seq.len();
        let len = template[p..].iter().take_while(|&&b| b == base).count();
        let rows = rows(context(template, p, len, false, &m.cap), before, levels[stretch(order.from + p, order.length)], last);
        m.net.tick(&rows, &mut state);
        m.net.errors(&rows, &state, &mut odds);
        for b in (0..4).filter(|&b| b != code(base)) { odds[PARTS[1] + b] *= m.doubt }
        let mut part = |i: usize, rng: &mut Rng| {
            let x = draw(&odds[PARTS[i]..PARTS[i + 1]], rng);
            seen.errors[PARTS[i] + x] += 1;
            x
        };
        let change = part(0, rng) as i32 - LARGE as i32;
        let call = part(1, rng);
        let mut foreign = part(2, rng);
        seen.wrong += (call != code(base)) as u64;
        let mut size = change.unsigned_abs() as usize;
        if size == LARGE { size += t.size.sample((change < 0) as usize * RUNS + run_group(len), rng) }
        if foreign == 2 { foreign += t.foreign.sample(0, rng) }
        let n = if change < 0 { len.saturating_sub(size) } else { len + size };
        let wrong = if n > 0 && call != code(base) { rng.below(n) } else { usize::MAX };
        aligned += len.max(n) + foreign;
        right += len.min(n) - (wrong < len.min(n)) as usize;
        let next = *template.get(p + len).unwrap_or(&b'N');
        for j in 0..n + foreign {
            let (role, letter) = if j >= n { (Role::Foreign, stranger(if j == n { base } else { b'N' }, if j + 1 == n + foreign { next } else { b'N' }, rng)) }
                else if j == wrong { (Role::Sub, b"ACGT"[call]) } else { (Role::Run, base) };
            let tag = tag(role, len, j, n, n != len || (gone && j == 0));
            m.net.quality(extra(tag, last), &state, &mut weights[..values]);
            last = draw(&weights[..values], rng);
            seen.qualities[last] += 1;
            seq.push(letter);
            qual.push(m.alphabet[last] + 33);
        }
        if let Some(path) = &mut path { path.extend((0..len).map(|i| begin + i.min(n))) }
        gone = n + foreign == 0;
        before = past(n as i32 - len as i32, wrong != usize::MAX, foreign > 0);
        p += len;
    }
    if let Some(path) = path { path.push(seq.len()) }
    ragged(1, seq, qual, rng);
    (right, aligned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(start: usize, seq: &[u8], ops: Vec<(Kind, usize)>) -> Read {
        Read { start, seq: seq.to_vec(), qual: vec![30; seq.len()], ops, ..Default::default() }
    }

    #[test]
    fn walk_assigns_extra_and_missing_bases_to_runs() {
        let reference = b"CGAAAATCG";
        let (mut steps, mut bases) = (Vec::new(), Vec::new());
        // One extra A, placed at either edge of the run by different aligners.
        for at in [2, 6] {
            let r = read(0, b"CGAAAAATCG", vec![(Kind::Match, at), (Kind::Insertion, 1), (Kind::Match, 9 - at)]);
            walk(&r, reference, &mut steps, &mut bases);
            assert_eq!(steps.iter().map(|s| s.change()).collect::<Vec<_>>(), [0, 0, 1, 0, 0, 0]);
            assert_eq!(bases.len(), 10);
        }
        let r = read(0, b"CGAATCG", vec![(Kind::Match, 2), (Kind::Deletion, 2), (Kind::Match, 5)]);
        walk(&r, reference, &mut steps, &mut bases);
        assert_eq!((steps[2].change(), steps[2].len), (-2, 4));
        let r = read(0, b"CGAAAACTCG", vec![(Kind::Match, 6), (Kind::Insertion, 1), (Kind::Match, 3)]);
        walk(&r, reference, &mut steps, &mut bases);
        assert_eq!((steps[3].foreign, steps[3].change()), (1, 0));
    }

    #[test]
    fn variants_need_both_strands() {
        let deep = |n| [n; 2];
        assert!(!variant(1, deep(15), deep(8), &[(1000, [1, 1], [0, 1])]));
        assert!(variant(1, deep(15), deep(8), &[(1000, [7, 7], [4, 3])]));
        // An error that recurs on one strand only is kept as an error.
        assert!(!variant(1, deep(15), deep(8), &[(1000, [12, 1], [6, 0])]));
        // Many scattered errors in a long run are not a variant when the accurate reads agree.
        assert!(!variant(12, deep(15), deep(8), &[(-1, [6, 5], [2, 1]), (1, [3, 3], [1, 0])]));
        assert!(variant(12, deep(15), deep(8), &[(-1, [6, 7], [4, 4])]));
    }

    #[test]
    fn context_follows_reading_direction() {
        let forward = b"ACGTTTCAG";
        let back: Vec<u8> = forward.iter().rev().map(|&b| complement(b)).collect();
        assert_eq!(context(forward, 3, 3, false, &[RUN; 4]), context(&back, 3, 3, true, &[RUN; 4]));
        assert_ne!(context(forward, 3, 3, false, &[RUN; 4]), context(&back, 3, 3, false, &[RUN; 4]));
    }

    #[test]
    fn foreign_bases_differ_from_their_neighbours() {
        let mut rng = Rng::new(1, 0);
        let mut seen = HashSet::new();
        for _ in 0..200 { seen.insert(stranger(b'A', b'T', &mut rng)); }
        assert_eq!(seen, HashSet::from([b'C', b'G']));
        for _ in 0..200 { seen.insert(stranger(b'N', b'N', &mut rng)); }
        assert_eq!(seen.len(), 4);
    }

    #[test]
    fn poor_groups_stay_poor() {
        let mut drift = vec![0f32; READS * (LEVELS + 1) * LEVELS];
        // The first group was seen on level 0 only, all others on the top level.
        for g in 0..READS { drift[g * (LEVELS + 1) * LEVELS + LEVELS * LEVELS + if g == 0 { 0 } else { LEVELS - 1 }] = 5.0 }
        smooth(&mut drift);
        let row = |g: usize, before: usize| &drift[(g * (LEVELS + 1) + before) * LEVELS..][..LEVELS];
        assert!(row(0, 3)[0] > 0.99 && row(1, 3)[LEVELS - 1] > 0.99);
        assert!((row(0, 0).iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn errors_are_counted_as_an_aligner_sees_them() {
        // A lost T and a foreign G in the same place are one wrong base.
        let mut seen = Seen::new(1);
        recount(b"ACATCACA", Read { seq: b"ACAGCACA".to_vec(), ..Default::default() }, &[0, 1, 2, 3, 4, 5, 6, 7, 8], &mut seen);
        assert_eq!((seen.wrong, seen.errors[LARGE], seen.errors[PARTS[2]]), (1, 8, 8));
    }

    #[test]
    fn folds_repeat_the_end_and_ragged_sizes_do_not_overlap() {
        assert_eq!((turn(100, 30, 10), turn(100, 100, 10), turn(5, 3, 9).len()), (60..90, 0..90, 0));
        assert!((0..RAGGED).all(|i| ragged_edge(i) < ragged_edge(i + 1)));
        assert_eq!((ragged_edge(0), ragged_edge(RAGGED / 2)), (1, RAGGED / 2 + 1));
        assert_eq!(thin(vec![(0.5, 1, 2); 2 * FOLDS + 1]).len(), (2 * FOLDS + 1).div_ceil(3));
    }

    #[test]
    fn pieces_have_the_right_share() {
        let mut rng = Rng::new(6, 0);
        let all: Vec<_> = (0..20_000).map(|_| piece(7, 0.2, &mut rng)).collect();
        assert!(all.iter().all(|x| x.end <= 7));
        assert!((all.iter().map(|x| x.len()).sum::<usize>() as f64 / 20_000.0 - 1.4).abs() < 0.02);
        assert_eq!(piece(7, 1.0, &mut rng), 0..7);
    }

    #[test]
    fn stretches_follow_reading_direction() {
        assert_eq!((stretches(10), stretches(740), stretches(760), stretch(999, 740), stretch(600, 1300)), (1, 1, 2, 0, 1));
        let genome: Vec<u8> = (0..1000).map(|i| b"ACGT"[i % 4]).collect();
        let mut r = read(0, &genome, vec![(Kind::Match, 1000)]);
        r.qual = (0..1000).map(|i| if i < 500 { 10 } else { 30 }).collect();
        let (mut steps, mut bases) = (Vec::new(), Vec::new());
        walk(&r, &genome, &mut steps, &mut bases);
        assert_eq!(means_of(&r, &steps, &bases), [10.0, 30.0]);
        r.reverse = true;
        assert_eq!(means_of(&r, &steps, &bases), [30.0, 10.0]);
    }

    /// A read written by the model must teach exactly what the model was told when it wrote it.
    #[test]
    fn training_and_writing_see_the_same_rows() {
        let reference = b"GATTTCAGGACCATG";
        let (mut steps, mut bases) = (Vec::new(), Vec::new());
        let index: [usize; 94] = std::array::from_fn(|q| (q / 10).min(3));
        // One T lost and the C after it read as G, on either strand.
        let mut seen = Vec::new();
        for reverse in [false, true] {
            let mut r = if reverse { read(0, b"CATGGTCCTCAAATC", vec![(Kind::Match, 15)]) } else { read(0, b"GATTGAGGACCATG", vec![(Kind::Match, 2), (Kind::Deletion, 1), (Kind::Match, 12)]) };
            let mut genome = reference.to_vec();
            if reverse {
                genome = genome.iter().rev().map(|&b| complement(b)).collect();
                r = read(0, b"CATGGTCCTCAATC", vec![(Kind::Match, 12), (Kind::Deletion, 1), (Kind::Match, 2)]);
                r.reverse = true;
            }
            walk(&r, &genome, &mut steps, &mut bases);
            let mut d = Data::default();
            collect(&r, &genome, &steps, &bases, |_| true, &index, 4, &[7], &[RUN; 4], 0..steps.len(), &mut d);
            seen.push((d.ticks.iter().map(|t| (t.rows, t.outcome, t.at)).collect::<Vec<_>>(), d.marks.iter().map(|m| (m.extra, m.value)).collect::<Vec<_>>()));
        }
        assert_eq!(seen[0], seen[1]);
        // A piece shows the same rows as the whole read.
        let r = read(0, b"GATTGAGGACCATG", vec![(Kind::Match, 2), (Kind::Deletion, 1), (Kind::Match, 12)]);
        walk(&r, reference, &mut steps, &mut bases);
        let mut d = Data::default();
        collect(&r, reference, &steps, &bases, |_| true, &index, 4, &[7], &[RUN; 4], 2..5, &mut d);
        assert_eq!(d.ticks.iter().map(|t| (t.rows, t.outcome)).collect::<Vec<_>>(), seen[0].0[2..5].iter().map(|t| (t.0, t.1)).collect::<Vec<_>>());
        assert_eq!(d.marks.len() as u32, seen[0].0[5].2 - seen[0].0[2].2);
        assert_eq!(seen[0].0[2].1, [2, 3, 0]); // T run one shorter
        assert_eq!(seen[0].0[3].1, [3, 2, 0]); // C called G
        assert_eq!(seen[0].0[3].0[6] as usize, LAST + past(-1, false, false));
        assert_eq!(seen[0].0[0].0[..], rows(context(reference, 0, 1, false, &[RUN; 4]), PAST - 1, 7, 4)[..]);
    }
}
