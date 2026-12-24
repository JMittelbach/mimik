//! Long reads with base qualities. Errors are counted per homopolymer run, because an extra or missing base
//! cannot be placed inside one and its risk depends on the length of the whole run.

use crate::bam::{mean, normalise, scan, Read};
use crate::engine::{self, compress, genome, Block, Genome, Out, Totals};
use crate::fasta::{code, complement, Contig};
use crate::rng::{Alias, Rng};
use crate::Result;
use noodles::sam::alignment::record::cigar::op::Kind;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

/// Upper share of reads in each accuracy class, ordered from poor to good.
const SHARES: [f64; 10] = [0.02, 0.05, 0.1, 0.18, 0.28, 0.4, 0.55, 0.7, 0.85, 1.0];
const CLASSES: usize = SHARES.len();
/// Run lengths are pooled from here on.
const RUN: usize = 25;
const SIZES: usize = 10;
/// Previous qualities are grouped in tens.
const PREV: usize = 10;
/// Five run groups, three positions in the run, right or wrong run length, then substituted, foreign and ragged bases.
const TAGS: usize = 33;
/// Longest stretch of unrelated bases at a read end. Longer clips are structural variation or chimeras.
const RAGGED: usize = 30;
const LENGTHS: usize = 200;

fn run_group(n: usize) -> usize {
    match n { 0..=1 => 0, 2 => 1, 3..=4 => 2, 5..=7 => 3, _ => 4 }
}
const GROUPS: usize = 5;

#[derive(Serialize, Deserialize)]
pub struct Long {
    pub reads: u64,
    pub mean_identity: f64,
    /// Read length range and weights in equal logarithmic steps.
    pub shortest: usize,
    pub longest: usize,
    pub lengths: Vec<f32>,
    pub class: Vec<f32>,
    /// Shape of the gamma factor for error rates of reads within one class.
    pub spread: f32,
    /// Chance per run that it gains or loses bases, [A or T, C or G][run length].
    pub longer: Vec<f32>,
    pub shorter: Vec<f32>,
    /// Multiplies those chances by [class][run group].
    pub longer_class: Vec<f32>,
    pub shorter_class: Vec<f32>,
    /// Weight by number of bases [run group][size].
    pub longer_size: Vec<f32>,
    pub shorter_size: Vec<f32>,
    /// Substitutions per base [class][previous base][base] and the base called instead.
    pub sub: Vec<f32>,
    pub called: Vec<f32>,
    /// Foreign insertions per base by class and their sizes.
    pub foreign: Vec<f32>,
    pub foreign_size: Vec<f32>,
    /// Chance of unrelated bases at the start and end of a read, and their number.
    pub ragged: Vec<f32>,
    pub ragged_size: Vec<f32>,
    pub alphabet: Vec<u8>,
    /// Quality weights [class][tag][previous quality group][quality].
    pub quality: Vec<f32>,
}

impl Long {
    pub fn check(&self) -> std::result::Result<(), &'static str> {
        let k = self.alphabet.len();
        let sizes = [
            (self.lengths.len(), LENGTHS), (self.class.len(), CLASSES), (self.longer.len(), 2 * RUN),
            (self.shorter.len(), 2 * RUN), (self.longer_class.len(), CLASSES * GROUPS),
            (self.shorter_class.len(), CLASSES * GROUPS), (self.longer_size.len(), GROUPS * SIZES),
            (self.shorter_size.len(), GROUPS * SIZES), (self.sub.len(), CLASSES * 16), (self.called.len(), 64),
            (self.foreign.len(), CLASSES), (self.foreign_size.len(), SIZES), (self.ragged.len(), 2), (self.ragged_size.len(), RAGGED), (self.quality.len(), CLASSES * TAGS * PREV * k),
        ];
        if k == 0 || sizes.iter().any(|(a, b)| a != b) || self.shortest == 0 || self.longest < self.shortest {
            return Err("tables are incomplete");
        }
        let all = [&self.lengths, &self.class, &self.longer, &self.shorter, &self.longer_class, &self.shorter_class,
            &self.longer_size, &self.shorter_size, &self.sub, &self.called, &self.foreign, &self.foreign_size, &self.ragged, &self.ragged_size, &self.quality];
        if !self.spread.is_finite() || self.spread <= 0.0 || all.iter().any(|t| t.iter().any(|x| !x.is_finite() || *x < 0.0)) {
            return Err("tables contain invalid values");
        }
        Ok(())
    }

    fn length(&self, u: f64) -> f64 {
        self.shortest as f64 * (self.longest as f64 / self.shortest as f64).powf(u)
    }
}

/// What one read shows for one reference run.
#[derive(Default, Clone)]
struct Step {
    start: usize,
    len: usize,
    base: u8,
    gained: usize,
    lost: usize,
    /// First substitution as (position, called base).
    sub: Option<(usize, u8)>,
    foreign: usize,
}

impl Step {
    fn change(&self) -> i32 {
        self.gained as i32 - self.lost as i32
    }
}

/// Role of one read base.
#[derive(Clone, Copy, PartialEq)]
enum Role { Run, Sub, Foreign }

/// Splits an alignment into reference runs. `bases` gives (query index, step, role) for every aligned read base.
fn walk(r: &Read, seq: &[u8], steps: &mut Vec<Step>, bases: &mut Vec<(usize, usize, Role)>) {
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

/// Quality tag of each read base in the order it was sequenced.
fn tags(steps: &[Step], bases: &[(usize, usize, Role)], reverse: bool, mut emit: impl FnMut(usize, usize, usize)) {
    let n = bases.len();
    let at = |j: usize| bases[if reverse { n - 1 - j } else { j }];
    for j in 0..n {
        let (q, s, role) = at(j);
        let before = j.checked_sub(1).map(|x| at(x).1);
        let after = (j + 1 < n).then(|| at(j + 1).1);
        // A vanished run leaves its mark on the next one.
        let skipped = before.is_some_and(|b| b.abs_diff(s) > 1);
        let step = &steps[s];
        let position = if before != Some(s) { 0 } else if after != Some(s) { 2 } else { 1 };
        emit(q, s, tag(role, step.len, position, step.change() != 0 || (skipped && position == 0)));
    }
}

fn tag(role: Role, len: usize, position: usize, wrong: bool) -> usize {
    match role {
        Role::Run => (run_group(len) * 3 + position) * 2 + wrong as usize,
        Role::Sub => 30,
        Role::Foreign => 31,
    }
}

fn usable(r: &Read) -> bool {
    r.mapq >= 20 && !r.hard && r.seq.len() >= 100
}

/// How a site differs from the reference in this sample.
#[derive(Clone, Copy)]
enum Site { Shifted(i32), Variant }

/// Separates variants from errors. A length change shared by most reads corrects the reference.
/// Long runs fail often, so there only the more accurate half of the reads decides.
fn judge(len: usize, all: u32, best: u32, alleles: &[(i64, u32, u32)]) -> Option<Site> {
    let long = len > 4;
    let total = if long { best } else { all };
    let count = |a: &(i64, u32, u32)| if long { a.2 } else { a.1 };
    let top = alleles.iter().max_by_key(|a| count(a))?;
    let share = count(top) as f64 / total.max(1) as f64;
    if count(top) < 3 || share < if long { 0.3 } else { 0.2 } {
        return None;
    }
    // Codes near zero are length changes, others are substitutions or foreign bases.
    Some(if share >= 0.7 && top.0.abs() < 100 { Site::Shifted(top.0 as i32) } else { Site::Variant })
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

/// Obs and opportunity for a rate that is a product of a [base type][run length] and a [class][run group] effect.
struct Counts {
    hit: Vec<f64>,
}

const CELLS: usize = CLASSES * 2 * RUN;

fn cell(class: usize, base: u8, len: usize) -> usize {
    (class * 2 + (base == b'C' || base == b'G') as usize) * RUN + len.min(RUN - 1)
}

impl Counts {
    fn fit(&self, seen: &[f64]) -> (Vec<f32>, Vec<f32>) {
        let mut by_class = vec![1f64; CLASSES * GROUPS];
        let mut by_run = vec![0f64; 2 * RUN];
        for _ in 0..20 {
            for g in 0..2 {
                let mut rate = 0.0;
                for len in 1..RUN {
                    let (mut hit, mut fit) = (0.0, 0.0);
                    for c in 0..CLASSES {
                        let i = (c * 2 + g) * RUN + len;
                        hit += self.hit[i];
                        fit += seen[i] * by_class[c * GROUPS + run_group(len)];
                    }
                    // Five borrowed events carry the previous length into sparse ones. Risk does not fall with length.
                    rate = if rate > 0.0 { ((hit + 5.0) / (fit + 5.0 / rate)).max(rate * (len > 4) as u8 as f64) }
                        else if fit > 0.0 { hit / fit } else { 0.0 };
                    by_run[g * RUN + len] = rate;
                }
            }
            for c in 0..CLASSES {
                for group in 0..GROUPS {
                    let (mut hit, mut fit) = (0.0, 0.0);
                    for g in 0..2 {
                        for len in (1..RUN).filter(|&l| run_group(l) == group) {
                            hit += self.hit[(c * 2 + g) * RUN + len];
                            fit += seen[(c * 2 + g) * RUN + len] * by_run[g * RUN + len];
                        }
                    }
                    by_class[c * GROUPS + group] = (hit + 1.0) / (fit + 1.0);
                }
            }
        }
        (by_run.iter().map(|x| *x as f32).collect(), by_class.iter().map(|x| *x as f32).collect())
    }
}

pub fn train(bam: &Path, reference: &[Contig]) -> Result<Long> {
    // Pass one sets the accuracy classes and read lengths.
    let mut means = vec![0u64; 94 * 64];
    let mut lengths: Vec<u32> = Vec::new();
    let mut used = [false; 94];
    scan(bam, reference, false, |r| {
        if r.hard { return }
        lengths.push(r.seq.len() as u32);
        if usable(r) {
            means[(mean(&r.qual) * 64.0) as usize] += 1;
            r.qual.iter().for_each(|&q| used[(q as usize).min(93)] = true);
        }
    })?;
    let total: u64 = means.iter().sum();
    if total < 200 {
        return Err(format!("Only {total} usable long reads. Training needs at least 200.").into());
    }
    if used.iter().filter(|&&u| u).count() < 3 {
        return Err("Base qualities carry no information. Reads such as PacBio CLR are not supported yet.".into());
    }
    let (mut cuts, mut seen) = (Vec::new(), 0);
    for (i, &n) in means.iter().enumerate() {
        seen += n;
        while cuts.len() < CLASSES - 1 && seen as f64 > total as f64 * SHARES[cuts.len()] {
            cuts.push(i);
        }
    }
    let class = |r: &Read| { let v = (mean(&r.qual) * 64.0) as usize; cuts.iter().filter(|&&c| v > c).count() };
    let better = |c: usize| c >= 6;

    // Pass two collects every difference to find variants.
    let mut found: HashMap<(usize, usize), (usize, Vec<(i64, u32, u32)>)> = HashMap::new();
    let mut depth: Vec<[Vec<i32>; 2]> = reference.iter().map(|_| [Vec::new(), Vec::new()]).collect();
    let (mut steps, mut bases) = (Vec::new(), Vec::new());
    scan(bam, reference, false, |r| {
        if !usable(r) { return }
        let good = better(class(r));
        let seq = &reference[r.contig].seq;
        walk(r, seq, &mut steps, &mut bases);
        let Some(last) = steps.last() else { return };
        for (which, d) in depth[r.contig].iter_mut().enumerate() {
            if d.is_empty() { d.resize(seq.len() + 1, 0) }
            if which == 0 || good {
                d[r.start] += 1;
                d[last.start + last.len] -= 1;
            }
        }
        for s in &steps {
            if let Some(a) = allele(s) {
                let list = &mut found.entry((r.contig, s.start)).or_insert_with(|| (s.len, Vec::new())).1;
                let i = list.iter().position(|x| x.0 == a).unwrap_or_else(|| { list.push((a, 0, 0)); list.len() - 1 });
                list[i].1 += 1;
                list[i].2 += good as u32;
            }
        }
    })?;
    for d in depth.iter_mut().flatten() {
        for i in 1..d.len() { d[i] += d[i - 1] }
    }
    let sites: HashMap<(usize, usize), Site> = found.iter().filter_map(|(&(c, p), (len, list))| {
        judge(*len, depth[c][0][p] as u32, depth[c][1][p] as u32, list).map(|s| ((c, p), s))
    }).collect();
    drop(found);

    // Pass three counts errors and qualities.
    let alphabet: Vec<u8> = (0..94).filter(|&q| used[q as usize]).collect();
    let k = alphabet.len();
    let mut index = [0usize; 94];
    alphabet.iter().enumerate().for_each(|(i, &q)| index[q as usize] = i);
    let (mut longer, mut shorter) = (Counts { hit: vec![0.0; CELLS] }, Counts { hit: vec![0.0; CELLS] });
    let mut seen = vec![0f64; CELLS];
    let (mut longer_size, mut shorter_size) = (vec![0f32; GROUPS * SIZES], vec![0f32; GROUPS * SIZES]);
    let (mut subs, mut sub_seen, mut called) = (vec![0f64; CLASSES * 16], vec![0f64; CLASSES * 16], vec![0f32; 64]);
    let (mut foreign, mut foreign_size) = (vec![0f64; CLASSES], vec![0f32; SIZES]);
    let mut quality = vec![0f32; CLASSES * TAGS * PREV * k];
    let (mut ragged, mut ragged_seen, mut ragged_size) = ([0f32; 2], 0f32, vec![0f32; RAGGED]);
    let mut sampled: Vec<(usize, Vec<u32>, f64)> = Vec::new();
    let (mut identity, mut reads) = (0.0, 0u64);
    scan(bam, reference, false, |r| {
        if !usable(r) { return }
        let (seq, c) = (&reference[r.contig].seq, class(r));
        walk(r, seq, &mut steps, &mut bases);
        if steps.len() < 3 { return }
        reads += 1;
        let mut skip = vec![false; steps.len()];
        let (mut chances, mut events, mut good, mut bad) = (vec![0u32; 2 * RUN], 0.0, 0.0, 0.0);
        let ends = steps.len() - 1;
        for (j, s) in steps.iter().enumerate() {
            let site = sites.get(&(r.contig, s.start)).copied();
            // Partial runs at the read ends and thinly covered sites are uninformative.
            if j == 0 || j == ends || s.base == b'N' || depth[r.contig][0][s.start] < 8 || matches!(site, Some(Site::Variant)) {
                skip[j] = true;
                continue;
            }
            let shift = if let Some(Site::Shifted(x)) = site { x } else { 0 };
            let len = s.len as i32 + shift;
            if len < 1 {
                skip[j] = true;
                continue;
            }
            let change = s.change() - shift;
            skip[j] = shift != 0;
            let (len, size) = (len as usize, (change.unsigned_abs() as usize).min(SIZES));
            let i = cell(c, s.base, len);
            seen[i] += 1.0;
            chances[i % (2 * RUN)] += 1;
            if change > 0 {
                longer.hit[i] += 1.0;
                longer_size[run_group(len) * SIZES + size - 1] += 1.0;
            } else if change < 0 {
                shorter.hit[i] += 1.0;
                shorter_size[run_group(len) * SIZES + size - 1] += 1.0;
            }
            // Context in read orientation. Bases inside a run follow their own kind.
            let base = code(if r.reverse { complement(s.base) } else { s.base });
            let before = if r.reverse { complement(steps[j + 1].base) } else { steps[j - 1].base };
            let context = code(before).min(3) * 4 + base;
            sub_seen[c * 16 + context] += 1.0;
            sub_seen[c * 16 + base * 4 + base] += len as f64 - 1.0;
            if let Some((p, b)) = s.sub {
                let b = code(if r.reverse { complement(b) } else { b });
                let lead = if r.reverse { p == s.start + s.len - 1 } else { p == s.start };
                let context = if lead { context } else { base * 4 + base };
                if b < 4 {
                    subs[c * 16 + context] += 1.0;
                    called[context * 4 + b] += 1.0;
                }
            }
            if s.foreign > 0 {
                foreign[c] += 1.0;
                foreign_size[s.foreign.min(SIZES) - 1] += 1.0;
            }
            events += (change != 0) as u8 as f64;
            let wrong = change.unsigned_abs() as f64 + s.foreign as f64 + s.sub.is_some() as u8 as f64;
            good += (len as f64 - change.min(0).unsigned_abs() as f64 - s.sub.is_some() as u8 as f64).max(0.0);
            bad += wrong;
        }
        if good + bad > 0.0 { identity += good / (good + bad) }
        if sampled.len() < 40_000 { sampled.push((c, chances, events)) }
        // An alignment that stops at the edge of the reference clips good bases.
        if r.start >= 100 && steps[ends].start + 100 < seq.len() {
            ragged_seen += 1.0;
            let n = r.ops.len();
            for (at, (kind, size)) in [(0, r.ops[0]), (1, r.ops[n - 1])] {
                if kind == Kind::SoftClip && size <= RAGGED {
                    ragged[at ^ r.reverse as usize] += 1.0;
                    ragged_size[size - 1] += 1.0;
                    let clip = if at == 0 { &r.qual[..size] } else { &r.qual[r.qual.len() - size..] };
                    let mut prev = PREV - 1;
                    let mut add = |q: u8| {
                        quality[((c * TAGS + 32) * PREV + prev) * k + index[(q as usize).min(93)]] += 1.0;
                        prev = q as usize / 10;
                    };
                    if r.reverse { clip.iter().rev().for_each(|&q| add(q)) } else { clip.iter().for_each(|&q| add(q)) }
                }
            }
        }
        let mut prev = PREV - 1;
        tags(&steps, &bases, r.reverse, |q, s, tag| {
            let q = index[(r.qual[q] as usize).min(93)];
            if !skip[s] {
                quality[((c * TAGS + tag) * PREV + prev) * k + q] += 1.0;
            }
            prev = alphabet[q] as usize / 10;
        });
    })?;
    let informative: f64 = seen.iter().sum();
    if informative < 5e5 {
        return Err("Too little sequence is covered at 8x or more to separate errors from variants. Use a deeper BAM or region.".into());
    }

    let (longer, longer_class) = longer.fit(&seen);
    let (shorter, shorter_class) = shorter.fit(&seen);
    // Moment estimate from Var(events) = E + E^2 / shape within one class.
    let (mut excess, mut square) = (0.0, 0.0);
    for (c, chances, events) in &sampled {
        let e: f64 = chances.iter().enumerate().map(|(i, &n)| {
            let at = c * GROUPS + run_group(i % RUN);
            n as f64 * (longer[i] * longer_class[at] + shorter[i] * shorter_class[at]) as f64
        }).sum();
        excess += (events - e).powi(2) - e;
        square += e * e;
    }
    let spread = (square / excess.max(square * 1e-3)).clamp(0.05, 1000.0) as f32;
    for t in [&mut longer_size, &mut shorter_size] {
        for row in t.chunks_mut(SIZES) { row[0] += 1.0; normalise(row) }
    }
    ragged_size[0] += 1.0;
    normalise(&mut ragged_size);
    let ragged = ragged.iter().map(|x| x / ragged_seen.max(1.0)).collect();
    foreign_size[0] += 1.0;
    normalise(&mut foreign_size);
    let overall: Vec<f64> = (0..CLASSES).map(|c| {
        subs[c * 16..][..16].iter().sum::<f64>() / sub_seen[c * 16..][..16].iter().sum::<f64>().max(1.0)
    }).collect();
    let sub = (0..CLASSES * 16).map(|i| {
        // Context shape is pooled over classes, the level belongs to the class.
        let (mut hit, mut fit) = (0.0, 0.0);
        for c in 0..CLASSES {
            hit += subs[c * 16 + i % 16];
            fit += sub_seen[c * 16 + i % 16] * overall[c];
        }
        (overall[i / 16] * (hit + 5.0) / (fit + 5.0)) as f32
    }).collect();
    for x in 0..16 {
        for b in (0..4).filter(|&b| b != x % 4) { called[x * 4 + b] += 1.0 }
        called[x * 4 + x % 4] = 0.0;
        normalise(&mut called[x * 4..x * 4 + 4]);
    }
    smooth_quality(&mut quality, k);
    let mut classes = vec![0f32; CLASSES];
    let mut low = 0.0;
    SHARES.iter().zip(&mut classes).for_each(|(&s, c)| { *c = (s - low) as f32; low = s });
    let all: Vec<f64> = (0..CLASSES).map(|c| seen[c * 2 * RUN..][..2 * RUN].iter().enumerate()
        .map(|(i, n)| n * (i % RUN) as f64).sum()).collect();
    let foreign = foreign.iter().zip(&all).map(|(x, n)| (x / n.max(1.0)) as f32).collect();

    // The outermost 0.1% are dropped. They would stretch the range for a handful of reads.
    lengths.sort_unstable();
    let edge = lengths.len() / 1000;
    let kept = &lengths[edge..lengths.len() - edge];
    let (shortest, longest) = (kept[0].max(1) as usize, kept[kept.len() - 1] as usize + 1);
    let mut histogram = vec![0f32; LENGTHS];
    for &n in kept {
        let x = (n as f64 / shortest as f64).ln() / (longest as f64 / shortest as f64).ln();
        histogram[((x * LENGTHS as f64) as usize).min(LENGTHS - 1)] += 1.0;
    }
    normalise(&mut histogram);
    Ok(Long {
        reads, mean_identity: identity / reads.max(1) as f64, shortest, longest, lengths: histogram, class: classes, spread,
        longer, shorter, longer_class, shorter_class, longer_size, shorter_size, sub, called, foreign, foreign_size,
        ragged, ragged_size, alphabet, quality,
    })
}

/// Sparse rows borrow from the same tag over all classes, then from the tag alone.
fn smooth_quality(table: &mut [f32], k: usize) {
    let width = TAGS * PREV * k;
    let (mut pooled, mut by_tag, mut any) = (vec![0f32; width], vec![0f32; TAGS * k], vec![0f32; k]);
    for (i, &x) in table.iter().enumerate() {
        pooled[i % width] += x;
        by_tag[i % width / k / PREV * k + i % k] += x;
        any[i % k] += x;
    }
    normalise(&mut any);
    let blend = |row: &mut [f32], prior: &[f32], weight: f32| {
        row.iter_mut().zip(prior).for_each(|(x, p)| *x += weight * p);
        normalise(row);
    };
    by_tag.chunks_mut(k).for_each(|row| blend(row, &any, 5.0));
    for (i, row) in pooled.chunks_mut(k).enumerate() { blend(row, &by_tag[i / PREV * k..], 5.0) }
    for (i, row) in table.chunks_mut(k).enumerate() { blend(row, &pooled[i % (TAGS * PREV) * k..], 20.0) }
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
    class: Alias,
    longer_size: Alias,
    shorter_size: Alias,
    foreign_size: Alias,
    ragged_size: Alias,
    called: Alias,
    quality: Alias,
}

pub fn run(job: &Job, out: &mut [Out], progress: impl FnMut(f64)) -> Result<Totals> {
    let m = job.model;
    let t = Tables {
        class: Alias::new(&m.class, CLASSES),
        longer_size: Alias::new(&m.longer_size, SIZES),
        shorter_size: Alias::new(&m.shorter_size, SIZES),
        foreign_size: Alias::new(&m.foreign_size, SIZES),
        ragged_size: Alias::new(&m.ragged_size, RAGGED),
        called: Alias::new(&m.called, 4),
        quality: Alias::new(&m.quality, m.alphabet.len()),
    };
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
    for (i, &(place, n)) in plan.iter().enumerate() {
        let (place, n) = (&places.places[place as usize], n as usize);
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
        let (right, aligned) = sequence(m, t, &template, &mut seq, &mut qual, rng);
        writeln!(text, "@read_{} hap={} ref={}:{}-{} strand={}", first + i + 1, place.hap, place.contig.name, start + 1,
            start + n, if forward { '+' } else { '-' }).unwrap();
        text.extend_from_slice(&seq);
        text.extend_from_slice(b"\n+\n");
        text.extend_from_slice(&qual);
        text.push(b'\n');
        totals.reads += 1;
        totals.genomic += n as u64;
        totals.identity += right as f64 / aligned.max(1) as f64;
        totals.scored += 1;
    }
    Ok((vec![compress(text)], totals))
}

/// Returns matching bases and aligned columns.
fn sequence(m: &Long, t: &Tables, template: &[u8], seq: &mut Vec<u8>, qual: &mut Vec<u8>, rng: &mut Rng) -> (usize, usize) {
    seq.clear();
    qual.clear();
    let class = t.class.sample(0, rng);
    let factor = rng.gamma(m.spread as f64);
    let foreign = m.foreign[class] as f64 * factor;
    let (mut right, mut aligned, mut prev, mut before, mut skipped) = (0, 0, PREV - 1, 0, false);
    let ragged = |end: usize, prev: &mut usize, seq: &mut Vec<u8>, qual: &mut Vec<u8>, rng: &mut Rng| {
        if rng.unit() < m.ragged[end] as f64 {
            for _ in 0..=t.ragged_size.sample(0, rng) {
                let q = t.quality.sample((class * TAGS + 32) * PREV + *prev, rng);
                *prev = m.alphabet[q] as usize / 10;
                seq.push(b"ACGT"[rng.below(4)]);
                qual.push(m.alphabet[q] + 33);
            }
        }
    };
    ragged(0, &mut prev, seq, qual, rng);
    let mut p = 0;
    while p < template.len() {
        let base = template[p];
        let len = template[p..].iter().take_while(|&&b| b == base).count();
        let i = (base == b'C' || base == b'G') as usize * RUN + len.min(RUN - 1);
        let g = run_group(len);
        let gain = (m.longer[i] * m.longer_class[class * GROUPS + g]) as f64 * factor;
        let loss = (m.shorter[i] * m.shorter_class[class * GROUPS + g]) as f64 * factor;
        // Both chances share one draw and keep their ratio when a poor read pushes them past 90%.
        let scale = (0.9 / (gain + loss)).min(1.0);
        let u = rng.unit();
        let (n, change) = if u < gain * scale {
            let x = t.longer_size.sample(g, rng) + 1;
            (len + x, x)
        } else if u < (gain + loss) * scale {
            let x = (t.shorter_size.sample(g, rng) + 1).min(len);
            (len - x, x)
        } else {
            (len, 0)
        };
        aligned += len.max(n);
        right += len.min(n);
        let cur = code(base);
        for j in 0..n {
            let context = if j == 0 { before } else { cur } * 4 + cur;
            let mut call = base;
            let mut role = Role::Run;
            if rng.unit() < m.sub[class * 16 + context] as f64 * factor {
                call = b"ACGT"[t.called.sample(context, rng)];
                role = Role::Sub;
                right = right.saturating_sub(1);
            }
            let position = if j == 0 { 0 } else if j + 1 == n { 2 } else { 1 };
            let tag = tag(role, len, position, change > 0 || (skipped && j == 0));
            let q = t.quality.sample((class * TAGS + tag) * PREV + prev, rng);
            prev = m.alphabet[q] as usize / 10;
            seq.push(call);
            qual.push(m.alphabet[q] + 33);
        }
        skipped = n == 0;
        if n > 0 { before = cur }
        if rng.unit() < foreign * len as f64 {
            for _ in 0..=t.foreign_size.sample(0, rng) {
                let q = t.quality.sample((class * TAGS + 31) * PREV + prev, rng);
                prev = m.alphabet[q] as usize / 10;
                seq.push(b"ACGT"[rng.below(4)]);
                qual.push(m.alphabet[q] + 33);
                aligned += 1;
            }
        }
        p += len;
    }
    ragged(1, &mut prev, seq, qual, rng);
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
    fn variants_are_not_errors() {
        assert!(judge(1, 30, 15, &[(1000, 2, 1)]).is_none());
        assert!(matches!(judge(1, 30, 15, &[(1000, 14, 7)]), Some(Site::Variant)));
        assert!(matches!(judge(6, 30, 15, &[(-1, 27, 14), (-2, 2, 1)]), Some(Site::Shifted(-1))));
        // Many scattered errors in a long run are not a variant when the accurate reads agree.
        assert!(judge(12, 30, 15, &[(-1, 11, 3), (1, 6, 1)]).is_none());
    }

    #[test]
    fn run_rates_recover_both_effects() {
        let mut counts = Counts { hit: vec![0.0; CELLS] };
        let mut seen = vec![0.0; CELLS];
        let rate = |c: usize, g: usize, l: usize| 1e-4 * l as f64 * (1 + g) as f64 * (CLASSES - c) as f64;
        for c in 0..CLASSES { for g in 0..2 { for l in 1..RUN {
            let i = (c * 2 + g) * RUN + l;
            seen[i] = 1e7;
            counts.hit[i] = 1e7 * rate(c, g, l);
        }}}
        let (by_run, by_class) = counts.fit(&seen);
        for c in 0..CLASSES { for g in 0..2 { for l in 1..RUN {
            let got = (by_run[g * RUN + l] * by_class[c * GROUPS + run_group(l)]) as f64;
            assert!((got / rate(c, g, l) - 1.0).abs() < 0.02, "{c} {g} {l} {got}");
        }}}
    }
}
