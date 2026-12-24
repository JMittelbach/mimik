//! Long reads with base qualities. Errors are counted per homopolymer run, because an extra or missing base
//! cannot be placed inside one and its risk depends on the length of the whole run. Every run is read in a hidden
//! state, and three bases on either side raise or lower its risks.

use crate::bam::{mean, normalise, scan, Read};
use crate::engine::{self, compress, genome, Block, Genome, Out, Totals};
use crate::fasta::{code, complement, Contig};
use crate::hidden::{weigh, Chain, Moves, Row, Walk, Work, STATES};
use crate::rng::{Alias, Rng};
use crate::Result;
use noodles::sam::alignment::record::cigar::op::Kind;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::ops::Range;
use std::path::Path;

const CLASSES: usize = 8;
/// Run lengths are pooled from here on.
const RUN: usize = 25;
const SIZES: usize = 10;
/// Groups of the previous quality, the last one for the start of a read.
const PREV: usize = 12;
/// Five run groups, three positions in the run, right or wrong run length, then substituted and foreign bases.
const TAGS: usize = 32;
/// Three bases before the run, its base, three after it and its length up to three.
const FIVE: usize = 1024 * 3;
const CONTEXTS: usize = 16 * FIVE;
/// Contexts ranked by the quality they are read with.
const DIFFICULTY: usize = 6;
/// Longest stretch of unrelated bases at a read end. Longer clips are structural variation or chimeras.
const RAGGED: usize = 100;
const LENGTHS: usize = 200;
/// Runs used to fit the states. More adds time but hardly changes the tables.
const SAMPLE: f64 = 12e6;
const ROUNDS: usize = 18;

/// Kinds of error.
const LONGER: usize = 0;
const SHORTER: usize = 1;
const SUB: usize = 2;
const FOREIGN: usize = 3;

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
    pub chain: Chain,
    /// Chance that a run gains or loses bases, [longer or shorter][base][run length].
    pub run: Vec<f32>,
    /// Multiplies that chance, [longer or shorter][state][run group].
    pub run_state: Vec<f32>,
    /// Weight by number of bases [longer or shorter][run group][size].
    pub size: Vec<f32>,
    /// Chance per base of a substitution or of foreign bases after it, [kind][state].
    pub base_state: Vec<f32>,
    /// Base called instead [previous base][base][called].
    pub called: Vec<f32>,
    pub foreign_size: Vec<f32>,
    /// Multiplies the chance of each kind of error, [kind][context].
    pub context: Vec<f32>,
    /// Quality rank of each context.
    pub difficulty: Vec<u8>,
    /// Chance of unrelated bases at the start and end of a read, their number and qualities [previous group][quality].
    pub ragged: Vec<f32>,
    pub ragged_size: Vec<f32>,
    pub ragged_quality: Vec<f32>,
    pub alphabet: Vec<u8>,
    /// Group of each quality when it precedes a base.
    pub before: Vec<u8>,
    /// Quality weights [tag][difficulty][previous group][state][quality].
    pub quality: Vec<f32>,
}

impl Long {
    pub fn check(&self) -> std::result::Result<(), &'static str> {
        let k = self.alphabet.len();
        let sizes = [
            (self.lengths.len(), LENGTHS), (self.class.len(), CLASSES), (self.run.len(), 8 * RUN),
            (self.run_state.len(), 2 * STATES * GROUPS), (self.size.len(), 2 * GROUPS * SIZES),
            (self.base_state.len(), 2 * STATES), (self.called.len(), 64), (self.foreign_size.len(), SIZES),
            (self.context.len(), 4 * CONTEXTS), (self.difficulty.len(), CONTEXTS), (self.ragged.len(), 2),
            (self.ragged_size.len(), 2 * RAGGED), (self.ragged_quality.len(), PREV * k), (self.before.len(), k),
            (self.quality.len(), TAGS * DIFFICULTY * PREV * STATES * k),
        ];
        if k == 0 || sizes.iter().any(|(a, b)| a != b) || self.shortest == 0 || self.longest < self.shortest {
            return Err("tables are incomplete");
        }
        let all = [&self.lengths, &self.class, &self.run, &self.run_state, &self.size, &self.base_state, &self.called,
            &self.foreign_size, &self.context, &self.ragged, &self.ragged_size, &self.ragged_quality, &self.quality];
        if !self.chain.check(CLASSES, 1) || all.iter().any(|t| t.iter().any(|x| !x.is_finite() || *x < 0.0))
            || self.difficulty.iter().any(|&d| d as usize >= DIFFICULTY) || self.before.iter().any(|&p| p as usize >= PREV) {
            return Err("tables contain invalid values");
        }
        Ok(())
    }

    fn length(&self, u: f64) -> f64 {
        self.shortest as f64 * (self.longest as f64 / self.shortest as f64).powf(u)
    }
}

/// Bases around the run `at..at + len` in reading direction. Missing neighbours count as A.
fn context(seq: &[u8], at: usize, len: usize, reverse: bool) -> usize {
    let base = |p: Option<usize>| p.and_then(|p| seq.get(p)).map_or(0, |&b| {
        code(if reverse { complement(b) } else { b }).min(3)
    });
    let left = |j: usize| base(at.checked_sub(j));
    let right = |j: usize| base(Some(at + len - 1 + j));
    let (b, a): ([usize; 3], [usize; 3]) = if reverse { ([right(1), right(2), right(3)], [left(1), left(2), left(3)]) }
        else { ([left(1), left(2), left(3)], [right(1), right(2), right(3)]) };
    let five = ((b[1] * 4 + b[0]) * 4 + base(Some(at))) * 16 + a[0] * 4 + a[1];
    ((b[2] * 4 + a[2]) * 1024 + five) * 3 + len.min(3) - 1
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

fn tag(role: Role, len: usize, position: usize, wrong: bool) -> usize {
    match role {
        Role::Run => (run_group(len) * 3 + position) * 2 + wrong as usize,
        Role::Sub => 30,
        Role::Foreign => 31,
    }
}

/// One run as read, in reading direction.
#[derive(Clone, Copy)]
struct Seen {
    context: u32,
    /// Read bases that belong to it.
    bases: u16,
    len: u8,
    base: u8,
    before: u8,
    change: i8,
    /// Called base plus one, zero without a substitution.
    sub: u8,
    foreign: u8,
    /// False for read ends, variants and unverified sequence, which teach nothing about errors.
    known: bool,
}

#[derive(Default)]
struct Sample {
    runs: Vec<Seen>,
    /// Quality and tag of every read base.
    bases: Vec<(u8, u8)>,
    reads: Vec<(Range<usize>, Range<usize>)>,
}

/// Rearranges one walked alignment into reading direction.
fn collect(r: &Read, seq: &[u8], steps: &[Step], bases: &[(usize, usize, Role)], known: impl Fn(usize) -> bool,
           index: &[usize; 94], out: &mut Sample) {
    let (first_run, first_base) = (out.runs.len(), out.bases.len());
    let turn = |b: u8| code(if r.reverse { complement(b) } else { b }).min(3) as u8;
    let mut at = 0;
    let base = |j: usize| bases[if r.reverse { bases.len() - 1 - j } else { j }];
    let mut gone = false;
    for i in 0..steps.len() {
        let j = if r.reverse { steps.len() - 1 - i } else { i };
        let s = &steps[j];
        let begin = at;
        while at < bases.len() && base(at).1 == j { at += 1 }
        let context = context(seq, s.start, s.len, r.reverse);
        for x in begin..at {
            let (q, _, role) = base(x);
            let position = if x == begin { 0 } else if x + 1 == at { 2 } else { 1 };
            out.bases.push((index[(r.qual[q] as usize).min(93)] as u8, tag(role, s.len, position, s.change() != 0 || (gone && position == 0)) as u8));
        }
        gone = begin == at;
        out.runs.push(Seen {
            context: context as u32, bases: (at - begin).min(u16::MAX as usize) as u16, len: s.len.min(60) as u8, base: turn(s.base),
            before: (context / 48 % 64 / 4 % 4) as u8, change: s.change().clamp(-(SIZES as i32), SIZES as i32) as i8,
            sub: s.sub.map_or(0, |(_, b)| turn(b) + 1), foreign: s.foreign.min(SIZES) as u8,
            // A site where the sample differs from the reference is left out rather than reinterpreted.
            known: known(j) && at - begin < u16::MAX as usize,
        });
    }
    out.reads.push((first_run..out.runs.len(), first_base..out.bases.len()));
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

/// Parameters while they are being fitted. Quality logs are laid out by state for speed.
struct Fit {
    class: Vec<f64>,
    chain: Chain,
    run: Vec<f64>,
    run_state: Vec<f64>,
    size: Vec<f64>,
    base_state: Vec<f64>,
    called: Vec<f64>,
    foreign_size: Vec<f64>,
    context: Vec<f64>,
    difficulty: Vec<u8>,
    before: Vec<u8>,
    /// Smoothed weights [tag][difficulty][previous group][quality][state] and their logarithms.
    quality: Vec<f32>,
    logs: Vec<Row>,
}

/// Expected events under the current parameters.
struct Counts {
    class: Vec<f64>,
    moves: Moves,
    quality: Vec<Row>,
    /// Observed and expected errors by run length, state and context.
    run: [Vec<f64>; 2],
    run_state: [Vec<f64>; 2],
    base_state: [Vec<f64>; 2],
    context: [Vec<f64>; 2],
    log: f64,
}

impl Counts {
    fn new(k: usize) -> Self {
        let two = |n: usize| [vec![0.0; n], vec![0.0; n]];
        Counts {
            class: vec![0.0; CLASSES], moves: Moves::new(CLASSES, 1), quality: vec![[0.0; STATES]; TAGS * DIFFICULTY * PREV * k],
            run: two(8 * RUN), run_state: two(2 * STATES * GROUPS), base_state: two(2 * STATES), context: two(4 * CONTEXTS), log: 0.0,
        }
    }

    fn add(&mut self, o: &Counts) {
        let pairs = self.run.iter_mut().zip(&o.run).chain(self.run_state.iter_mut().zip(&o.run_state))
            .chain(self.base_state.iter_mut().zip(&o.base_state)).chain(self.context.iter_mut().zip(&o.context))
            .chain([(&mut self.class, &o.class)]);
        for (a, b) in pairs { a.iter_mut().zip(b).for_each(|(x, y)| *x += y) }
        for (a, b) in self.quality.iter_mut().zip(&o.quality) { a.iter_mut().zip(b).for_each(|(x, y)| *x += y) }
        self.moves.add(&o.moves);
        self.log += o.log;
    }
}

/// Chance of each kind of error for one run in one state. Length changes share a ceiling of 90%.
struct Chances { longer: f64, shorter: f64, sub: f64, foreign: f64 }

impl Fit {
    fn chances(&self, s: &Seen) -> [Chances; STATES] {
        let (g, l, x) = (run_group(s.len as usize), s.base as usize * RUN + (s.len as usize).min(RUN - 1), s.context as usize);
        let up = self.run[l] * self.context[x];
        let down = self.run[4 * RUN + l] * self.context[CONTEXTS + x];
        let sub = self.context[SUB * CONTEXTS + x] * s.len as f64;
        let foreign = self.context[FOREIGN * CONTEXTS + x] * s.len as f64;
        std::array::from_fn(|k| {
            let (a, b) = (up * self.run_state[k * GROUPS + g], down * self.run_state[(STATES + k) * GROUPS + g]);
            let cap = (0.9 / (a + b)).min(1.0);
            Chances { longer: a * cap, shorter: b * cap, sub: (sub * self.base_state[k]).min(0.5), foreign: (foreign * self.base_state[STATES + k]).min(0.5) }
        })
    }

    fn errors(&self, s: &Seen, c: &[Chances; STATES]) -> Row {
        let g = run_group(s.len as usize);
        std::array::from_fn(|k| {
            let c = &c[k];
            let mut p = match s.change {
                0 => 1.0 - c.longer - c.shorter,
                n if n > 0 => c.longer * self.size[g * SIZES + n as usize - 1],
                n => c.shorter * self.size[(GROUPS + g) * SIZES + n.unsigned_abs() as usize - 1],
            };
            p *= if s.sub == 0 { 1.0 - c.sub } else { c.sub };
            p *= if s.foreign == 0 { 1.0 - c.foreign } else { c.foreign };
            p.max(1e-30).ln() as f32
        })
    }

    /// Row of the quality table for each read base of one run.
    fn rows(&self, s: &Seen, bases: &[(u8, u8)], prev: &mut usize, k: usize, mut visit: impl FnMut(usize)) {
        let d = self.difficulty[s.context as usize] as usize;
        for &(q, tag) in bases {
            visit((((tag as usize * DIFFICULTY + d) * PREV) + *prev) * k + q as usize);
            *prev = self.before[q as usize] as usize;
        }
    }

    fn expect(&self, sample: &Sample, reads: &[(Range<usize>, Range<usize>)], k: usize) -> Counts {
        let mut out = Counts::new(k);
        let mut work = Work::default();
        let mut logs: Vec<Row> = Vec::new();
        let mut seen: Vec<Vec<Row>> = vec![Vec::new(); CLASSES];
        let mut mix: Vec<Row> = Vec::new();
        let mut moves = vec![0f64; CLASSES * STATES * STATES];
        for (runs, bases) in reads {
            let runs = &sample.runs[runs.clone()];
            logs.clear();
            let (mut at, mut prev) = (bases.start, PREV - 1);
            for s in runs {
                let mine = &sample.bases[at..at + s.bases as usize];
                at += mine.len();
                let mut row = if s.known { self.errors(s, &self.chances(s)) } else { [0.0; STATES] };
                self.rows(s, mine, &mut prev, k, |i| if s.known {
                    row.iter_mut().zip(&self.logs[i]).for_each(|(a, b)| *a += b);
                });
                logs.push(row);
            }
            work.emissions(&logs);
            moves.fill(0.0);
            let mut weight: Vec<f64> = (0..CLASSES).map(|c| self.class[c].ln()
                + work.posterior(&self.chain, c, 1, |_| 0, &mut seen[c], &mut moves[c * STATES * STATES..][..STATES * STATES])).collect();
            out.log += weigh(&mut weight);
            mix.clear();
            mix.resize(runs.len(), [0.0; STATES]);
            for (c, &w) in weight.iter().enumerate().filter(|x| *x.1 > 1e-6) {
                out.class[c] += w;
                for (a, b) in out.moves.next[c * STATES * STATES..].iter_mut().zip(&moves[c * STATES * STATES..][..STATES * STATES]) { *a += w * b }
                for i in 0..STATES { out.moves.start[c * STATES + i] += w * seen[c][0][i] as f64 }
                for (m, s) in mix.iter_mut().zip(&seen[c]) {
                    m.iter_mut().zip(s).for_each(|(a, b)| *a += w as f32 * b);
                }
            }
            let (mut at, mut prev) = (bases.start, PREV - 1);
            for (s, p) in runs.iter().zip(&mix) {
                let mine = &sample.bases[at..at + s.bases as usize];
                at += mine.len();
                self.rows(s, mine, &mut prev, k, |i| if s.known {
                    out.quality[i].iter_mut().zip(p).for_each(|(a, b)| *a += b);
                });
                if s.known { self.tally(s, p, &mut out) }
            }
        }
        out
    }

    fn tally(&self, s: &Seen, p: &Row, out: &mut Counts) {
        let c = self.chances(s);
        let (g, l, x) = (run_group(s.len as usize), s.base as usize * RUN + (s.len as usize).min(RUN - 1), s.context as usize);
        let hits = [s.change > 0, s.change < 0, s.sub > 0, s.foreign > 0];
        let mut fit = [0f64; 4];
        for (k, c) in c.iter().enumerate() {
            let w = p[k] as f64;
            let e = [c.longer * w, c.shorter * w, c.sub * w, c.foreign * w];
            for i in 0..4 { fit[i] += e[i] }
            for i in 0..2 {
                let at = (i * STATES + k) * GROUPS + g;
                out.run_state[1][at] += e[i];
                out.base_state[1][i * STATES + k] += e[2 + i];
                if hits[i] { out.run_state[0][at] += w }
                if hits[2 + i] { out.base_state[0][i * STATES + k] += w }
            }
        }
        for i in 0..4 {
            out.context[1][i * CONTEXTS + x] += fit[i];
            if hits[i] { out.context[0][i * CONTEXTS + x] += 1.0 }
        }
        for i in 0..2 {
            out.run[1][i * 4 * RUN + l] += fit[i];
            if hits[i] { out.run[0][i * 4 * RUN + l] += 1.0 }
        }
    }

    /// Error effects multiply each other, so each round moves one family and leaves the others in place.
    fn improve(&mut self, c: &Counts, round: usize, k: usize) {
        self.class = c.class.iter().map(|x| x + 0.5).collect();
        let total: f64 = self.class.iter().sum();
        self.class.iter_mut().for_each(|x| *x /= total);
        self.chain = c.moves.fit(CLASSES);
        self.smooth(&c.quality, k);
        let scale = |t: &mut [f64], c: &[Vec<f64>; 2], prior: f64| {
            for (i, x) in t.iter_mut().enumerate() { *x *= (c[0][i] + prior) / (c[1][i] + prior) }
        };
        match round % 3 {
            0 => {
                scale(&mut self.run_state, &c.run_state, 1.0);
                scale(&mut self.base_state, &c.base_state, 1.0);
            }
            1 => for kind in 0..4 {
                let at = kind * CONTEXTS;
                let (hit, fit) = (&c.context[0][at..at + CONTEXTS], &c.context[1][at..at + CONTEXTS]);
                let old = &mut self.context[at..at + CONTEXTS];
                // Seven bases borrow from the inner five, and those from no effect.
                let (mut near, mut chance) = (vec![4.0; FIVE], vec![4.0; FIVE]);
                for i in 0..CONTEXTS { near[i % FIVE] += hit[i]; chance[i % FIVE] += fit[i] / old[i] }
                for i in 0..CONTEXTS {
                    old[i] = (hit[i] + 8.0 * near[i % FIVE] / chance[i % FIVE]) / (fit[i] / old[i] + 8.0);
                }
            },
            _ => for row in 0..8 {
                let mut rate = 0.0;
                for len in 1..RUN {
                    let i = row * RUN + len;
                    let chance = c.run[1][i] / self.run[i];
                    // Five borrowed events carry the previous length into sparse ones. Risk does not fall with length.
                    rate = if rate > 0.0 { ((c.run[0][i] + 5.0) / (chance + 5.0 / rate)).max(if len > 4 { rate } else { 0.0 }) }
                        else { (c.run[0][i] + 0.5) / (chance + 500.0) };
                    self.run[i] = rate.min(0.8);
                }
            },
        }
    }

    /// Sparse rows borrow from the same row over all difficulties, then over all states, then from the tag.
    fn smooth(&mut self, counts: &[Row], k: usize) {
        let width = DIFFICULTY * PREV * k;
        self.quality.resize(counts.len() * STATES, 0.0);
        let all: Vec<f64> = (0..k).map(|q| counts.iter().skip(q).step_by(k).flatten().map(|&x| x as f64).sum::<f64>() + 0.1).collect();
        let sum: f64 = all.iter().sum();
        self.quality.par_chunks_mut(width * STATES).zip(counts.par_chunks(width)).for_each(|(out, counts)| {
            let mut tag: Vec<f64> = (0..k).map(|q| 5.0 * all[q] / sum + counts.iter().skip(q).step_by(k).flatten().map(|&x| x as f64).sum::<f64>()).collect();
            let total: f64 = tag.iter().sum();
            tag.iter_mut().for_each(|x| *x /= total);
            for prev in 0..PREV {
                let mut pooled = vec![[0f64; STATES]; k];
                for d in 0..DIFFICULTY { for q in 0..k { for s in 0..STATES {
                    pooled[q][s] += counts[(d * PREV + prev) * k + q][s] as f64;
                }}}
                let mut any: Vec<f64> = (0..k).map(|q| 5.0 * tag[q] + pooled[q].iter().sum::<f64>()).collect();
                let total: f64 = any.iter().sum();
                any.iter_mut().for_each(|x| *x /= total);
                for s in 0..STATES {
                    let total: f64 = 15.0 + pooled.iter().map(|x| x[s]).sum::<f64>();
                    for q in 0..k { pooled[q][s] = (pooled[q][s] + 15.0 * any[q]) / total }
                    for d in 0..DIFFICULTY {
                        let at = (d * PREV + prev) * k;
                        let total: f64 = 15.0 + counts[at..at + k].iter().map(|x| x[s] as f64).sum::<f64>();
                        for q in 0..k { out[(at + q) * STATES + s] = ((counts[at + q][s] as f64 + 15.0 * pooled[q][s]) / total) as f32 }
                    }
                }
            }
        });
        self.logs.resize(counts.len(), [0.0; STATES]);
        self.logs.par_iter_mut().zip(self.quality.par_chunks(STATES)).for_each(|(l, q)| *l = std::array::from_fn(|s| (q[s] + 1e-9).ln()));
    }

    /// States start as local quality levels and classes as read quality levels.
    fn start(sample: &Sample, alphabet: &[u8], run: Vec<f64>) -> Self {
        let k = alphabet.len();
        let mut used = vec![0f64; k];
        sample.bases.iter().for_each(|b| used[b.0 as usize] += 1.0);
        let phred = |b: &(u8, u8)| alphabet[b.0 as usize] as f64;
        let average = |b: &[(u8, u8)]| b.iter().map(phred).sum::<f64>() / b.len().max(1) as f64;
        let cut = |mut x: Vec<f64>, n: usize, bend: f64| -> Vec<f64> {
            x.sort_by(f64::total_cmp);
            (1..n).map(|i| x[(((i as f64 / n as f64).powf(bend)) * (x.len() - 1) as f64) as usize]).collect()
        };
        const STRETCH: usize = 40;
        let mut local = Vec::new();
        let mut whole = Vec::new();
        // Mean quality of correct first bases relative to their read ranks the contexts.
        let mut rank = vec![(0f64, 0f64); CONTEXTS];
        for (runs, bases) in &sample.reads {
            let level = average(&sample.bases[bases.clone()]);
            whole.push(level);
            let mut at = bases.start;
            for part in sample.runs[runs.clone()].chunks(STRETCH) {
                let end = at + part.iter().map(|s| s.bases as usize).sum::<usize>();
                local.push(average(&sample.bases[at..end]));
                for s in part {
                    if s.known && s.bases > 0 && s.change == 0 && s.sub == 0 {
                        let r = &mut rank[s.context as usize];
                        *r = (r.0 + phred(&sample.bases[at]) - level, r.1 + 1.0);
                    }
                    at += s.bases as usize;
                }
            }
        }
        let (state_cuts, class_cuts) = (cut(local.clone(), STATES, 1.5), cut(whole.clone(), CLASSES, 1.3));
        let above = |cuts: &[f64], x: f64| cuts.iter().filter(|&&c| x > c).count();
        let mut visits = vec![0f64; CLASSES * STATES];
        let mut class = vec![0.5; CLASSES];
        let mut fit = Fit {
            class: Vec::new(), chain: Chain { start: Vec::new(), next: Vec::new() }, run, run_state: vec![1.0; 2 * STATES * GROUPS],
            size: vec![0.0; 2 * GROUPS * SIZES], base_state: vec![0.0; 2 * STATES], called: vec![0.0; 64], foreign_size: vec![0.0; SIZES],
            context: vec![1.0; 4 * CONTEXTS], difficulty: ranks(&rank), before: previous(&used), quality: Vec::new(), logs: Vec::new(),
        };
        let mut counts = vec![[0f32; STATES]; TAGS * DIFFICULTY * PREV * k];
        let (mut events, mut chance) = ([1.0; 2], 1e3);
        let mut local = local.into_iter();
        for ((runs, bases), level) in sample.reads.iter().zip(whole) {
            let c = above(&class_cuts, level);
            class[c] += 1.0;
            let (mut at, mut prev) = (bases.start, PREV - 1);
            for part in sample.runs[runs.clone()].chunks(STRETCH) {
                let state = above(&state_cuts, local.next().unwrap());
                visits[c * STATES + state] += part.len() as f64;
                for s in part {
                    fit.rows(s, &sample.bases[at..at + s.bases as usize], &mut prev, k, |i| if s.known {
                        counts[i].iter_mut().enumerate().for_each(|(j, x)| *x += if j == state { 0.98 } else { 0.02 / STATES as f32 });
                    });
                    at += s.bases as usize;
                    if !s.known { continue }
                    chance += s.len as f64;
                    let g = run_group(s.len as usize);
                    if s.change != 0 {
                        let side = if s.change > 0 { LONGER } else { SHORTER };
                        fit.size[(side * GROUPS + g) * SIZES + s.change.unsigned_abs() as usize - 1] += 1.0;
                    }
                    if s.sub > 0 {
                        events[0] += 1.0;
                        fit.called[(s.before * 16 + s.base * 4 + s.sub - 1) as usize] += 1.0;
                    }
                    if s.foreign > 0 {
                        events[1] += 1.0;
                        fit.foreign_size[s.foreign as usize - 1] += 1.0;
                    }
                }
            }
        }
        let total: f64 = class.iter().sum();
        fit.class = class.iter().map(|x| x / total).collect();
        fit.chain = Chain::sticky(&visits, CLASSES, 1, 0.97);
        for (i, x) in fit.base_state.iter_mut().enumerate() { *x = events[i / STATES] / chance }
        for row in fit.size.chunks_mut(SIZES).chain([&mut fit.foreign_size[..]]) {
            row.iter_mut().enumerate().for_each(|(i, x)| *x += 1.0 / (i + 1).pow(3) as f64);
            let total: f64 = row.iter().sum();
            row.iter_mut().for_each(|x| *x /= total);
        }
        for (i, row) in fit.called.chunks_mut(4).enumerate() {
            for b in 0..4 { if b == i % 4 { row[b] = 0.0 } else { row[b] += 1.0 } }
            let total: f64 = row.iter().sum();
            row.iter_mut().for_each(|x| *x /= total);
        }
        fit.smooth(&counts, k);
        fit
    }
}

/// Splits contexts into equally used groups from poorly to well read ones.
fn ranks(seen: &[(f64, f64)]) -> Vec<u8> {
    let all = seen.iter().fold((0.0, 1.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let mut near = vec![(20.0 * all.0 / all.1, 20.0); FIVE];
    for (i, s) in seen.iter().enumerate() { near[i % FIVE].0 += s.0; near[i % FIVE].1 += s.1 }
    let level: Vec<f64> = seen.iter().enumerate().map(|(i, s)| {
        let n = near[i % FIVE];
        (s.0 + 40.0 * n.0 / n.1) / (s.1 + 40.0)
    }).collect();
    let mut order: Vec<usize> = (0..seen.len()).collect();
    order.sort_by(|&a, &b| level[a].total_cmp(&level[b]).then(a.cmp(&b)));
    let (mut out, mut sum) = (vec![0u8; seen.len()], 0.0);
    for i in order {
        out[i] = ((sum / all.1 * DIFFICULTY as f64) as usize).min(DIFFICULTY - 1) as u8;
        sum += seen[i].1;
    }
    out
}

/// Groups neighbouring qualities so that each holds a similar share, however uneven their use.
fn previous(used: &[f64]) -> Vec<u8> {
    let (mut left, mut group, mut held) = (used.iter().sum::<f64>(), 0, 0.0);
    used.iter().rev().map(|&n| {
        if held > 0.0 && held + n / 2.0 > left / (PREV - 1 - group) as f64 && group < PREV - 2 {
            left -= held;
            group += 1;
            held = 0.0;
        }
        held += n;
        group as u8
    }).collect::<Vec<_>>().into_iter().rev().collect()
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
            means[(mean(&r.qual) * 64.0) as usize] += 1;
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
    let better = |r: &Read| (mean(&r.qual) * 64.0) as usize > bar;

    // Pass two collects every difference to find variants.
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
    let variants: std::collections::HashSet<(usize, usize)> = found.iter()
        .filter(|(&(c, p), (len, list))| variant(*len, at(c, p, 0), at(c, p, 2), list)).map(|(&k, _)| k).collect();
    drop(found);

    // Pass three keeps a random part of the reads for the states and all of them for run lengths.
    let keep = SAMPLE * 1.4 / aligned;
    let mut rng = Rng::new(1, 0);
    let mut sample = Sample::default();
    let (mut hit, mut seen) = (vec![0f64; 8 * RUN], vec![0f64; 8 * RUN]);
    let k = alphabet.len();
    let (mut ragged, mut ragged_seen, mut ragged_size, mut ragged_quality) = ([0f32; 2], 0f32, vec![0f32; 2 * RAGGED], vec![0f32; PREV * k]);
    let mut clips: Vec<Vec<u8>> = Vec::new();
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
            let i = code(if r.reverse { complement(s.base) } else { s.base }) * RUN + s.len.min(RUN - 1);
            for (side, wrong) in [(LONGER, s.change() > 0), (SHORTER, s.change() < 0)] {
                seen[side * 4 * RUN + i] += 1.0;
                hit[side * 4 * RUN + i] += wrong as u8 as f64;
            }
            let wrong = s.sub.is_some() as u8 as f64;
            good += (s.len as f64 - s.change().min(0).unsigned_abs() as f64 - wrong).max(0.0);
            bad += s.change().unsigned_abs() as f64 + s.foreign as f64 + wrong;
        }
        if good + bad > 0.0 { identity += good / (good + bad) }
        if rng.unit() < keep { collect(r, seq, &steps, &bases, known, &index, &mut sample) }
        // An alignment that stops at the edge of the reference clips good bases.
        if r.start >= 200 && steps[ends].start + 200 < seq.len() {
            ragged_seen += 1.0;
            let n = r.ops.len();
            for (at, (kind, size)) in [(0, r.ops[0]), (1, r.ops[n - 1])] {
                if kind == Kind::SoftClip && size <= RAGGED {
                    let end = at ^ r.reverse as usize;
                    ragged[end] += 1.0;
                    ragged_size[end * RAGGED + size - 1] += 1.0;
                    let clip = if at == 0 { &r.qual[..size] } else { &r.qual[r.qual.len() - size..] };
                    let turn = |q: &u8| index[(*q as usize).min(93)] as u8;
                    clips.push(if r.reverse { clip.iter().rev().map(turn).collect() } else { clip.iter().map(turn).collect() });
                }
            }
        }
    })?;
    if sample.runs.iter().filter(|s| s.known).count() < 300_000 {
        return Err("Too little sequence is covered at 8x or more to separate errors from variants. Use a deeper BAM or region.".into());
    }

    let run = hit.iter().zip(&seen).map(|(h, n)| (h + 0.5) / (n + 500.0)).collect();
    let mut fit = Fit::start(&sample, &alphabet, run);
    // Fixed parts, summed in order, give the same model at any thread count.
    let parts: Vec<_> = sample.reads.chunks(sample.reads.len().div_ceil(16)).collect();
    let mut last = f64::NEG_INFINITY;
    for round in 0..ROUNDS {
        let done: Vec<Counts> = parts.par_iter().map(|p| fit.expect(&sample, p, k)).collect();
        let mut sum = done.into_iter();
        let mut counts = sum.next().unwrap();
        sum.for_each(|c| counts.add(&c));
        fit.improve(&counts, round, k);
        if round >= 8 && counts.log - last < 1e-5 * sample.bases.len() as f64 { break }
        last = counts.log;
    }

    for clip in &clips {
        let mut prev = PREV - 1;
        for &q in clip {
            ragged_quality[prev * k + q as usize] += 1.0;
            prev = fit.before[q as usize] as usize;
        }
    }
    ragged_quality.iter_mut().for_each(|x| *x += 0.01);
    ragged_quality.chunks_mut(k).for_each(normalise);
    for row in ragged_size.chunks_mut(RAGGED) { row[0] += 1.0; normalise(row) }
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
    let single = |x: &[f64]| x.iter().map(|&v| short(v as f32)).collect::<Vec<f32>>();
    let mut quality = vec![0f32; fit.quality.len()];
    for (i, table) in fit.quality.chunks(k * STATES).enumerate() {
        for q in 0..k { for s in 0..STATES {
            // Below one in 100,000 the value is smoothing, not data.
            let x = table[q * STATES + s];
            quality[(i * STATES + s) * k + q] = if x < 1e-5 { 0.0 } else { short(x) };
        }}
    }
    fit.chain.next.iter_mut().chain(&mut fit.chain.start).for_each(|x| *x = short(*x));
    Ok(Long {
        reads, mean_identity: identity / reads.max(1) as f64, shortest, longest, lengths: histogram,
        class: single(&fit.class), run: single(&fit.run), run_state: single(&fit.run_state), size: single(&fit.size),
        base_state: single(&fit.base_state), called: single(&fit.called), foreign_size: single(&fit.foreign_size),
        context: single(&fit.context), chain: fit.chain, difficulty: fit.difficulty, before: fit.before,
        ragged: ragged.iter().map(|x| x / ragged_seen.max(1.0)).collect(), ragged_size, ragged_quality, alphabet, quality,
    })
}

/// Three significant digits keep the model file small.
fn short(x: f32) -> f32 {
    if x == 0.0 { return 0.0 }
    let scale = 10f64.powi(2 - (x.abs() as f64).log10().floor() as i32);
    ((x as f64 * scale).round() / scale) as f32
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
    walk: Walk,
    size: Alias,
    foreign_size: Alias,
    ragged_size: Alias,
    ragged_quality: Alias,
    called: Alias,
    quality: Alias,
}

pub fn run(job: &Job, out: &mut [Out], progress: impl FnMut(f64)) -> Result<Totals> {
    let m = job.model;
    let k = m.alphabet.len();
    let t = Tables {
        class: Alias::new(&m.class, CLASSES),
        walk: Walk::new(&m.chain, 1),
        size: Alias::new(&m.size, SIZES),
        foreign_size: Alias::new(&m.foreign_size, SIZES),
        ragged_size: Alias::new(&m.ragged_size, RAGGED),
        ragged_quality: Alias::new(&m.ragged_quality, k),
        called: Alias::new(&m.called, 4),
        quality: Alias::new(&m.quality, k),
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
    let mut state = t.walk.start(class, rng);
    let (mut right, mut aligned, mut prev, mut before, mut gone) = (0, 0, PREV - 1, 0, false);
    let ragged = |end: usize, prev: &mut usize, seq: &mut Vec<u8>, qual: &mut Vec<u8>, rng: &mut Rng| {
        if rng.unit() < m.ragged[end] as f64 {
            for _ in 0..=t.ragged_size.sample(end, rng) {
                let q = t.ragged_quality.sample(*prev, rng);
                *prev = m.before[q] as usize;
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
        if p > 0 { state = t.walk.next(class, 0, state, rng) }
        let (cur, g, x) = (code(base), run_group(len), context(template, p, len, false));
        let l = cur * RUN + len.min(RUN - 1);
        let gain = (m.run[l] * m.run_state[state * GROUPS + g] * m.context[x]) as f64;
        let loss = (m.run[4 * RUN + l] * m.run_state[(STATES + state) * GROUPS + g] * m.context[CONTEXTS + x]) as f64;
        // Both chances share one draw and keep their ratio when a poor state pushes them past 90%.
        let scale = (0.9 / (gain + loss)).min(1.0);
        let u = rng.unit();
        let (n, change) = if u < gain * scale {
            let x = t.size.sample(g, rng) + 1;
            (len + x, x)
        } else if u < (gain + loss) * scale {
            let x = (t.size.sample(GROUPS + g, rng) + 1).min(len);
            (len - x, x)
        } else {
            (len, 0)
        };
        aligned += len.max(n);
        right += len.min(n);
        let chance = |kind: usize| ((m.base_state[(kind - SUB) * STATES + state] * m.context[kind * CONTEXTS + x]) as f64 * len as f64).min(0.5);
        let wrong = if n > 0 && rng.unit() < chance(SUB) { rng.below(n) } else { usize::MAX };
        let row = |tag: usize, prev: usize| ((tag * DIFFICULTY + m.difficulty[x] as usize) * PREV + prev) * STATES + state;
        for j in 0..n {
            let (mut call, mut role) = (base, Role::Run);
            if j == wrong {
                call = b"ACGT"[t.called.sample(before * 4 + cur, rng)];
                role = Role::Sub;
                right = right.saturating_sub(1);
            }
            let position = if j == 0 { 0 } else if j + 1 == n { 2 } else { 1 };
            let q = t.quality.sample(row(tag(role, len, position, change > 0 || (gone && j == 0)), prev), rng);
            prev = m.before[q] as usize;
            seq.push(call);
            qual.push(m.alphabet[q] + 33);
        }
        gone = n == 0;
        before = cur;
        if rng.unit() < chance(FOREIGN) {
            for _ in 0..=t.foreign_size.sample(0, rng) {
                let q = t.quality.sample(row(tag(Role::Foreign, len, 0, false), prev), rng);
                prev = m.before[q] as usize;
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
        assert_eq!(context(forward, 3, 3, false), context(&back, 3, 3, true));
        assert_ne!(context(forward, 3, 3, false), context(&back, 3, 3, false));
        assert_eq!(context(forward, 0, 1, false) % 3, 0);
    }

    #[test]
    fn quality_groups_split_uneven_use() {
        let mut used = vec![1.0; 40];
        used[39] = 1000.0;
        let g = previous(&used);
        assert!(g.windows(2).all(|w| w[0] >= w[1]) && g[39] == 0 && g[38] > 0);
        assert!(*g.iter().max().unwrap() == PREV as u8 - 2);
        assert!(previous(&[5.0; 4]).iter().collect::<std::collections::HashSet<_>>().len() == 4);
    }

    /// Reads drawn from known tables must give those tables back.
    #[test]
    fn fit_recovers_a_drifting_error_rate() {
        let mut rng = Rng::new(5, 0);
        let (alphabet, mut sample) = ([5u8, 15, 30, 40], Sample::default());
        for _ in 0..80 {
            let (a, b) = (sample.runs.len(), sample.bases.len());
            let mut poor = rng.unit() < 0.5;
            for _ in 0..2000 {
                if rng.unit() < 0.01 { poor = !poor }
                let lost = rng.unit() < if poor { 0.10 } else { 0.005 };
                let q = if rng.unit() < 0.8 { 2 * !poor as u8 } else { 2 * poor as u8 } + rng.below(2) as u8;
                let context = rng.below(CONTEXTS / 3) as u32 * 3;
                sample.runs.push(Seen { context, bases: !lost as u16, len: 1, base: rng.below(4) as u8, before: 0, change: -(lost as i8), sub: 0, foreign: 0, known: true });
                if !lost { sample.bases.push((q, 0)) }
            }
            sample.reads.push((a..sample.runs.len(), b..sample.bases.len()));
        }
        let mut fit = Fit::start(&sample, &alphabet, vec![0.05; 8 * RUN]);
        let mut last = f64::NEG_INFINITY;
        for round in 0..12 {
            let c = fit.expect(&sample, &sample.reads, 4);
            assert!(c.log > last - 50.0, "likelihood fell from {last} to {}", c.log);
            last = c.log;
            fit.improve(&c, round, 4);
        }
        let c = fit.expect(&sample, &sample.reads, 4);
        let rate = |k: usize| fit.run[4 * RUN + 1] * fit.run_state[(STATES + k) * GROUPS];
        let used: Vec<f64> = (0..STATES).map(|k| c.quality.iter().map(|r| r[k] as f64).sum()).collect();
        let total: f64 = used.iter().sum();
        let mean: f64 = (0..STATES).map(|k| rate(k) * used[k]).sum::<f64>() / total;
        let square: f64 = (0..STATES).map(|k| rate(k).powi(2) * used[k]).sum::<f64>() / total;
        // Half of all runs fail at 10% and half at 0.5%.
        assert!((mean / 0.0525 - 1.0).abs() < 0.1, "{mean}");
        assert!((square.sqrt() / 0.0708 - 1.0).abs() < 0.15, "{}", square.sqrt());
    }
}
