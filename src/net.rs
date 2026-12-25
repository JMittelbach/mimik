//! One small recurrent network for every platform. Each tick, a cycle or a homopolymer run, adds up rows of learned
//! tables, updates a memory of `H` numbers and scores errors and qualities through a layer of the same width. All sums use one fixed order and fused
//! arithmetic, so results do not depend on threads or on the width of the processor's vectors.

use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Table rows added per tick and per quality.
pub const ROWS: usize = 10;
pub const EXTRA: usize = 2;
/// Error outcomes: length change from -3 to 3, called base, foreign bases from 0 to 2.
pub const PARTS: [usize; 4] = [0, 7, 11, 14];
const E: usize = PARTS[3];
/// Ticks between updates of the weights.
const SPAN: usize = 128;
const LANES: usize = 96;
/// Fixed groups of lanes. Their gradients are summed in order.
const GROUPS: usize = 8;

#[derive(Serialize, Deserialize, Clone)]
pub struct Net<const H: usize> {
    /// Rows of the tick table and of the quality table, then the number of quality values.
    pub entries: usize,
    pub extras: usize,
    pub values: usize,
    pub weights: Vec<f32>,
}

/// Start of each weight block. Matrices are stored by input, so products need no horizontal sums.
struct Layout { gate: usize, skip: usize, risk: usize, extra: usize, turn: usize, gate_bias: usize, a: usize, a_bias: usize,
    b: usize, b_bias: usize, c: usize, c_bias: usize, d: usize, d_bias: usize, end: usize }

fn layout<const H: usize>(entries: usize, extras: usize, values: usize) -> Layout {
    let (g, m) = (3 * H, H);
    let mut at = 0;
    let mut take = |n: usize| { at += n; at - n };
    Layout {
        gate: take(entries * g), skip: take(entries * m), risk: take(entries * m), extra: take(extras * m), turn: take(H * g),
        gate_bias: take(g), a: take(H * m), a_bias: take(m), b: take(m * values), b_bias: take(values),
        c: take(H * m), c_bias: take(m), d: take(m * E), d_bias: take(E), end: take(0),
    }
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-80.0, 80.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = n.mul_add(-1.428_606_8e-6, n.mul_add(-0.693_145_75, x));
    let p = r.mul_add(0.008_301_1, 0.041_906_2).mul_add(r, 0.166_675_9).mul_add(r, 0.499_991_5).mul_add(r, 0.999_999_9).mul_add(r, 1.0);
    // Within range after the clamp.
    p * f32::from_bits(((unsafe { n.to_int_unchecked::<i32>() } + 127) << 23) as u32)
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
fn add(out: &mut [f32], row: &[f32]) {
    out.iter_mut().zip(row).for_each(|(a, b)| *a += b);
}

#[inline(always)]
fn axpy(out: &mut [f32], k: f32, row: &[f32]) {
    out.iter_mut().zip(row).for_each(|(a, b)| *a = b.mul_add(k, *a));
}

/// out += sum of x[j] * rows[j], four rows at a time.
#[inline(always)]
fn product(out: &mut [f32], x: &[f32], rows: &[f32]) {
    let n = out.len();
    for (x, r) in x.chunks_exact(4).zip(rows.chunks_exact(4 * n)) {
        let (a, r) = r.split_at(n);
        let (b, r) = r.split_at(n);
        let (c, d) = r.split_at(n);
        for i in 0..n {
            out[i] = d[i].mul_add(x[3], c[i].mul_add(x[2], b[i].mul_add(x[1], a[i].mul_add(x[0], out[i]))));
        }
    }
}

/// Eight running sums, whatever the processor.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (x, y) in x.zip(y) { for i in 0..8 { s[i] = x[i].mul_add(y[i], s[i]) } }
    s.iter().sum::<f32>() + rest
}

/// Runs a function compiled for wide vectors where the processor has them.
macro_rules! wide {
    ($(#[$doc:meta])* $vis:vis fn $name:ident(&$self:ident $(, $arg:ident: $type:ty)*) $(-> $out:ty)? $body:block) => {
        $(#[$doc])*
        $vis fn $name(&$self $(, $arg: $type)*) $(-> $out)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn fast<const H: usize>(this: &Net<H> $(, $arg: $type)*) $(-> $out)? { this.plain($($arg),*) }
                #[allow(clippy::items_after_statements)]
                trait Plain<const H: usize> { fn plain(&self $(, $arg: $type)*) $(-> $out)?; }
                impl<const H: usize> Plain<H> for Net<H> { #[inline(always)] fn plain(&$self $(, $arg: $type)*) $(-> $out)? $body }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    // The features were just checked.
                    return unsafe { fast($self $(, $arg)*) };
                }
                $self.plain($($arg),*)
            }
            #[cfg(not(target_arch = "x86_64"))]
            $body
        }
    };
}

/// Memory of one molecule and the scores shared by all outcomes of its current tick.
#[derive(Clone)]
pub struct State<const H: usize> { h: [f32; H], quality: [f32; H] }

impl<const H: usize> Default for State<H> {
    fn default() -> Self { State { h: [0.0; H], quality: [0.0; H] } }
}

/// One training tick. Rows index the tick table, `outcome` the three error parts.
#[derive(Clone, Copy)]
pub struct Tick {
    pub rows: [u16; ROWS],
    pub outcome: [u8; 3],
    /// Whether the outcome is certain enough to learn from.
    pub known: bool,
    /// First quality that belongs to this tick.
    pub at: u32,
}

/// Marks a quality that only serves as context.
pub const SKIP: u8 = u8::MAX;

#[derive(Clone, Copy)]
pub struct Mark { pub extra: [u16; EXTRA], pub value: u8 }

/// How often each outcome occurred.
#[derive(Clone)]
pub struct Seen { pub errors: [u64; E], pub wrong: u64, pub qualities: Vec<u64> }

impl Seen {
    pub fn new(values: usize) -> Self { Seen { errors: [0; E], wrong: 0, qualities: vec![0; values] } }
    pub fn merge(mut self, other: Seen) -> Seen {
        self.errors.iter_mut().zip(other.errors).for_each(|(a, b)| *a += b);
        self.wrong += other.wrong;
        self.qualities.iter_mut().zip(other.qualities).for_each(|(a, b)| *a += b);
        self
    }
}

/// Training molecules laid end to end. The tick list ends with one spare entry that closes the last tick.
#[derive(Default)]
pub struct Data {
    pub ticks: Vec<Tick>,
    pub marks: Vec<Mark>,
    /// Start of every molecule.
    pub starts: Vec<u32>,
}

impl Data {
    pub fn seen(&self, values: usize) -> Seen {
        let mut seen = Seen::new(values);
        for t in self.ticks.iter().filter(|t| t.known) {
            for part in 0..3 { seen.errors[PARTS[part] + t.outcome[part] as usize] += 1 }
        }
        self.marks.iter().filter(|m| m.value != SKIP).for_each(|m| seen.qualities[m.value as usize] += 1);
        seen
    }

    pub fn close(&mut self) {
        self.starts.push(self.ticks.len() as u32);
        self.ticks.push(Tick { rows: [0; ROWS], outcome: [0; 3], known: false, at: self.marks.len() as u32 });
    }
}

/// What the backward pass needs from one tick.
#[derive(Clone)]
struct Trace<const H: usize> { tick: u32, first: bool, before: [f32; H], r: [f32; H], z: [f32; H], n: [f32; H], u: [f32; H], after: [f32; H], back: [f32; H] }

struct Lane<const H: usize> { molecules: Vec<u32>, which: usize, tick: u32, h: [f32; H] }

impl<const H: usize> Net<H> {
    /// Weights per row of the three gates.
    const G: usize = 3 * H;
    const M: usize = H;

    pub fn check(&self) -> bool {
        self.values > 0 && self.weights.len() == layout::<H>(self.entries, self.extras, self.values).end && self.weights.iter().all(|x| x.is_finite())
    }

    fn new(entries: usize, extras: usize, values: usize, rng: &mut Rng) -> Self {
        let l = layout::<H>(entries, extras, values);
        let mut weights = vec![0f32; l.end];
        let mut fill = |at: usize, n: usize, size: f64| {
            for w in &mut weights[at..at + n] { *w = ((2.0 * rng.unit() - 1.0) * size) as f32 }
        };
        fill(l.gate, entries * Self::G, 0.15);
        fill(l.skip, l.extra - l.skip, 0.1);
        fill(l.extra, extras * Self::M, 0.3);
        fill(l.turn, H * Self::G, (1.0 / H as f64).sqrt());
        for (at, n) in [(l.a, H * Self::M), (l.a_bias, Self::M), (l.b, Self::M * values), (l.c, H * Self::M), (l.c_bias, Self::M), (l.d, Self::M * E)] { fill(at, n, (1.0 / Self::M as f64).sqrt()) }
        Net { entries, extras, values, weights }
    }

    fn row(&self, at: usize, i: usize, n: usize) -> &[f32] {
        &self.weights[at + i * n..][..n]
    }

    #[inline(always)]
    fn step(&self, l: &Layout, rows: &[u16; ROWS], h: &[f32; H]) -> ([f32; H], [f32; H], [f32; H], [f32; H], [f32; H]) {
        let mut x = [[0f32; H]; 3];
        let x = x.as_flattened_mut();
        x.copy_from_slice(&self.weights[l.gate_bias..][..Self::G]);
        for &i in rows { add(x, self.row(l.gate, i as usize, Self::G)) }
        let mut u = [[0f32; H]; 3];
        let u = u.as_flattened_mut();
        product(u, h, &self.weights[l.turn..][..H * Self::G]);
        let (mut r, mut z, mut n, mut out, mut un) = ([0f32; H], [0f32; H], [0f32; H], [0f32; H], [0f32; H]);
        for i in 0..H { r[i] = sigmoid(x[i] + u[i]) }
        for i in 0..H { z[i] = sigmoid(x[H + i] + u[H + i]) }
        for i in 0..H {
            un[i] = u[2 * H + i];
            n[i] = 2.0 * sigmoid(2.0 * un[i].mul_add(r[i], x[2 * H + i])) - 1.0;
            out[i] = z[i].mul_add(h[i] - n[i], n[i]);
        }
        (r, z, n, un, out)
    }

    #[inline(always)]
    fn layer(&self, matrix: usize, bias: usize, skip: usize, rows: &[u16; ROWS], h: &[f32; H]) -> [f32; H] {
        let mut out: [f32; H] = self.weights[bias..][..Self::M].try_into().unwrap();
        for &i in rows { add(&mut out, self.row(skip, i as usize, Self::M)) }
        product(&mut out, h, &self.weights[matrix..][..H * Self::M]);
        out
    }

    wide! {
        /// Moves the memory on by one tick.
        pub fn tick(&self, rows: &[u16; ROWS], s: &mut State<H>) {
            let l = layout::<H>(self.entries, self.extras, self.values);
            s.h = self.step(&l, rows, &s.h).4;
            s.quality = self.layer(l.a, l.a_bias, l.skip, rows, &s.h);
        }
    }

    wide! {
        /// Relative weights of the error outcomes of this tick.
        pub fn errors(&self, rows: &[u16; ROWS], s: &State<H>, out: &mut [f32; 14]) {
            let l = layout::<H>(self.entries, self.extras, self.values);
            let mut a = self.layer(l.c, l.c_bias, l.risk, rows, &s.h);
            for x in &mut a { *x = x.max(0.0) }
            *out = self.weights[l.d_bias..][..E].try_into().unwrap();
            product(out, &a, &self.weights[l.d..][..Self::M * E]);
            for x in out.iter_mut() { *x = exp(*x) }
        }
    }

    wide! {
        /// Relative weights of the quality values of the next base of this tick.
        pub fn quality(&self, extra: [u16; EXTRA], s: &State<H>, out: &mut [f32]) {
            let l = layout::<H>(self.entries, self.extras, self.values);
            let mut a = s.quality;
            for i in extra { add(&mut a, self.row(l.extra, i as usize, Self::M)) }
            for x in &mut a { *x = x.max(0.0) }
            let n = self.values;
            out[..n].copy_from_slice(&self.weights[l.b_bias..][..n]);
            for (x, r) in a.chunks_exact(4).zip(self.weights[l.b..][..Self::M * n].chunks_exact(4 * n)) {
                for i in 0..n {
                    out[i] = r[3 * n + i].mul_add(x[3], r[2 * n + i].mul_add(x[2], r[n + i].mul_add(x[1], r[i].mul_add(x[0], out[i]))));
                }
            }
            for x in &mut out[..n] { *x = exp(*x) }
        }
    }

    wide! {
        /// Loss and gradient over the next stretch of each lane. Returns summed losses of errors and qualities and their number.
        fn learn(&self, data: &Data, lanes: &mut [Lane<H>], grad: &mut [f32], train: bool) -> [f64; 3] {
            let l = layout::<H>(self.entries, self.extras, self.values);
            let nq = self.values;
            let mut total = [0f64; 3];
            let mut trace: Vec<Trace<H>> = Vec::with_capacity(SPAN);
            let mut p = vec![0f32; nq];
            for lane in lanes {
                trace.clear();
                for _ in 0..SPAN {
                    let Some(&m) = lane.molecules.get(lane.which) else { break };
                    let first = lane.tick == data.starts[m as usize];
                    if first { lane.h = [0.0; H] }
                    let id = lane.tick;
                    lane.tick += 1;
                    if lane.tick == data.starts[m as usize + 1] {
                        lane.which += 1;
                        if let Some(&next) = lane.molecules.get(lane.which) { lane.tick = data.starts[next as usize] }
                    }
                    let t = &data.ticks[id as usize];
                    let before = lane.h;
                    let (r, z, n, u, h) = self.step(&l, &t.rows, &before);
                    lane.h = h;
                    let mut back = [0f32; H];
                    if t.known {
                        let mut a = self.layer(l.c, l.c_bias, l.risk, &t.rows, &h);
                        for x in &mut a { *x = x.max(0.0) }
                        let mut o: [f32; E] = self.weights[l.d_bias..][..E].try_into().unwrap();
                        product(&mut o, &a, &self.weights[l.d..][..Self::M * E]);
                        for part in 0..3 {
                            let o = &mut o[PARTS[part]..PARTS[part + 1]];
                            total[0] += score(o, t.outcome[part] as usize) as f64;
                            // Errors are rare next to qualities.
                            o.iter_mut().for_each(|x| *x *= 3.0);
                        }
                        if train { self.pull(&o, &a, l.d, l.d_bias, l.c, l.c_bias, l.risk, &t.rows, &h, &[], l.extra, grad, &mut back) }
                    }
                    let shared = self.layer(l.a, l.a_bias, l.skip, &t.rows, &h);
                    for mark in data.marks[t.at as usize..data.ticks[id as usize + 1].at as usize].iter().filter(|m| m.value != SKIP) {
                        let mut a = shared;
                        for i in mark.extra { add(&mut a, self.row(l.extra, i as usize, Self::M)) }
                        for x in &mut a { *x = x.max(0.0) }
                        p.copy_from_slice(&self.weights[l.b_bias..][..nq]);
                        for (x, row) in a.iter().zip(self.weights[l.b..].chunks_exact(nq)) { axpy(&mut p, *x, row) }
                        total[1] += score(&mut p, mark.value as usize) as f64;
                        total[2] += 1.0;
                        if train { self.pull(&p, &a, l.b, l.b_bias, l.a, l.a_bias, l.skip, &t.rows, &h, &mark.extra, l.extra, grad, &mut back) }
                    }
                    if train { trace.push(Trace { tick: id, first, before, r, z, n, u, after: h, back }) }
                }
                let mut next = [0f32; H];
                for t in trace.iter().rev() {
                    let mut g = [[0f32; H]; 3];
                    let g = g.as_flattened_mut();
                    let mut kept = [0f32; H];
                    let mut un = [0f32; H];
                    for i in 0..H {
                        let d = next[i] + t.back[i];
                        kept[i] = d * t.z[i];
                        g[H + i] = d * (t.before[i] - t.n[i]) * t.z[i] * (1.0 - t.z[i]);
                        g[2 * H + i] = d * (1.0 - t.z[i]) * (1.0 - t.n[i] * t.n[i]);
                        g[i] = g[2 * H + i] * t.u[i] * t.r[i] * (1.0 - t.r[i]);
                        un[i] = g[2 * H + i] * t.r[i];
                    }
                    add(&mut grad[l.gate_bias..][..Self::G], g);
                    for &i in &data.ticks[t.tick as usize].rows { add(&mut grad[l.gate + i as usize * Self::G..][..Self::G], g) }
                    // The third gate sees the memory after the reset.
                    g[2 * H..].copy_from_slice(&un);
                    for j in 0..H {
                        axpy(&mut grad[l.turn + j * Self::G..][..Self::G], t.before[j], g);
                        next[j] = kept[j] + dot(self.row(l.turn, j, Self::G), g);
                    }
                    if t.first { next = [0.0; H] }
                    debug_assert!(t.after[0].is_finite());
                }
            }
            total
        }
    }

    /// Sends the error of one output layer back to its weights and to the memory.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pull(&self, error: &[f32], a: &[f32; H], out: usize, out_bias: usize, matrix: usize, bias: usize, skip: usize,
            rows: &[u16; ROWS], h: &[f32; H], extra: &[u16], extra_at: usize, grad: &mut [f32], back: &mut [f32; H]) {
        let n = error.len();
        add(&mut grad[out_bias..][..n], error);
        let mut d = [0f32; H];
        for m in 0..Self::M {
            if a[m] > 0.0 {
                axpy(&mut grad[out + m * n..][..n], a[m], error);
                d[m] = dot(self.row(out, m, n), error);
            }
        }
        add(&mut grad[bias..][..Self::M], &d);
        for &i in rows { add(&mut grad[skip + i as usize * Self::M..][..Self::M], &d) }
        for &i in extra { add(&mut grad[extra_at + i as usize * Self::M..][..Self::M], &d) }
        for j in 0..H {
            axpy(&mut grad[matrix + j * Self::M..][..Self::M], h[j], &d);
            back[j] += dot(self.row(matrix, j, Self::M), &d);
        }
    }

    /// Fits a network by gradient descent with moment estimates (Adam) and a rate that falls to 2%.
    pub fn train(data: &Data, entries: usize, extras: usize, values: usize, rounds: usize, mut report: impl FnMut(usize, [f64; 2])) -> Self {
        let mut rng = Rng::new(1, 0);
        let mut net = Net::new(entries, extras, values, &mut rng);
        let size = net.weights.len();
        let (mut m, mut v) = (vec![0f32; size], vec![0f32; size]);
        let mut grads = vec![vec![0f32; size]; GROUPS];
        let steps = (rounds * (data.ticks.len() / (LANES * SPAN) + 8)) as f64;
        let mut done = 0;
        for round in 0..rounds {
            let mut lanes = lanes(data, Some(&mut rng));
            let mut sum = [0f64; 3];
            while lanes.iter().any(|x| x.which < x.molecules.len()) {
                let parts: Vec<[f64; 3]> = lanes.par_chunks_mut(LANES / GROUPS).zip(&mut grads).map(|(lanes, g)| {
                    g.fill(0.0);
                    net.learn(data, lanes, g, true)
                }).collect();
                let part = parts.iter().fold([0.0; 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
                sum = std::array::from_fn(|i| sum[i] + part[i]);
                if part[2] == 0.0 { continue }
                let (first, rest) = grads.split_first_mut().unwrap();
                for g in rest { add(first, g) }
                let scale = 1.0 / part[2] as f32;
                let norm = (first.iter().map(|g| (g * scale) as f64 * (g * scale) as f64).sum::<f64>()).sqrt() as f32;
                let scale = scale / norm.max(1.0);
                done += 1;
                let progress = (done as f64 / steps).min(1.0);
                let rate = 8e-3 * (done as f64 / 60.0).min(1.0) * (0.5 + 0.5 * (std::f64::consts::PI * progress).cos()).max(0.02);
                let (keep_m, keep_v) = (0.9f32, 0.999f32);
                let rate = (rate * (1.0 - 0.999f64.powi(done)).sqrt() / (1.0 - 0.9f64.powi(done))) as f32;
                for i in 0..size {
                    let g = first[i] * scale;
                    m[i] = keep_m * m[i] + (1.0 - keep_m) * g;
                    v[i] = keep_v * v[i] + (1.0 - keep_v) * g * g;
                    net.weights[i] -= rate * m[i] / (v[i].sqrt() + 1e-8);
                }
            }
            report(round, [sum[0] / sum[2].max(1.0), sum[1] / sum[2].max(1.0)]);
        }
        net
    }

    /// Moves the offsets of outcomes towards the frequencies seen in real reads. A network that reads its own output
    /// can drift from them although it predicts real reads well.
    pub fn correct(&mut self, real: &Seen, written: &Seen) {
        let l = layout::<H>(self.entries, self.extras, self.values);
        let step = |a: &[u64], b: &[u64], i: usize| {
            let (x, y) = (a.iter().sum::<u64>() as f64, b.iter().sum::<u64>() as f64);
            // Two pseudo-counts keep rare outcomes in place.
            (((a[i] as f64 + 2.0 * x / (x + y)) / (b[i] as f64 + 2.0 * y / (x + y))) * y / x).ln() as f32
        };
        for part in [0, 2] {
            let r = PARTS[part]..PARTS[part + 1];
            for i in 0..r.len() { self.weights[l.d_bias + r.start + i] += 0.5 * step(&real.errors[r.clone()], &written.errors[r.clone()], i) }
        }
        for i in 0..self.values { self.weights[l.b_bias + i] += 0.5 * step(&real.qualities, &written.qualities, i) }
    }

    /// Mean loss per quality for errors and qualities.
    pub fn test(&self, data: &Data) -> [f64; 2] {
        let mut lanes = lanes(data, None);
        let parts: Vec<[f64; 3]> = lanes.par_chunks_mut(LANES / GROUPS).map(|lanes| {
            let mut sum = [0f64; 3];
            while lanes.iter().any(|x| x.which < x.molecules.len()) {
                let part = self.learn(data, lanes, &mut [], false);
                for i in 0..3 { sum[i] += part[i] }
            }
            sum
        }).collect();
        let sum = parts.iter().fold([0.0; 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        [sum[0] / sum[2], sum[1] / sum[2]]
    }
}

/// Shares molecules out so that all lanes have similar work.
fn lanes<const H: usize>(data: &Data, rng: Option<&mut Rng>) -> Vec<Lane<H>> {
    let mut order: Vec<u32> = (0..data.starts.len() as u32 - 1).collect();
    if let Some(rng) = rng {
        for i in (1..order.len()).rev() { order.swap(i, rng.below(i + 1)) }
    }
    let mut lanes: Vec<(u32, Lane<H>)> = (0..LANES).map(|_| (0, Lane { molecules: Vec::new(), which: 0, tick: 0, h: [0.0; H] })).collect();
    for m in order {
        let lane = lanes.iter_mut().min_by_key(|x| x.0).unwrap();
        if lane.1.molecules.is_empty() { lane.1.tick = data.starts[m as usize] }
        lane.0 += data.starts[m as usize + 1] - data.starts[m as usize];
        lane.1.molecules.push(m);
    }
    lanes.into_iter().map(|x| x.1).collect()
}

/// Turns scores into chances minus the observed outcome, which is the gradient. Returns the loss.
#[inline(always)]
fn score(x: &mut [f32], seen: usize) -> f32 {
    let top = x.iter().cloned().fold(f32::MIN, f32::max);
    x.iter_mut().for_each(|v| *v = exp(*v - top));
    let sum: f32 = x.iter().sum();
    x.iter_mut().for_each(|v| *v /= sum);
    let loss = -x[seen].max(1e-30).ln();
    x[seen] -= 1.0;
    loss
}

/// Draws an outcome in proportion to its weight.
#[inline]
pub fn draw(weights: &[f32], rng: &mut Rng) -> usize {
    let mut left = rng.unit() as f32 * weights.iter().sum::<f32>();
    for (i, w) in weights.iter().enumerate() {
        left -= w;
        if left < 0.0 { return i }
    }
    weights.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy(rng: &mut Rng, molecules: usize, length: usize) -> Data {
        let mut d = Data::default();
        for _ in 0..molecules {
            d.starts.push(d.ticks.len() as u32);
            let mut last = 4;
            for _ in 0..length {
                let mut rows = [0u16; ROWS];
                for (i, r) in rows.iter_mut().enumerate() { *r = (4 + i * 3 + rng.below(3)) as u16 }
                rows[0] = last;
                d.ticks.push(Tick { rows, outcome: [rng.below(7) as u8, rng.below(4) as u8, rng.below(3) as u8], known: rng.unit() < 0.9, at: d.marks.len() as u32 });
                for _ in 0..rng.below(3) {
                    // The next value usually repeats the previous one.
                    let value = if last < 4 && rng.unit() < 0.9 { last as u8 } else { rng.below(4) as u8 };
                    d.marks.push(Mark { extra: [rng.below(3) as u16, 3 + last.min(4)], value: if rng.unit() < 0.1 { SKIP } else { value } });
                    last = value as u16;
                }
            }
        }
        d.close();
        d
    }

    #[test]
    fn gradient_matches_small_changes() {
        let mut rng = Rng::new(8, 0);
        let data = toy(&mut rng, 3, 40);
        let mut net = Net::<32>::new(44, 8, 4, &mut rng);
        let mut grad = vec![0f32; net.weights.len()];
        let start = || lanes(&data, None);
        net.learn(&data, &mut start(), &mut grad, true);
        let l = layout::<32>(44, 8, 4);
        let loss = |net: &Net<32>| { let x = net.learn(&data, &mut start(), &mut [], false); 3.0 * x[0] + x[1] };
        for (name, at, n) in [("gate", l.gate, l.skip), ("skip", l.skip, l.risk), ("risk", l.risk, l.extra), ("extra", l.extra, l.turn),
            ("turn", l.turn, l.gate_bias), ("gate bias", l.gate_bias, l.a), ("a", l.a, l.b), ("b", l.b, l.c), ("c", l.c, l.d), ("d", l.d, l.end)] {
            // Step along the gradient of one block, so that single precision suffices.
            let norm = grad[at..n].iter().map(|g| (*g as f64).powi(2)).sum::<f64>().sqrt();
            let step = 0.02 / norm;
            let saved = net.weights.clone();
            let mut side = |k: f64| {
                for i in at..n { net.weights[i] = saved[i] + (k * step * grad[i] as f64) as f32 }
                loss(&net)
            };
            let slope = (side(1.0) - side(-1.0)) / 0.04;
            net.weights = saved;
            assert!((slope / norm - 1.0).abs() < 0.03, "{name}: {slope} {norm}");
        }
    }

    #[test]
    fn learns_memory_and_writes_what_it_scores() {
        let mut rng = Rng::new(9, 0);
        let data = toy(&mut rng, 400, 60);
        let net = Net::<32>::train(&data, 44, 8, 4, 100, |_, _| {});
        let [_, quality] = net.test(&data);
        // Repeats at 90% plus a quarter of the rest leave 0.35 nats, four equal values would cost 1.39.
        assert!(quality < 0.45, "{quality}");
        let mut state = State::default();
        let mut by_hand = 0.0;
        let mut n = 0.0;
        for t in 0..60 {
            let k = &data.ticks[t];
            net.tick(&k.rows, &mut state);
            for m in &data.marks[k.at as usize..data.ticks[t + 1].at as usize] {
                let mut w = [0f32; 4];
                net.quality(m.extra, &state, &mut w);
                if m.value != SKIP { by_hand -= (w[m.value as usize % 4] / w.iter().sum::<f32>()).ln() as f64; n += 1.0 }
            }
        }
        let mut lane = [Lane { molecules: vec![0], which: 0, tick: 0, h: [0.0; 32] }];
        let x = net.learn(&data, &mut lane, &mut [], false);
        assert!(x[2] == n && (x[1] - by_hand).abs() < 1e-2, "{x:?} {by_hand}");
    }

    #[test]
    fn correction_reaches_real_frequencies() {
        let mut rng = Rng::new(4, 0);
        let mut net = Net::<32>::new(44, 8, 4, &mut rng);
        let mut real = Seen::new(4);
        real.qualities = vec![100, 200, 300, 400];
        real.errors = [1, 1, 10, 976, 10, 1, 1, 250, 250, 250, 250, 900, 90, 10];
        let write = |net: &Net<32>| {
            let (mut seen, mut rng, mut s) = (Seen::new(4), Rng::new(5, 0), State::default());
            for i in 0..40_000 {
                let rows = std::array::from_fn(|j| ((i * 7 + j * 5) % 44) as u16);
                net.tick(&rows, &mut s);
                let (mut o, mut q) = ([0f32; 14], [0f32; 4]);
                net.errors(&rows, &s, &mut o);
                for part in 0..3 { seen.errors[PARTS[part] + draw(&o[PARTS[part]..PARTS[part + 1]], &mut rng)] += 1 }
                net.quality([0, 1], &s, &mut q);
                seen.qualities[draw(&q, &mut rng)] += 1;
            }
            seen
        };
        for _ in 0..10 { let seen = write(&net); net.correct(&real, &seen) }
        let seen = write(&net);
        assert!((seen.qualities[3] as f64 / 40_000.0 - 0.4).abs() < 0.02, "{:?}", seen.qualities);
        assert!((seen.errors[2] as f64 / 40_000.0 - 0.01).abs() < 0.003 && (seen.errors[12] as f64 / 40_000.0 - 0.09).abs() < 0.01, "{:?}", seen.errors);
    }

    #[test]
    fn fast_exponential_is_close() {
        for i in -700..700 {
            let x = i as f32 / 10.0;
            assert!((exp(x) as f64 / (x as f64).exp() - 1.0).abs() < 2e-5, "{x}");
        }
    }
}
