//! Hidden error states shared by every platform. A read or pair belongs to one class, which sets how its state
//! moves along the molecule. Error and quality tables belong to the states, so a read can be good in one stretch
//! and poor in the next.

use crate::bam::normalise;
use crate::rng::{Alias, Rng};
use serde::{Deserialize, Serialize};

pub const STATES: usize = 12;
pub type Row = [f32; STATES];

#[derive(Serialize, Deserialize, Clone)]
pub struct Chain {
    /// Start weight [class][state].
    pub start: Vec<f32>,
    /// Weight of the next state [class][block][state][next state].
    pub next: Vec<f32>,
}

/// Expected starts and moves collected over reads.
#[derive(Clone)]
pub struct Moves {
    pub start: Vec<f64>,
    pub next: Vec<f64>,
}

impl Moves {
    pub fn new(classes: usize, blocks: usize) -> Self {
        Moves { start: vec![0.0; classes * STATES], next: vec![0.0; classes * blocks * STATES * STATES] }
    }

    pub fn add(&mut self, o: &Moves) {
        self.start.iter_mut().zip(&o.start).for_each(|(a, b)| *a += b);
        self.next.iter_mut().zip(&o.next).for_each(|(a, b)| *a += b);
    }

    /// Blocks with few moves borrow from the whole read of their class.
    pub fn fit(&self, classes: usize) -> Chain {
        let blocks = self.next.len() / classes / STATES / STATES;
        let mut start: Vec<f32> = self.start.iter().map(|x| *x as f32 + 0.1).collect();
        start.chunks_mut(STATES).for_each(normalise);
        let mut next = Vec::with_capacity(self.next.len());
        for class in self.next.chunks(blocks * STATES * STATES) {
            for (i, row) in class.chunks(STATES).enumerate() {
                let mut pool = [1e-3; STATES];
                for b in 0..blocks {
                    for (p, x) in pool.iter_mut().zip(&class[(b * STATES + i % STATES) * STATES..]) { *p += x }
                }
                let total: f64 = pool.iter().sum();
                let borrowed = if blocks > 1 { 10.0 } else { 0.0 };
                let mut out: Vec<f32> = row.iter().zip(&pool).map(|(x, p)| (x + borrowed * p / total + 1e-3) as f32).collect();
                normalise(&mut out);
                next.extend(out);
            }
        }
        Chain { start, next }
    }
}

impl Chain {
    /// States that mostly stay, started from how often each class visits them.
    pub fn sticky(visits: &[f64], classes: usize, blocks: usize, stay: f32) -> Self {
        let mut start: Vec<f32> = visits.iter().map(|x| *x as f32 + 5.0).collect();
        start.chunks_mut(STATES).for_each(normalise);
        let mut next = Vec::with_capacity(classes * blocks * STATES * STATES);
        for class in start.chunks(STATES) {
            for _ in 0..blocks {
                for i in 0..STATES {
                    next.extend(class.iter().enumerate().map(|(j, p)| (1.0 - stay) * p + if i == j { stay } else { 0.0 }));
                }
            }
        }
        Chain { start, next }
    }

    pub fn check(&self, classes: usize, blocks: usize) -> bool {
        self.start.len() == classes * STATES && self.next.len() == classes * blocks * STATES * STATES
            && self.start.iter().chain(&self.next).all(|x| x.is_finite() && *x >= 0.0)
    }
}

/// Buffers for one molecule.
#[derive(Default)]
pub struct Work {
    scaled: Vec<Row>,
    top: Vec<f32>,
    ahead: Vec<Row>,
    scale: Vec<f32>,
}

impl Work {
    /// Log emissions become factors relative to the best state of each step.
    pub fn emissions(&mut self, logs: &[Row]) {
        self.scaled.clear();
        self.top.clear();
        for row in logs {
            let top = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            self.top.push(top);
            self.scaled.push(std::array::from_fn(|k| (row[k] - top).max(-60.0).exp()));
        }
    }

    /// Forward and backward pass for one class. Writes state probabilities by step, returns the log likelihood.
    /// `block` names the transition table used to enter a step.
    pub fn posterior(&mut self, chain: &Chain, class: usize, blocks: usize, block: impl Fn(usize) -> usize,
                     seen: &mut Vec<Row>, moves: &mut [f64]) -> f64 {
        let n = self.scaled.len();
        let table = |t: usize| &chain.next[(class * blocks + block(t)) * STATES * STATES..][..STATES * STATES];
        self.ahead.clear();
        self.scale.clear();
        let mut total = 0f64;
        let mut from: Row = chain.start[class * STATES..][..STATES].try_into().unwrap();
        for t in 0..n {
            let mut now = [0f32; STATES];
            if t > 0 {
                for (p, row) in from.iter().zip(table(t).chunks_exact(STATES)) {
                    for (x, w) in now.iter_mut().zip(row) { *x += p * w }
                }
            } else {
                now = from;
            }
            for (x, e) in now.iter_mut().zip(&self.scaled[t]) { *x = *x * e + 1e-30 }
            let sum: f32 = now.iter().sum();
            now.iter_mut().for_each(|x| *x /= sum);
            total += (sum as f64).ln() + self.top[t] as f64;
            self.scale.push(sum);
            self.ahead.push(now);
            from = now;
        }
        seen.clear();
        seen.resize(n, [0.0; STATES]);
        let mut back = [1f32; STATES];
        seen[n - 1] = self.ahead[n - 1];
        let mut sums = [0f32; STATES * STATES];
        for t in (0..n - 1).rev() {
            let into: Row = std::array::from_fn(|j| back[j] * self.scaled[t + 1][j] / self.scale[t + 1]);
            let rows = table(t + 1);
            for i in 0..STATES {
                let row = &rows[i * STATES..][..STATES];
                let p = self.ahead[t][i];
                let mut sum = 0.0;
                for j in 0..STATES {
                    let w = row[j] * into[j];
                    sum += w;
                    sums[i * STATES + j] += p * w;
                }
                back[i] = sum;
                seen[t][i] = p * sum;
            }
            // Adding in short stretches keeps single precision exact enough.
            if t == 0 || t % 256 == 0 || block(t) != block(t + 1) {
                let at = block(t + 1) * STATES * STATES;
                moves[at..at + STATES * STATES].iter_mut().zip(&sums).for_each(|(a, b)| *a += *b as f64);
                sums = [0.0; STATES * STATES];
            }
        }
        total
    }
}

/// Sampling side of a chain.
pub struct Walk {
    start: Alias,
    next: Alias,
    blocks: usize,
}

impl Walk {
    pub fn new(chain: &Chain, blocks: usize) -> Self {
        Walk { start: Alias::new(&chain.start, STATES), next: Alias::new(&chain.next, STATES), blocks }
    }
    #[inline]
    pub fn start(&self, class: usize, rng: &mut Rng) -> usize {
        self.start.sample(class, rng)
    }
    #[inline]
    pub fn next(&self, class: usize, block: usize, state: usize, rng: &mut Rng) -> usize {
        self.next.sample((class * self.blocks + block) * STATES + state, rng)
    }
}

/// Class weights from log likelihoods.
pub fn weigh(logs: &mut [f64]) -> f64 {
    let top = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    logs.iter_mut().for_each(|x| *x = (*x - top).exp());
    let sum: f64 = logs.iter().sum();
    logs.iter_mut().for_each(|x| *x /= sum);
    top + sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every path summed by hand must agree with the recursion.
    #[test]
    fn posterior_matches_enumeration() {
        let mut rng = Rng::new(4, 0);
        let mut chain = Chain { start: (0..STATES).map(|_| rng.unit() as f32).collect(), next: (0..2 * STATES * STATES).map(|_| rng.unit() as f32).collect() };
        normalise(&mut chain.start);
        chain.next.chunks_mut(STATES).for_each(normalise);
        let logs: Vec<Row> = (0..3).map(|_| std::array::from_fn(|_| -3.0 * rng.unit() as f32)).collect();
        let block = |t: usize| (t > 1) as usize;
        let (mut total, mut middle, mut move01) = (0.0, [0f64; STATES], 0.0);
        for a in 0..STATES { for b in 0..STATES { for c in 0..STATES {
            let p = (chain.start[a] * chain.next[a * STATES + b] * chain.next[(STATES + b) * STATES + c]) as f64
                * ((logs[0][a] + logs[1][b] + logs[2][c]) as f64).exp();
            total += p;
            middle[b] += p;
            if (b, c) == (0, 1) { move01 += p }
        }}}
        let (mut w, mut seen, mut moves) = (Work::default(), Vec::new(), vec![0.0; 2 * STATES * STATES]);
        w.emissions(&logs);
        let got = w.posterior(&chain, 0, 2, block, &mut seen, &mut moves);
        assert!((got - f64::ln(total)).abs() < 1e-5);
        for k in 0..STATES { assert!((seen[1][k] as f64 - middle[k] / total).abs() < 1e-5) }
        assert!((moves[STATES * STATES + 1] - move01 / total).abs() < 1e-5);
        assert!((moves.iter().sum::<f64>() - 2.0).abs() < 1e-4);
    }
}
