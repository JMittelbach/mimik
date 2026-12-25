//! Aligns a written read with its template. Neighbouring errors often have a simpler explanation than the true one,
//! so an aligner reports fewer than were written. Training data come from an aligner, and so must what is compared.

use noodles::sam::alignment::record::cigar::op::Kind;

/// Scores minimap2 uses for noisy long reads. A gap of n bases costs OPEN + n * EXTEND.
const MATCH: i32 = 2;
const MISMATCH: i32 = -4;
const OPEN: i32 = 4;
const EXTEND: i32 = 2;
/// Bases searched on either side of the true path.
const BAND: usize = 24;
const NEVER: i32 = i32::MIN / 2;

/// End-to-end alignment near the true path. `path` holds the read position of every template base and the read length.
pub fn align(template: &[u8], read: &[u8], path: &[usize]) -> Vec<(Kind, usize)> {
    let rows = template.len() + 1;
    let window = |i: usize| (path[i.saturating_sub(1)].saturating_sub(BAND), (path[(i + 1).min(rows - 1)] + BAND).min(read.len()));
    // Bits of `from`: 1 and 2 say that the best path ends in a deletion or insertion, 4 and 8 that such a gap goes on.
    let (mut from, mut starts) = (Vec::new(), Vec::with_capacity(rows));
    let (mut best, mut gap): (Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new());
    let (mut above, mut above_gap): (Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new());
    let mut before = 0;
    for i in 0..rows {
        let (low, high) = window(i);
        starts.push((from.len(), low));
        best.clear();
        gap.clear();
        let mut insertion = NEVER;
        for j in low..=high {
            let up = |v: &[i32], j: usize| if j >= before { v.get(j - before).copied().unwrap_or(NEVER) } else { NEVER };
            let mut bits = 0;
            let (open, go) = (up(&above, j) - OPEN - EXTEND, up(&above_gap, j) - EXTEND);
            let deletion = open.max(go);
            if go > open { bits |= 4 }
            if j > low {
                let (open, go) = (best[j - low - 1] - OPEN - EXTEND, insertion - EXTEND);
                insertion = open.max(go);
                if go > open { bits |= 8 }
            }
            let mut top = if i == 0 && j == 0 { 0 } else if i > 0 && j > 0 {
                up(&above, j - 1) + if template[i - 1] == read[j - 1] { MATCH } else { MISMATCH }
            } else { NEVER };
            if deletion > top { top = deletion; bits |= 1 }
            if insertion > top { top = insertion; bits = (bits & !1) | 2 }
            best.push(top);
            gap.push(deletion);
            from.push(bits);
        }
        std::mem::swap(&mut best, &mut above);
        std::mem::swap(&mut gap, &mut above_gap);
        before = low;
    }
    let (mut i, mut j, mut gap) = (rows - 1, read.len(), 0);
    let mut ops: Vec<(Kind, usize)> = Vec::new();
    while i > 0 || j > 0 {
        let (row, low) = starts[i];
        let bits: u8 = from[row + j - low];
        if gap == 0 { gap = bits & 3 }
        let kind = match gap {
            1 => { i -= 1; if bits & 4 == 0 { gap = 0 } Kind::Deletion }
            2 => { j -= 1; if bits & 8 == 0 { gap = 0 } Kind::Insertion }
            _ => { i -= 1; j -= 1; Kind::Match }
        };
        match ops.last_mut() {
            Some(last) if last.0 == kind => last.1 += 1,
            _ => ops.push((kind, 1)),
        }
    }
    ops.reverse();
    ops
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Best score over all alignments, without a band or traceback.
    fn score(a: &[u8], b: &[u8]) -> i32 {
        let gap = |n: usize| if n == 0 { 0 } else { -OPEN - EXTEND * n as i32 };
        let mut h = vec![vec![NEVER; b.len() + 1]; a.len() + 1];
        for i in 0..=a.len() {
            for j in 0..=b.len() {
                let mut top = if i + j == 0 { 0 } else { NEVER };
                if i > 0 && j > 0 { top = h[i - 1][j - 1] + if a[i - 1] == b[j - 1] { MATCH } else { MISMATCH } }
                for k in 1..=i { top = top.max(h[i - k][j] + gap(k)) }
                for k in 1..=j { top = top.max(h[i][j - k] + gap(k)) }
                h[i][j] = top;
            }
        }
        h[a.len()][b.len()]
    }

    #[test]
    fn finds_the_best_alignment() {
        let mut rng = Rng::new(3, 0);
        for _ in 0..200 {
            let template: Vec<u8> = (0..30).map(|_| b"ACGT"[rng.below(4)]).collect();
            let (mut read, mut path) = (Vec::new(), Vec::new());
            for &b in &template {
                path.push(read.len());
                match rng.below(8) {
                    0 => {}
                    1 => read.extend([b, b"ACGT"[rng.below(4)]]),
                    2 => read.push(b"ACGT"[rng.below(4)]),
                    _ => read.push(b),
                }
            }
            path.push(read.len());
            let ops = align(&template, &read, &path);
            let (mut i, mut j, mut total) = (0, 0, 0);
            for (kind, n) in ops {
                match kind {
                    Kind::Match => for _ in 0..n {
                        total += if template[i] == read[j] { MATCH } else { MISMATCH };
                        i += 1;
                        j += 1;
                    },
                    Kind::Deletion => { i += n; total -= OPEN + EXTEND * n as i32 }
                    _ => { j += n; total -= OPEN + EXTEND * n as i32 }
                }
            }
            assert_eq!((i, j), (template.len(), read.len()));
            assert_eq!(total, score(&template, &read));
        }
    }

    #[test]
    fn follows_long_gaps() {
        let mut rng = Rng::new(4, 0);
        let a: Vec<u8> = (0..900).map(|_| b"ACGT"[rng.below(4)]).collect();
        let short = [&a[..300], &a[600..]].concat();
        let lost: Vec<usize> = (0..=900).map(|i| if i < 300 { i } else { i.max(600) - 300 }).collect();
        let gained: Vec<usize> = (0..=600).map(|i| if i <= 300 { i } else { i + 300 }).collect();
        let sizes = |ops: Vec<(Kind, usize)>| ops.iter().filter(|x| x.0 != Kind::Match).map(|x| (x.0, x.1)).collect::<Vec<_>>();
        assert_eq!(sizes(align(&a, &short, &lost)), [(Kind::Deletion, 300)]);
        assert_eq!(sizes(align(&short, &a, &gained)), [(Kind::Insertion, 300)]);
    }
}
