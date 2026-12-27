//! Wrong bases that a molecule holds before it is read, from damage or copying. Both mates show them where they overlap,
//! with the qualities of right bases. Errors of the machine are not shared.

use crate::fasta::{code, complement};
use crate::rng::Rng;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Fewest shared errors that tell how frequent they are.
const LEAST: usize = 10;
/// Bases next to the ends of alignments that are not trusted.
const EDGE: usize = 5;

/// One mate as the other one needs it: aligned reference bases and wrong bases by place.
pub struct Half { pub from: usize, pub to: usize, pub wrong: Vec<(usize, u8)> }

/// Errors that both mates of a fragment show.
#[derive(Default)]
pub struct Shared { seen: Vec<(usize, usize, u8, u8)>, bases: [f64; 4] }

impl Shared {
    /// Compares two mates on a contig. `reference` gives known bases only.
    pub fn compare(&mut self, contig: usize, a: &Half, b: &Half, reference: impl Fn(usize) -> Option<usize>) {
        let inside = a.from.max(b.from) + EDGE..a.to.min(b.to).saturating_sub(EDGE);
        for p in inside.clone() { if let Some(x) = reference(p) { self.bases[x] += 1.0 } }
        for &(p, called) in a.wrong.iter().filter(|x| inside.contains(&x.0) && b.wrong.contains(x)) {
            if let Some(x) = reference(p) { if code(called) < 4 { self.seen.push((contig, p, x as u8, code(called) as u8)) } }
        }
    }

    /// Chance of every base to stand as another one in the molecule, [base][other]. Empty when too little was seen.
    pub fn learn(mut self) -> Vec<f32> {
        // What several fragments show belongs to the sample.
        let mut fragments: HashMap<(usize, usize, u8), usize> = HashMap::new();
        for x in &self.seen { *fragments.entry((x.0, x.1, x.3)).or_default() += 1 }
        let several: HashSet<_> = fragments.into_iter().filter(|x| x.1 > 1).map(|x| x.0).collect();
        self.seen.retain(|x| !several.contains(&(x.0, x.1, x.3)));
        if self.seen.len() < LEAST { return Vec::new() }
        // Either strand is read as often as the other, so a change and its complement are one.
        let (mut n, mut of) = ([[0f64; 4]; 4], [0f64; 4]);
        for x in &self.seen { for (a, b) in [(x.2, x.3), (3 - x.2, 3 - x.3)] { n[a as usize][b as usize] += 1.0 } }
        for i in 0..4 { of[i] = self.bases[i] + self.bases[3 - i] }
        let usual = 2.0 * self.seen.len() as f64 / (3.0 * of.iter().sum::<f64>());
        // Rare changes lean on the mean of all.
        (0..16).map(|i| if i / 4 == i % 4 { 0.0 } else { ((n[i / 4][i % 4] + 5.0) / (of[i / 4] + 5.0 / usual)) as f32 }).collect()
    }
}

pub fn check(flaws: &[f32]) -> bool {
    flaws.is_empty() || flaws.len() == 16 && flaws.iter().all(|x| (0.0..0.01).contains(x))
}

/// The molecule with its flaws, and those as place and true base. Most molecules have none, and models without flaws spend no
/// random number.
pub fn molecule<'a>(source: &'a [u8], flaws: &[f32], rng: &mut Rng, list: &mut Vec<(usize, u8)>) -> Cow<'a, [u8]> {
    list.clear();
    let mut out = Cow::Borrowed(source);
    let most = flaws.chunks(4).map(|x| x.iter().sum::<f32>()).fold(0.0, f32::max) as f64;
    if most <= 0.0 { return out }
    let mut at = 0;
    loop {
        at += (-(1.0 - rng.unit()).ln() / most) as usize;
        if at >= source.len() { return out }
        let b = code(source[at]);
        if b < 4 {
            let mut left = rng.unit() * most;
            if let Some(new) = (0..4).find(|&i| { left -= flaws[b * 4 + i] as f64; left < 0.0 }) {
                list.push((at, source[at]));
                out.to_mut()[at] = b"ACGT"[new];
            }
        }
        at += 1;
    }
}

/// Class of a read by the errors of the machine alone. Classes were learned from all errors, and a read holds `flaws` that the
/// machine did not make. `share` gives the reads of its level with no and with one error, `flawed` all reads with a flaw.
pub fn rest(class: usize, flaws: usize, share: [f32; 2], flawed: f64, rng: &mut Rng) -> usize {
    match class {
        1 | 2 if flaws > 0 => class.saturating_sub(flaws),
        // A flaw in a read of class 0 makes it one with an error, for which another such read has to go.
        1 if rng.unit() * share[1] as f64 * (1.0 - flawed) < flawed * share[0] as f64 => 0,
        _ => class,
    }
}

/// Flaws as a read of either strand meets them, by place from its first base.
pub fn along(list: &[(usize, u8)], size: usize, plus: bool) -> Vec<(usize, u8)> {
    list.iter().map(|&(p, b)| if plus { (p, b) } else { (size - 1 - p, complement(b)) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flaws_are_learned_back() {
        let mut rng = Rng::new(1, 0);
        let genome: Vec<u8> = (0..2_000_000).map(|_| b"ACGT"[rng.below(4)]).collect();
        // Oxidised G is read as T, on the other strand C as A.
        let mut flaws = vec![1e-5f32; 16];
        for i in 0..4 { flaws[i * 5] = 0.0 }
        (flaws[4], flaws[11]) = (1e-3, 1e-3);
        let (mut shared, mut list) = (Shared::default(), Vec::new());
        for i in 0..20_000 {
            let from = rng.below(genome.len() - 200);
            let m = molecule(&genome[from..from + 200], &flaws, &mut rng, &mut list);
            assert!(list.iter().all(|&(p, b)| genome[from + p] == b && m[p] != b));
            let mut half = || {
                let mut wrong: Vec<(usize, u8)> = list.iter().map(|&(p, _)| (from + p, m[p])).collect();
                // The machine errs on its own, and a variant at one place is in every molecule.
                wrong.push((from + rng.below(200), b'A'));
                if (from..from + 200).contains(&1_000_000) { wrong.push((1_000_000, if genome[1_000_000] == b'T' { b'G' } else { b'T' })) }
                Half { from, to: from + 200, wrong }
            };
            let (a, b) = (half(), half());
            shared.compare(0, &a, &b, |p| Some(code(genome[p])));
            assert!(i > 0 || shared.bases.iter().sum::<f64>() == 190.0);
        }
        let found = shared.learn();
        assert!(check(&found) && (found[4] / 1e-3 - 1.0).abs() < 0.15 && found[4] == found[11] && found[1] < 1e-4 && found[0] == 0.0, "{found:?}");
        assert!(Shared::default().learn().is_empty());
    }

    #[test]
    fn as_many_reads_have_one_error_as_were_seen() {
        let mut rng = Rng::new(6, 0);
        let (one, flawed) = (0.08, 0.03);
        let mut n = [0usize; 3];
        for _ in 0..200_000 {
            let class = if rng.unit() < one { 1 } else { 0 };
            let flaws = (rng.unit() < flawed) as usize;
            n[rest(class, flaws, [1.0 - one as f32, one as f32], flawed, &mut rng) + flaws] += 1;
        }
        assert!((n[1] as f64 / 200_000.0 - one).abs() < 0.002 && n[2] == 0, "{n:?}");
        assert_eq!((rest(2, 1, [0.9, 0.1], 0.1, &mut rng), rest(5, 1, [0.9, 0.1], 0.1, &mut rng), rest(0, 1, [0.9, 0.1], 0.1, &mut rng)), (1, 5, 0));
    }

    #[test]
    fn both_strands_meet_a_flaw_at_the_same_base() {
        assert_eq!(along(&[(1, b'C')], 10, true), [(1, b'C')]);
        assert_eq!(along(&[(1, b'C')], 10, false), [(8, b'G')]);
        let (mut a, mut b, mut list) = (Rng::new(3, 0), Rng::new(3, 0), vec![(3, b'A')]);
        assert!(matches!(molecule(b"ACGT", &[], &mut a, &mut list), Cow::Borrowed(_)) && list.is_empty());
        assert_eq!(a.next(), b.next());
    }
}
