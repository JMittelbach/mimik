//! Repeats of short units, such as CACACACA. Every machine reads long ones worse, and what matters is their whole length, which no
//! window of a few neighbours shows.

/// Longest unit.
const UNIT: usize = 6;
/// Classes by total length in bases, for runs of one base and for longer units.
const RUNS: [usize; 5] = [5, 7, 9, 12, 16];
const LONG: [usize; 5] = [6, 9, 12, 18, 28];
/// Units of one, two, three, four and more bases, five lengths, and the start, the inside and the end of a repeat. The last kind
/// is no repeat.
pub const KINDS: usize = 5 * 5 * 3 + 1;
pub const NONE: u8 = KINDS as u8 - 1;

/// The kind of place that every base stands in, from the longest repeat around it. A repeat has at least three units, and a
/// run of one base at least five. `runs` tells whether those count.
pub fn mark(seq: &[u8], runs: bool, out: &mut Vec<u8>) {
    out.clear();
    out.resize(seq.len(), NONE);
    let mut longest = vec![0u32; seq.len()];
    for unit in if runs { 1 } else { 2 }..=UNIT {
        let edges = if unit == 1 { &RUNS } else { &LONG };
        let mut at = unit;
        while at < seq.len() {
            if seq[at] != seq[at - unit] || seq[at] == b'N' { at += 1; continue }
            let start = at - unit;
            while at < seq.len() && seq[at] == seq[at - unit] { at += 1 }
            let size = at - start;
            // A run of one base repeats units of every length.
            if size < edges[0].max(3 * unit) || unit > 1 && seq[start..start + unit].iter().all(|&b| b == seq[start]) { continue }
            let class = edges.iter().rposition(|&x| size >= x).unwrap_or(0);
            for i in 0..size {
                if longest[start + i] >= size as u32 { continue }
                longest[start + i] = size as u32;
                let place = if i < (2 * unit).max(4) { 0 } else if i + unit >= size { 2 } else { 1 };
                out[start + i] = (((unit - 1).min(4) * 5 + class) * 3 + place) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(seq: &[u8], runs: bool) -> Vec<u8> {
        let mut out = Vec::new();
        mark(seq, runs, &mut out);
        out
    }

    #[test]
    fn places_know_the_repeat_around_them() {
        // Five units of CA between other bases: the fifth of nine bases on is inside, the last unit is the end.
        let two = |class: usize, place: usize| (5 + class) as u8 * 3 + place as u8;
        assert_eq!(kinds(b"GGCACACACACATT", false), [&[NONE; 2][..], &[two(1, 0); 4], &[two(1, 1); 4], &[two(1, 2); 2], &[NONE; 2]].concat());
        // Two units are no repeat, and a run of one base counts where asked for only.
        assert_eq!(kinds(b"GGCACATT", false), [NONE; 8]);
        assert_eq!(kinds(b"CAAAAAAT", false), [NONE; 8]);
        assert_eq!(kinds(b"CAAAAAAT", true), [NONE, 0, 0, 0, 0, 1, 2, NONE]);
        assert_eq!(kinds(b"CAAAAT", true), [NONE; 6]);
        // Unknown bases repeat nothing.
        assert_eq!(kinds(&[b'N'; 30], true), [NONE; 30]);
        assert!(kinds(b"", true).is_empty() && kinds(b"A", true) == [NONE]);
    }

    #[test]
    fn the_longest_repeat_counts_and_every_kind_has_a_number() {
        // Four units of AAC hold runs of two, which are none. Units of six that are three units of two count as two.
        assert!(kinds(b"AACAACAACAAC", true).iter().all(|&k| (2 * 5 * 3..3 * 5 * 3).contains(&k)));
        assert!(kinds(&b"CA".repeat(20), true).iter().all(|&k| k as usize / 15 == 1));
        // A run of eight inside of units of nine bases wins.
        assert_eq!(kinds(b"TCAAAAAAAACAACAACT", true)[3] as usize / 15, 0);
        let long = [&b"A".repeat(30)[..], &b"ACGTAC".repeat(9)[..]].concat();
        assert!(kinds(&long, true).iter().all(|&k| k <= NONE));
    }
}
