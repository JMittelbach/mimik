use crate::Result;
use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

pub struct Contig {
    pub name: String,
    pub seq: Vec<u8>,
}

/// Plain or gzip FASTA, upper case, everything except ACGT stored as N.
pub fn read(path: &Path) -> Result<Vec<Contig>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut magic = [0; 2];
    let n = file.read(&mut magic)?;
    let file = std::io::Cursor::new(magic[..n].to_vec()).chain(file);
    let mut input: Box<dyn BufRead> = if magic == [0x1f, 0x8b] {
        Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(file)))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, file))
    };
    let mut contigs: Vec<Contig> = Vec::new();
    let mut line = Vec::new();
    while { line.clear(); input.read_until(b'\n', &mut line)? > 0 } {
        while line.last().is_some_and(|b| b.is_ascii_whitespace()) {
            line.pop();
        }
        if line.first() == Some(&b'>') {
            let name = String::from_utf8_lossy(&line[1..]).split_whitespace().next().unwrap_or("").to_string();
            if name.is_empty() || contigs.iter().any(|c| c.name == name) {
                return Err(format!("{}: empty or repeated sequence name '{name}'.", path.display()).into());
            }
            // Growing leaves up to as much room again unused.
            if let Some(c) = contigs.last_mut() { c.seq.shrink_to_fit() }
            contigs.push(Contig { name, seq: Vec::new() });
        } else if let Some(c) = contigs.last_mut() {
            c.seq.extend(line.iter().map(|b| match b.to_ascii_uppercase() {
                b @ (b'A' | b'C' | b'G' | b'T') => b,
                _ => b'N',
            }));
        } else if !line.is_empty() {
            return Err(format!("{} is not FASTA. It must start with '>'.", path.display()).into());
        }
    }
    if contigs.iter().all(|c| c.seq.is_empty()) {
        return Err(format!("{} contains no sequence.", path.display()).into());
    }
    if let Some(c) = contigs.last_mut() { c.seq.shrink_to_fit() }
    Ok(contigs)
}

/// A0 C1 G2 T3, anything else 4.
#[inline]
pub fn code(b: u8) -> usize {
    const CODES: [u8; 256] = {
        let mut x = [4; 256];
        let mut i = 0;
        while i < 4 { x[b"ACGT"[i] as usize] = i as u8; i += 1 }
        x
    };
    CODES[b as usize] as usize
}

#[inline]
pub fn complement(b: u8) -> u8 {
    match b { b'A' => b'T', b'C' => b'G', b'G' => b'C', b'T' => b'A', _ => b'N' }
}

/// Whether known variants are masked, as short stretches of N at least every 50,000 bases. Whatever else differs from
/// such a reference is an error, even when it recurs in many reads.
pub fn masks_variants(reference: &[Contig]) -> bool {
    let (mut short, mut known) = (0, 0);
    for c in reference {
        let mut n = 0;
        for &b in &c.seq {
            if b == b'N' { n += 1; continue }
            short += (1..=50).contains(&n) as usize;
            n = 0;
            known += 1;
        }
    }
    short >= 100 && short * 50_000 >= known
}

/// Length of the homopolymer containing each base.
pub fn runs(seq: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut i = 0;
    while i < seq.len() {
        let n = seq[i..].iter().take_while(|&&b| b == seq[i]).count();
        out.resize(i + n, n.min(255) as u8);
        i += n;
    }
}

pub fn gc_percent(seq: &[u8]) -> Option<usize> {
    let (mut gc, mut n) = (0, 0);
    for &b in seq {
        gc += (b == b'G' || b == b'C') as usize;
        n += (b != b'N') as usize;
    }
    (n * 2 > seq.len()).then(|| (gc * 100 + n / 2) / n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_variants_are_recognised() {
        let genome = |gap: usize, every: usize| {
            let seq = (0..200).flat_map(|_| [vec![b'A'; every], vec![b'N'; gap]].concat()).collect();
            vec![Contig { name: "x".into(), seq }]
        };
        assert!(masks_variants(&genome(11, 1000)));
        assert!(!masks_variants(&genome(1000, 1000))); // gaps in the assembly
        assert!(!masks_variants(&genome(11, 60_000)));
        assert!(!masks_variants(&genome(0, 1000)));
    }
}
