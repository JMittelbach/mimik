//! export BAM REF TRUTH OUT: homopolymer steps and read bases in sequencing order.
use mimik::{bam, fasta, long::{walk, Role}};
use std::io::Write;
fn main() -> mimik::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let genome = fasta::read(a[2].as_ref())?;
    let truth = std::fs::read(&a[3])?;
    let mut offset = vec![0];
    for c in &genome { offset.push(offset.last().unwrap() + c.seq.len()) }
    // step: read u32, pos u32, len u16, change i16, base u8, sub u8 (0 none, 1+4*min(off,30)+base), foreign u8, clean u8, bases u16
    let mut steps_out = Vec::new();
    // base: qual u8, role u8, called u8, offset-in-step capped u8
    let mut bases_out = Vec::new();
    // read: contig u32, start u32, reverse u32, length u32, clip start u32, clip end u32, mapq u32, end u32
    let mut reads_out = Vec::new();
    let (mut steps, mut bases) = (Vec::new(), Vec::new());
    let mut id = 0u32;
    bam::scan(a[1].as_ref(), &genome, false, |_| (), |r| {
        let seq = &genome[r.contig].seq;
        walk(r, seq, &mut steps, &mut bases);
        if steps.len() < 20 || r.hard { return Ok(()) }
        let n = r.ops.len();
        let clip = |o: (noodles_kind::Kind, usize)| if o.0 == noodles_kind::Kind::SoftClip { o.1 } else { 0 };
        let (mut c1, mut c2) = (clip(r.ops[0]), clip(r.ops[n - 1]));
        if r.reverse { std::mem::swap(&mut c1, &mut c2) }
        let last = steps.last().unwrap();
        for v in [r.contig, r.start, r.reverse as usize, r.seq.len(), c1, c2, r.mapq as usize, last.start + last.len] {
            reads_out.extend((v as u32).to_le_bytes());
        }
        let mut count = vec![0u16; steps.len()];
        for b in &bases { count[b.1] += 1 }
        let flip = |b: u8| if r.reverse { fasta::complement(b) } else { b };
        let ends = steps.len() - 1;
        let order: Vec<usize> = if r.reverse { (0..steps.len()).rev().collect() } else { (0..steps.len()).collect() };
        for &j in &order {
            let s = &steps[j];
            let at = offset[r.contig] + s.start;
            let (lo, hi) = (at.saturating_sub(1), (at + s.len + 1).min(offset[r.contig + 1]));
            let clean = j > 0 && j < ends && truth[lo..hi].iter().all(|&t| t == 1);
            let sub = s.sub.map_or(0, |(p, b)| {
                let off = if r.reverse { s.start + s.len - 1 - p } else { p - s.start };
                1 + 4 * off.min(30) + fasta::code(flip(b)).min(3)
            });
            steps_out.extend(id.to_le_bytes());
            steps_out.extend((at as u32).to_le_bytes());
            steps_out.extend((s.len as u16).to_le_bytes());
            steps_out.extend(((s.gained as i64 - s.lost as i64).clamp(-300, 300) as i16).to_le_bytes());
            steps_out.extend([fasta::code(flip(s.base)) as u8, sub as u8, s.foreign.min(255) as u8, clean as u8]);
            steps_out.extend(count[j].to_le_bytes());
            steps_out.extend([0u8, 0]);
        }
        let m = bases.len();
        let (mut last_step, mut k) = (usize::MAX, 0u32);
        for x in 0..m {
            let (q, s, role) = bases[if r.reverse { m - 1 - x } else { x }];
            if s != last_step { k = 0; last_step = s }
            let role = match role { Role::Run => 0u8, Role::Slip | Role::Sub => 1, Role::Foreign => 2 };
            bases_out.extend([r.qual[q], role, fasta::code(flip(r.seq[q])) as u8, k.min(255) as u8]);
            k += 1;
        }
        id += 1;
        Ok(())
    })?;
    for (name, data) in [("steps", steps_out), ("bases", bases_out), ("reads", reads_out)] {
        std::fs::File::create(format!("{}.{name}", a[4]))?.write_all(&data)?;
    }
    eprintln!("{id} reads");
    Ok(())
}
mod noodles_kind { pub use noodles::sam::alignment::record::cigar::op::Kind; }
