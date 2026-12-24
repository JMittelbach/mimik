use crate::fasta::{code, complement, gc_percent, runs, Contig};
use super::{extend, low_suffix, quality_group, rows, span, tail_group, Illumina, ADAPTER, BIN, LEVELS, NONE, RATIOS, RUN};
use crate::engine::{self, compress, genome, Block, Genome, Out, Totals};
use crate::net::{draw, State};
use crate::rng::{Alias, Rng};
use crate::Result;
use std::io::Write;

/// Pairs per independently seeded block.
const BLOCK: u64 = 4096;
const BASES: [u8; 4] = *b"ACGT";

/// Sampling tables derived from a model.
struct Tables {
    insert: Vec<f64>,
    gc: Vec<f32>,
    /// Level of read one by fragment length group, then of read two given both.
    one: Alias,
    two: Alias,
    called: Alias,
    ins_size: Alias,
    del_size: Alias,
    tail_ratio: Alias,
    tail_sub: Vec<u32>,
    no_call: Vec<u32>,
    ins: Vec<u32>,
    del: Vec<u32>,
}

fn threshold(p: &[f32]) -> Vec<u32> {
    p.iter().map(|&x| (x as f64 * u32::MAX as f64) as u32).collect()
}

pub struct Job<'a> {
    pub model: &'a Illumina,
    /// One entry per haplotype.
    pub haplotypes: &'a [Vec<Contig>],
    pub coverage: f64,
    pub length: usize,
    pub seed: u64,
}

#[derive(Default)]
struct Work {
    frag: Vec<u8>,
    flip: Vec<u8>,
    run: Vec<u8>,
    ahead: Vec<u8>,
    seq: Vec<u8>,
    qual: Vec<u8>,
}

fn pairs(haplotypes: &[Vec<Contig>], coverage: f64, length: usize) -> u64 {
    (coverage * genome(haplotypes) / (2 * length) as f64).round().max(1.0) as u64
}

pub fn run(job: &Job, out: &mut [Out], progress: impl FnMut(f64)) -> Result<Totals> {
    let m = job.model;
    let mut insert = Vec::with_capacity(m.insert.len());
    m.insert.iter().for_each(|&x| insert.push(insert.last().unwrap_or(&0.0) + x as f64));
    let top = m.gc.iter().cloned().fold(0.0, f32::max);
    let tables = Tables {
        insert,
        gc: m.gc.iter().map(|x| x / top).collect(),
        one: Alias::new(&m.level.chunks(LEVELS).map(|x| x.iter().sum()).collect::<Vec<f32>>(), LEVELS),
        two: Alias::new(&m.level, LEVELS),
        called: Alias::new(&m.called, 4),
        ins_size: Alias::new(&m.ins_size, m.ins_size.len()),
        del_size: Alias::new(&m.del_size, m.del_size.len()),
        tail_ratio: Alias::new(&m.tail_ratio, RATIOS),
        tail_sub: threshold(&m.tail_sub),
        no_call: threshold(&m.no_call),
        ins: threshold(&m.ins),
        del: threshold(&m.del),
    };
    // Half the bases must be known, or placing a fragment would mostly fail.
    let places = Genome::new(job.haplotypes, job.length)?;
    let total = pairs(job.haplotypes, job.coverage, job.length);
    engine::run(total.div_ceil(BLOCK), job.seed, out, progress, |b, rng| {
        let first = b * BLOCK;
        block(job, &tables, &places, first, BLOCK.min(total - first), rng)
    })
}

fn block(job: &Job, t: &Tables, places: &Genome, first: u64, n: u64, rng: &mut Rng) -> Block {
    let mut text = [Vec::new(), Vec::new()];
    let mut totals = Totals::default();
    let mut w = Work::default();
    for id in first..first + n {
        let (place, start, size) = fragment(job, t, places, rng)?;
        let source = &place.contig.seq[start..start + size];
        w.frag.clear();
        w.frag.extend_from_slice(source);
        w.flip.clear();
        w.flip.extend(source.iter().rev().map(|&b| complement(b)));
        // Either strand can carry read one.
        let forward = rng.next() >> 63 == 0;
        let one = t.one.sample(span(size), rng);
        let levels = [one, t.two.sample(span(size) * LEVELS + one, rng)];
        for mate in 0..2 {
            let plus = forward == (mate == 0);
            let template = if plus { &w.frag } else { &w.flip };
            let level = levels[mate];
            let (used, right, aligned, genomic) =
                sequence(job.model, t, mate, level, job.length, template, &mut w.run, &mut w.ahead, &mut w.seq, &mut w.qual, rng);
            let (a, b) = if plus { (start, start + used) } else { (start + size - used, start + size) };
            let o = &mut text[mate];
            write!(o, "@read_{} hap={} ref={}:{}-{} strand={}\n", id + 1, place.hap, place.contig.name, a + 1, b,
                if plus { '+' } else { '-' }).unwrap();
            o.extend_from_slice(&w.seq);
            o.extend_from_slice(b"\n+\n");
            o.extend_from_slice(&w.qual);
            o.push(b'\n');
            totals.reads += 1;
            totals.genomic += genomic as u64;
            totals.identity += right as f64 / aligned as f64;
            totals.scored += 1;
        }
    }
    Ok((text.map(compress).into(), totals))
}

fn fragment<'a>(job: &Job, t: &Tables, places: &'a Genome<'a>, rng: &mut Rng) -> std::result::Result<(&'a engine::Place<'a>, usize, usize), String> {
    for _ in 0..100_000 {
        let place = places.pick(rng);
        let len = place.contig.seq.len();
        let x = rng.unit() * t.insert[t.insert.len() - 1];
        let size = t.insert.partition_point(|&v| v <= x);
        if size > len || size == 0 {
            // A short contig cannot supply this fragment. Use it whole, as a sheared small molecule.
            if len < 2 * job.length && !place.contig.seq.contains(&b'N') {
                return Ok((place, 0, len));
            }
            continue;
        }
        let start = rng.below(len - size + 1);
        let seq = &place.contig.seq[start..start + size];
        if seq.contains(&b'N') {
            continue;
        }
        if rng.unit() < t.gc[gc_percent(seq).unwrap_or(50)] as f64 {
            return Ok((place, start, size));
        }
    }
    Err("Could not place a fragment. The reference may be too fragmented or contain too many unknown bases.".into())
}

/// Writes one read. Returns template bases consumed, matching bases, aligned columns and genomic read bases.
#[allow(clippy::too_many_arguments)]
fn sequence(m: &Illumina, t: &Tables, mate: usize, level: usize, length: usize, template: &[u8], run: &mut Vec<u8>, ahead: &mut Vec<u8>,
            seq: &mut Vec<u8>, qual: &mut Vec<u8>, rng: &mut Rng) -> (usize, usize, usize, usize) {
    let (k, bins) = (m.alphabet.len(), m.bins());
    runs(&template[..template.len().min(length + 100)], run);
    seq.clear();
    qual.clear();
    let (mut at, mut last, mut prev) = (0, [k; 2], 0);
    let (mut right, mut aligned, mut genomic, mut extra) = (0, 0, 0, 0);
    let group = mate * LEVELS + level;
    ahead.clear();
    ahead.extend_from_slice(&template[..template.len().min(length + 3)]);
    extend(ahead, mate, length);
    // Qualities come first, because a poor end decides whether the read collapses there.
    let (mut state, mut weights) = (State::default(), [0f32; 94]);
    for cycle in 0..length {
        let rows = rows(ahead, cycle, mate, level, last, m.lengths[0], k);
        m.net.tick(&rows, &mut state);
        m.net.quality(NONE, &state, &mut weights[..k]);
        last = [draw(&weights[..k], rng), last[0]];
        qual.push(last[0] as u8);
    }
    let suffix = low_suffix(qual.iter().map(|&q| m.alphabet[q as usize]));
    let factor = rng.gamma(m.spread as f64);
    let mut intact = length;
    if rng.unit() < m.tail[tail_group(suffix)] as f64 {
        let ratio = (t.tail_ratio.sample(0, rng) as f64 + rng.unit()) / 10.0;
        intact = length.saturating_sub((ratio * suffix as f64).ceil() as usize);
    }
    for cycle in 0..length {
        let q = qual[cycle] as usize;
        let phred = m.alphabet[q];
        qual[cycle] = phred + 33;
        let u = rng.next();
        let (chance, event) = (u as u32, (u >> 32) as u32);
        if at < run.len() && extra == 0 {
            let r = (run[at] as usize).min(RUN - 1);
            if cycle > 0 && event < t.ins[r] {
                extra = t.ins_size.sample(0, rng) + 1;
            } else if cycle > 0 && event > u32::MAX - t.del[r] {
                let gap = (t.del_size.sample(0, rng) + 1).min(run.len() - at);
                at += gap;
                aligned += gap;
            }
        }
        let base = if extra > 0 {
            extra -= 1;
            aligned += 1;
            genomic += 1;
            // Inside a homopolymer the extra base repeats it.
            if run[at.min(run.len() - 1)] >= 4 { template[at.min(run.len() - 1)] } else { BASES[rng.below(4)] }
        } else if at < run.len() {
            let truth = template[at];
            let cur = code(truth);
            let before = if at > 0 { code(template[at - 1]) } else { prev };
            prev = cur;
            at += 1;
            aligned += 1;
            genomic += 1;
            let rate = m.sub[(group * k + q) * 16 + before * 4 + cur] as f64
                * m.cycle[quality_group(phred) * bins + cycle / BIN] as f64 * factor;
            let mut limit = (rate.min(0.75) * u32::MAX as f64) as u32;
            if cycle >= intact {
                limit = limit.max(t.tail_sub[quality_group(phred)]);
            }
            if chance < limit {
                BASES[t.called.sample((quality_group(phred) * 4 + before) * 4 + cur, rng)]
            } else {
                right += 1;
                truth
            }
        } else {
            // Read-through into the adapter, then the dark cycles after it.
            *ADAPTER[mate].get(cycle.saturating_sub(genomic)).unwrap_or(&b'A')
        };
        let missing = t.no_call[q] > 0 && (rng.next() as u32) < t.no_call[q];
        seq.push(if missing { b'N' } else { base });
    }
    (at, right, aligned.max(1), genomic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_bases_do_not_add_depth() {
        let contig = |seq: &[u8]| Contig { name: "x".into(), seq: seq.to_vec() };
        let one = [vec![contig(&[b'A'; 1000]), contig(&[b'N'; 5000])]];
        assert_eq!(pairs(&one, 30.0, 100), 150);
        // Two haplotypes share the requested depth.
        let two = [vec![contig(&[b'A'; 1000])], vec![contig(&[b'A'; 3000])]];
        assert_eq!(pairs(&two, 30.0, 100), 300);
    }
}
