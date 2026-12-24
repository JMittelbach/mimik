use crate::fasta::{code, complement, runs, Contig};
use crate::model::{low_suffix, quality_group, span, tail_group, Model, BIN, CLASSES, FORMAT, GROUPS, RATIOS, RUN, SHARES, SPANS, TAILS};
use crate::rng::Rng;
use crate::Result;
use noodles::bam;
use noodles::sam::alignment::record::cigar::op::Kind;
use std::collections::HashMap;
use std::path::Path;

const MAX_INSERT: usize = 3000;
const MIN_DEPTH: u16 = 10;
/// Reads kept to estimate variation between reads.
const SAMPLED: usize = 40_000;

/// One primary alignment. Sequence and quality keep the BAM's reference orientation.
#[derive(Default)]
struct Read {
    name: u64,
    contig: usize,
    start: usize,
    mapq: u8,
    reverse: bool,
    mate: usize,
    /// Faces its mate on the same sequence. The aligner's own proper flag rejects long fragments.
    inward: bool,
    template: i32,
    hard: bool,
    seq: Vec<u8>,
    qual: Vec<u8>,
    ops: Vec<(Kind, usize)>,
}

fn scan(path: &Path, reference: &[Contig], mut visit: impl FnMut(&Read)) -> Result<()> {
    let mut reader = bam::io::reader::Builder.build_from_path(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let header = reader.read_header()?;
    let mut ids = Vec::new();
    for (name, info) in header.reference_sequences() {
        let name = name.to_string();
        let id = reference.iter().position(|c| c.name == name);
        if let Some(i) = id {
            let (want, got) = (usize::from(info.length()), reference[i].seq.len());
            if want != got {
                return Err(format!("{name} has {want} bases in the BAM and {got} in the reference. Use the FASTA the reads were aligned to.").into());
            }
        }
        ids.push(id.ok_or(name));
    }
    let mut r = Read::default();
    for record in reader.records() {
        let record = record?;
        let flags = record.flags();
        if flags.is_secondary() || flags.is_supplementary() || flags.is_duplicate() || flags.is_qc_fail() || flags.is_unmapped() {
            continue;
        }
        if !flags.is_segmented() {
            return Err("The BAM contains single-end reads. This version trains on paired Illumina reads only.".into());
        }
        let (Some(id), Some(start)) = (record.reference_sequence_id(), record.alignment_start()) else { continue };
        r.contig = match &ids[id?] {
            Ok(i) => *i,
            Err(name) => return Err(format!("Reads align to {name}, which is missing from the reference.").into()),
        };
        r.start = usize::from(start?) - 1;
        // FNV-1a. Names only link mates and never reach the model.
        r.name = record.name().map_or(0, |n| {
            n.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
        });
        r.mapq = record.mapping_quality().map_or(0, |q| q.get());
        r.reverse = flags.is_reverse_complemented();
        r.mate = flags.is_last_segment() as usize;
        r.template = record.template_length();
        r.seq.clear();
        r.seq.extend(record.sequence().iter());
        r.qual.clear();
        r.qual.extend_from_slice(record.quality_scores().as_ref());
        let size = r.template.unsigned_abs() as usize;
        // Below one read length the mates overlap completely and the sign carries no orientation.
        r.inward = !flags.is_mate_unmapped()
            && r.reverse != flags.is_mate_reverse_complemented()
            && (1..=MAX_INSERT).contains(&size)
            && ((r.template > 0) != r.reverse || size <= r.seq.len());
        r.ops.clear();
        for op in record.cigar().iter() {
            let op = op?;
            r.ops.push((op.kind(), op.len()));
        }
        r.hard = r.ops.iter().any(|(k, _)| *k == Kind::HardClip);
        if r.qual.len() != r.seq.len() || r.seq.is_empty() {
            return Err("The BAM has reads without base qualities, which this model needs.".into());
        }
        visit(&r);
    }
    Ok(())
}

fn mean(q: &[u8]) -> f64 {
    q.iter().map(|&x| x as f64).sum::<f64>() / q.len() as f64
}

fn normalise(row: &mut [f32]) {
    let total: f32 = row.iter().sum();
    if total > 0.0 {
        row.iter_mut().for_each(|x| *x /= total);
    }
}

/// Eligible for learning errors.
fn reliable(r: &Read) -> bool {
    r.inward && r.mapq >= 30 && !r.hard
}

pub fn train(bam: &Path, reference: &[Contig]) -> Result<Model> {
    // Pass one finds read lengths, quality classes and sites that look like variants.
    let mut lengths: HashMap<usize, u64> = HashMap::new();
    let mut means = [vec![0u64; 100 * 64], vec![0u64; 100 * 64]];
    let mut used = [false; 94];
    let mut depth: Vec<Vec<u16>> = reference.iter().map(|_| Vec::new()).collect();
    let mut alt: Vec<Vec<u16>> = reference.iter().map(|_| Vec::new()).collect();
    let mut overrun = false;
    scan(bam, reference, |r| {
        if !r.hard {
            *lengths.entry(r.seq.len()).or_default() += 1;
            means[r.mate][(mean(&r.qual) * 64.0) as usize] += 1;
            r.qual.iter().for_each(|&q| used[q as usize] = true);
        }
        if !reliable(r) {
            return;
        }
        let seq = &reference[r.contig].seq;
        let (d, a) = (&mut depth[r.contig], &mut alt[r.contig]);
        if d.is_empty() {
            d.resize(seq.len() + 1, 0);
            a.resize(seq.len() + 1, 0);
        }
        let (mut p, mut i) = (r.start, 0);
        for &(kind, n) in &r.ops {
            if kind.consumes_reference() && p + n > seq.len() {
                overrun = true;
                return;
            }
            match kind {
                Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                    for j in 0..n {
                        d[p + j] = d[p + j].saturating_add(1);
                        if r.seq[i + j] != seq[p + j] && r.seq[i + j] != b'N' {
                            a[p + j] = a[p + j].saturating_add(1);
                        }
                    }
                }
                Kind::Insertion => a[p] = a[p].saturating_add(1),
                Kind::Deletion => a[p..p + n].iter_mut().for_each(|x| *x = x.saturating_add(1)),
                _ => {}
            }
            if kind.consumes_reference() { p += n }
            if kind.consumes_read() { i += n }
        }
    })?;
    if overrun {
        return Err("An alignment runs past the end of its reference sequence. The BAM is damaged.".into());
    }
    let total: u64 = lengths.values().sum();
    if total < 2000 {
        return Err(format!("Only {total} usable reads. Training needs at least 2,000.").into());
    }
    let mut supported: Vec<usize> = lengths.iter().filter(|(_, &n)| n * 100 >= total).map(|(&l, _)| l).collect();
    supported.sort_by(|a, b| b.cmp(a));
    if supported.is_empty() || supported[0] > 1000 || supported.last().unwrap() * 10 < supported[0] * 9 {
        return Err("Read lengths vary too much for untrimmed Illumina data. Train on reads that were not trimmed.".into());
    }
    let cycles = supported[0];

    let alphabet: Vec<u8> = (0..94).filter(|&q| used[q as usize]).collect();
    let k = alphabet.len();
    let mut index = [0usize; 94];
    alphabet.iter().enumerate().for_each(|(i, &q)| index[q as usize] = i);
    let cuts: Vec<Vec<usize>> = means.iter().map(|h| {
        let n: u64 = h.iter().sum();
        let mut seen = 0;
        let mut cuts = Vec::new();
        for (i, &c) in h.iter().enumerate() {
            seen += c;
            while cuts.len() < CLASSES - 1 && seen as f64 > n as f64 * SHARES[cuts.len()] {
                cuts.push(i);
            }
        }
        cuts
    }).collect();
    let class = |r: &Read| {
        let v = (mean(&r.qual) * 64.0) as usize;
        cuts[r.mate].iter().filter(|&&c| v > c).count()
    };

    // A repeated difference is more likely a variant or mapping artifact than independent errors.
    let excluded = |c: usize, p: usize| {
        let at = |p: usize| {
            let (d, a) = (depth[c][p], alt[c][p]);
            d < MIN_DEPTH || (a >= 3 && a as f64 >= 0.12 * d as f64)
        };
        at(p) || (p > 0 && at(p - 1)) || at((p + 1).min(depth[c].len() - 2))
    };

    let bins = cycles.div_ceil(BIN);
    let mut first = vec![0f32; 2 * CLASSES * k];
    let mut next = vec![0f32; 2 * CLASSES * bins * k * k];
    let (mut n_base, mut n_n) = (vec![0u64; k], vec![0u64; k]);
    let mut wrong = vec![0f64; 2 * CLASSES * k * 16 * bins];
    let mut seen = vec![0f64; 2 * CLASSES * k * 16 * bins];
    // Cells and errors of each read, kept compactly to fit variation between reads afterwards.
    let mut sampled: Vec<(Vec<u32>, u32)> = Vec::new();
    let mut called = vec![0f32; GROUPS * 64];
    let (mut ins, mut del, mut chance) = (vec![0f64; RUN], vec![0f64; RUN], vec![0f64; RUN]);
    let (mut ins_size, mut del_size) = (vec![0f32; 50], vec![0f32; 50]);
    let (mut tail, mut tail_seen, mut tail_ratio) = (vec![0f64; TAILS], vec![0f64; TAILS], vec![0f32; RATIOS]);
    let mut tail_errors = [[0f64; 2]; GROUPS];
    let mut insert = vec![0f32; MAX_INSERT + 1];
    let mut gc = vec![0f64; 101];
    let mut pair = vec![0f32; SPANS * CLASSES * CLASSES];
    let mut pooled = vec![0f32; CLASSES * CLASSES];
    let mut waiting: HashMap<u64, (usize, usize)> = HashMap::new();
    let mut run: Vec<Vec<u8>> = reference.iter().map(|_| Vec::new()).collect();
    let mut reads = 0u64;
    let (mut identity, mut informative) = (0.0, 0u64);
    scan(bam, reference, |r| {
        if r.hard || !supported.contains(&r.seq.len()) {
            return;
        }
        reads += 1;
        let (len, c) = (r.seq.len(), class(r));
        match waiting.remove(&r.name) {
            Some((mate, other)) if mate != r.mate => {
                let (a, b) = if mate == 0 { (other, c) } else { (c, other) };
                pooled[a * CLASSES + b] += 1.0;
                if r.inward {
                    let at = span(r.template.unsigned_abs() as usize);
                    pair[(at * CLASSES + a) * CLASSES + b] += 1.0;
                }
            }
            _ => { waiting.insert(r.name, (r.mate, c)); }
        }
        // Qualities in the order they were sequenced.
        let mut last = 0;
        for t in 0..len {
            let i = if r.reverse { len - 1 - t } else { t };
            let q = index[r.qual[i] as usize];
            if t == 0 {
                first[(r.mate * CLASSES + c) * k + q] += 1.0;
            } else {
                next[(((r.mate * CLASSES + c) * bins + t / BIN) * k + last) * k + q] += 1.0;
            }
            last = q;
            n_base[q] += 1;
            n_n[q] += (r.seq[i] == b'N') as u64;
        }
        if !reliable(r) {
            return;
        }
        let seq = &reference[r.contig].seq;
        if run[r.contig].is_empty() {
            runs(seq, &mut run[r.contig]);
        }
        let size = r.template.unsigned_abs() as usize;
        if r.template > 0 && size <= MAX_INSERT && r.start + size <= seq.len() {
            insert[size] += 1.0;
            if let Some(g) = gc_percent(&seq[r.start..r.start + size]) {
                gc[g] += 1.0;
            }
        }
        let suffix = if r.reverse { low_suffix(r.qual.iter().rev().copied()) } else { low_suffix(r.qual.iter().copied()) };
        tail_seen[tail_group(suffix)] += 1.0;
        if let Some(groups) = collapsed(r, seq) {
            tail[tail_group(suffix)] += 1.0;
            if suffix > 0 {
                let n: f64 = groups.iter().map(|g| g[1]).sum();
                tail_ratio[((n * 10.0 / suffix as f64) as usize).min(RATIOS - 1)] += 1.0;
            }
            for (a, b) in tail_errors.iter_mut().zip(groups) {
                a[0] += b[0];
                a[1] += b[1];
            }
        }
        let (mut p, mut i, mut good, mut bad) = (r.start, 0, 0u64, 0u64);
        let mut cells = Vec::new();
        let mut errors = 0;
        for &(kind, n) in &r.ops {
            match kind {
                Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => for j in 0..n {
                    let (at, b) = (p + j, r.seq[i + j]);
                    if at == 0 || at + 1 >= seq.len() || b == b'N' || excluded(r.contig, at) {
                        continue;
                    }
                    let (prev, cur, b) = if r.reverse {
                        (complement(seq[at + 1]), complement(seq[at]), complement(b))
                    } else {
                        (seq[at - 1], seq[at], b)
                    };
                    let (prev, cur, b) = (code(prev), code(cur), code(b));
                    if prev > 3 || cur > 3 || b > 3 {
                        continue;
                    }
                    let q = r.qual[i + j];
                    let t = if r.reverse { len - 1 - (i + j) } else { i + j };
                    let at_cell = (((r.mate * CLASSES + c) * k + index[q as usize]) * 16 + prev * 4 + cur) * bins + t / BIN;
                    if sampled.len() < SAMPLED {
                        cells.push(at_cell as u32);
                    }
                    seen[at_cell] += 1.0;
                    chance[(run[r.contig][at] as usize).min(RUN - 1)] += 1.0;
                    if b != cur {
                        wrong[at_cell] += 1.0;
                        called[((quality_group(q) * 4 + prev) * 4 + cur) * 4 + b] += 1.0;
                        errors += 1;
                        bad += 1;
                    } else {
                        good += 1;
                    }
                },
                Kind::Insertion | Kind::Deletion if p > 0 && p < seq.len() && n <= 50 => {
                    if !excluded(r.contig, p) && !excluded(r.contig, p - 1) {
                        let h = (run[r.contig][p] as usize).min(RUN - 1);
                        if kind == Kind::Insertion {
                            ins[h] += 1.0;
                            ins_size[n - 1] += 1.0;
                        } else {
                            del[h] += 1.0;
                            del_size[n - 1] += 1.0;
                        }
                        bad += n as u64;
                    }
                }
                _ => {}
            }
            if kind.consumes_reference() { p += n }
            if kind.consumes_read() { i += n }
        }
        if !cells.is_empty() {
            sampled.push((cells, errors));
        }
        if good + bad > 0 {
            identity += good as f64 / (good + bad) as f64;
            informative += 1;
        }
    })?;
    if seen.iter().sum::<f64>() < 1e6 {
        return Err(format!(
            "Too little sequence is covered at {MIN_DEPTH}x or more to separate errors from variants. Use a deeper BAM or region."
        ).into());
    }
    if insert.iter().sum::<f32>() < 1000.0 {
        return Err("Fewer than 1,000 pairs align facing each other. Fragment lengths cannot be learned.".into());
    }

    smooth_next(&mut next, bins, k);
    for row in first.chunks_mut(k) {
        normalise(row);
    }
    let (sub, cycle) = fit_substitutions(&wrong, &seen, &alphabet, bins);
    let spread = fit_spread(&sampled, |i| {
        sub[i / bins] as f64 * cycle[quality_group(alphabet[i / bins / 16 % k]) * bins + i % bins] as f64
    });
    // One pseudo-count for each alternative keeps rare calls possible without inventing a preference.
    for x in 0..GROUPS * 16 {
        for b in (0..4).filter(|&b| b != x % 4) {
            called[x * 4 + b] += 1.0;
        }
        normalise(&mut called[x * 4..x * 4 + 4]);
    }
    let gc = recovery(&gc, &insert, reference, &depth);
    // The extra count sits on the full suffix, the most common outcome.
    tail_ratio[10] += 1.0;
    normalise(&mut tail_ratio);
    // Longer suffixes are rarer. Two pseudo-counts carry over the risk of the previous length.
    let mut risk = 0.0;
    let tail: Vec<f32> = tail.iter().zip(&tail_seen).map(|(&x, &n)| {
        risk = (x + 2.0 * risk) / (n + 2.0);
        risk as f32
    }).collect();
    ins_size[0] += 1.0;
    del_size[0] += 1.0;
    let mut insert = insert;
    [&mut insert, &mut pooled, &mut ins_size, &mut del_size].into_iter().for_each(|t| normalise(t));
    // Rare fragment lengths fall back to the classes of all pairs.
    for row in pair.chunks_mut(CLASSES * CLASSES) {
        row.iter_mut().zip(&pooled).for_each(|(x, p)| *x += 50.0 * p);
        normalise(row);
    }
    if pooled.iter().sum::<f32>() == 0.0 {
        return Err("No complete read pairs were found in the BAM.".into());
    }
    Ok(Model {
        format: FORMAT,
        mimik: env!("CARGO_PKG_VERSION").into(),
        platform: "illumina".into(),
        reads,
        mean_identity: identity / informative.max(1) as f64,
        lengths: supported,
        insert,
        gc,
        class: pair,
        no_call: n_base.iter().zip(&n_n).map(|(&n, &x)| x as f32 / n.max(1) as f32).collect(),
        alphabet,
        first,
        next,
        sub,
        cycle,
        spread,
        called,
        tail,
        tail_ratio,
        tail_sub: tail_errors.iter().map(|[x, n]| (x / n.max(1.0)) as f32).collect(),
        ins: by_run(&ins, &chance),
        del: by_run(&del, &chance),
        ins_size,
        del_size,
    })
}

/// Errors and bases by quality group in a clipped read end that still resembles the reference.
/// High quality or near-random clips are adapters or structural variation instead.
fn collapsed(r: &Read, reference: &[u8]) -> Option<[[f64; 2]; GROUPS]> {
    let aligned: usize = r.ops.iter().filter(|(k, _)| k.consumes_reference()).map(|(_, n)| n).sum();
    let (kind, n) = if r.reverse { r.ops[0] } else { r.ops[r.ops.len() - 1] };
    if kind != Kind::SoftClip {
        return None;
    }
    let (i, p) = if r.reverse { (0, r.start.checked_sub(n)?) } else { (r.seq.len() - n, r.start + aligned) };
    let source = reference.get(p..p + n)?;
    if mean(&r.qual[i..i + n]) >= 20.0 {
        return None;
    }
    let mut groups = [[0.0; 2]; GROUPS];
    for (j, &want) in source.iter().enumerate() {
        let g = &mut groups[quality_group(r.qual[i + j])];
        g[0] += (r.seq[i + j] != want && r.seq[i + j] != b'N') as u8 as f64;
        g[1] += 1.0;
    }
    let wrong: f64 = groups.iter().map(|g| g[0]).sum();
    (n < 10 || wrong <= 0.65 * n as f64).then_some(groups)
}

pub fn gc_percent(seq: &[u8]) -> Option<usize> {
    let (mut gc, mut n) = (0, 0);
    for &b in seq {
        gc += (b == b'G' || b == b'C') as usize;
        n += (b != b'N') as usize;
    }
    (n * 2 > seq.len()).then(|| (gc * 100 + n / 2) / n)
}

/// Sparse rows borrow from the same transition pooled over classes, then over cycles.
fn smooth_next(next: &mut [f32], bins: usize, k: usize) {
    for mate in next.chunks_mut(CLASSES * bins * k * k) {
        let mut by_bin = vec![0f32; bins * k * k];
        let mut all = vec![0f32; k * k];
        for (i, &x) in mate.iter().enumerate() {
            by_bin[i % (bins * k * k)] += x;
            all[i % (k * k)] += x;
        }
        for (i, row) in all.chunks_mut(k).enumerate() {
            row[i] += 0.01; // a quality never followed by another stays put
            normalise(row);
        }
        for (i, row) in by_bin.chunks_mut(k).enumerate() {
            row.iter_mut().zip(&all[i % k * k..]).for_each(|(x, a)| *x += 5.0 * a);
            normalise(row);
        }
        for (i, row) in mate.chunks_mut(k).enumerate() {
            let pool = &by_bin[i % (bins * k) * k..];
            row.iter_mut().zip(pool).for_each(|(x, a)| *x += 20.0 * a);
            normalise(row);
        }
    }
}

/// Rate by quality, times effects of mate, read class, sequence context and cycle inside each quality group.
/// The product is fitted so that every margin reproduces its observed error count.
fn fit_substitutions(wrong: &[f64], seen: &[f64], alphabet: &[u8], bins: usize) -> (Vec<f32>, Vec<f32>) {
    let k = alphabet.len();
    let quality = |i: usize| i / bins / 16 % k;
    let group = |i: usize| quality_group(alphabet[quality(i)]);
    // Each key names the parameter a cell uses for one effect.
    let keys: [Box<dyn Fn(usize) -> usize>; 5] = [
        Box::new(quality),
        Box::new(|i| group(i) * 2 + i / bins / 16 / k / CLASSES),
        Box::new(|i| group(i) * CLASSES + i / bins / 16 / k % CLASSES),
        Box::new(|i| group(i) * 16 + i / bins % 16),
        Box::new(|i| group(i) * bins + i % bins),
    ];
    let width = [k, GROUPS * 2, GROUPS * CLASSES, GROUPS * 16, GROUPS * bins];
    let overall = wrong.iter().sum::<f64>() / seen.iter().sum::<f64>();
    let mut p = vec![overall; wrong.len()];
    let mut cycle = vec![1f64; GROUPS * bins];
    for _ in 0..30 {
        for (key, &width) in keys.iter().zip(&width) {
            let mut obs = vec![0f64; width];
            let mut fit = vec![0f64; width];
            for i in 0..p.len() {
                obs[key(i)] += wrong[i];
                fit[key(i)] += seen[i] * p[i];
            }
            let step: Vec<f64> = obs.iter().zip(&fit).map(|(o, f)| (o + 0.5) / (f + 0.5)).collect();
            for i in 0..p.len() {
                p[i] *= step[key(i)];
            }
            if width == cycle.len() {
                cycle.iter_mut().zip(&step).for_each(|(c, s)| *c *= s);
            }
        }
    }
    let sub = p.iter().step_by(bins).enumerate().map(|(j, x)| (x / cycle[group(j * bins) * bins]) as f32).collect();
    (sub, cycle.into_iter().map(|x| x as f32).collect())
}

/// Moment estimate from Var(errors) = E + E^2 / shape. Independent errors give a very large shape.
fn fit_spread(reads: &[(Vec<u32>, u32)], p: impl Fn(usize) -> f64) -> f32 {
    let (mut excess, mut square) = (0.0, 0.0);
    for (cells, errors) in reads {
        let (mut e, mut v) = (0.0, 0.0);
        for &i in cells {
            let x = p(i as usize).min(0.75);
            e += x;
            v += x * (1.0 - x);
        }
        excess += (*errors as f64 - e).powi(2) - v;
        square += e * e;
    }
    (square / excess.max(square * 1e-3)).clamp(0.05, 1000.0) as f32
}

/// Longer homopolymers borrow from shorter ones until they have about 20 events of their own.
fn by_run(events: &[f64], chance: &[f64]) -> Vec<f32> {
    let mut rate = events.iter().sum::<f64>() / chance.iter().sum::<f64>();
    let mut out = vec![0f32; events.len()];
    for i in 1..events.len() {
        if chance[i] > 0.0 {
            let prior = if rate > 0.0 { 20.0 / rate } else { 0.0 };
            rate = (events[i] + 20.0) / (chance[i] + prior).max(1.0);
            if prior == 0.0 { rate = events[i] / chance[i] }
        }
        out[i] = rate.min(0.5) as f32;
    }
    out[0] = out[1];
    out
}

/// Observed fragment GC relative to fragments placed evenly on the covered reference.
fn recovery(observed: &[f64], insert: &[f32], reference: &[Contig], depth: &[Vec<u16>]) -> Vec<f32> {
    let mut cum: Vec<f64> = Vec::new();
    insert.iter().for_each(|&x| cum.push(cum.last().unwrap_or(&0.0) + x as f64));
    // Restrict to the covered span, because a training BAM can hold one region of a genome.
    let spans: Vec<(usize, usize, usize)> = depth.iter().enumerate().filter_map(|(c, d)| {
        let a = d.iter().position(|&x| x > 0)?;
        let b = d.iter().rposition(|&x| x > 0)? + 1;
        Some((c, a, b))
    }).collect();
    let total: usize = spans.iter().map(|s| s.2 - s.1).sum();
    let mut expected = vec![0f64; 101];
    let mut rng = Rng::new(1, 0);
    for _ in 0..400_000 {
        let mut x = rng.below(total);
        let &(c, a, b) = spans.iter().find(|s| {
            let n = s.2 - s.1;
            if x < n { true } else { x -= n; false }
        }).unwrap();
        let u = rng.unit() * cum[cum.len() - 1];
        let size = cum.partition_point(|&v| v <= u);
        if a + x + size <= b {
            if let Some(g) = gc_percent(&reference[c].seq[a + x..a + x + size]) {
                expected[g] += 1.0;
            }
        }
    }
    let (o, e): (f64, f64) = (observed.iter().sum(), expected.iter().sum());
    let raw: Vec<f64> = (0..101).map(|g| {
        let (lo, hi) = (g.max(2) - 2, (g + 2).min(100));
        let (a, b): (f64, f64) = (observed[lo..=hi].iter().sum::<f64>() / o, expected[lo..=hi].iter().sum::<f64>() / e);
        // 200 expected fragments pull sparse bins towards no bias.
        (a * o + 200.0) / (b * o + 200.0)
    }).collect();
    raw.into_iter().map(|x| x.clamp(0.02, 5.0) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn substitution_fit_recovers_product_effects() {
        let (alphabet, bins) = ([12u8, 15, 38, 40], 3);
        let truth: Vec<f64> = (0..2 * CLASSES * 4 * 16 * bins).map(|i| {
            let (t, j) = (i % bins, i / bins);
            let (m, c, q, x) = (j / 16 / 4 / CLASSES, j / 16 / 4 % CLASSES, j / 16 % 4, j % 16);
            [0.05, 0.03, 0.0004, 0.0001][q] * (1.0 + 0.2 * m as f64) * (1.0 + 0.1 * c as f64)
                * if x == 10 { 2.0 } else { 1.0 } * (1.0 + 0.3 * t as f64)
        }).collect();
        let seen = vec![1e7; truth.len()];
        let wrong: Vec<f64> = truth.iter().map(|p| p * 1e7).collect();
        let (sub, cycle) = fit_substitutions(&wrong, &seen, &alphabet, bins);
        for (i, b) in truth.iter().enumerate() {
            let a = sub[i / bins] as f64 * cycle[quality_group(alphabet[i / bins / 16 % 4]) * bins + i % bins] as f64;
            assert!((a / b - 1.0).abs() < 0.02, "{a} {b}");
        }
    }

    #[test]
    fn spread_separates_uneven_reads() {
        let mut rng = Rng::new(3, 0);
        for shape in [0.5, 1e9] {
            let reads: Vec<_> = (0..20_000).map(|_| {
                let f = if shape < 1e3 { rng.gamma(shape) } else { 1.0 };
                (vec![0u32; 200], (0..200).filter(|_| rng.unit() < 0.02 * f).count() as u32)
            }).collect();
            let got = fit_spread(&reads, |_| 0.02);
            assert!(if shape < 1e3 { (got - 0.5).abs() < 0.05 } else { got > 20.0 }, "{got}");
        }
    }

    #[test]
    fn run_rates_shrink_only_sparse_lengths() {
        let mut chance = vec![0.0, 1e8, 1e8, 1e3];
        let r = by_run(&[0.0, 1000.0, 100000.0, 0.0], &chance);
        assert!((r[2] / 1e-3 - 1.0).abs() < 0.03);
        assert!(r[3] > 9e-4 && r[3] < 1e-3); // borrowed from length two
        chance[1] = 0.0;
        assert!(by_run(&[0.0; 4], &chance).iter().all(|x| *x == 0.0));
    }

    #[test]
    fn gc_ignores_unknown_bases() {
        assert_eq!(gc_percent(b"GGAANN"), Some(50));
        assert_eq!(gc_percent(b"GNNN"), None);
    }
}
