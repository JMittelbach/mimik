//! Primary alignments and the small statistics every trainer needs.

use crate::fasta::Contig;
use crate::Result;
use noodles::bam;
use noodles::sam::alignment::record::cigar::op::Kind;
use std::path::Path;

pub const MAX_INSERT: usize = 3000;

/// One primary alignment. Sequence and quality keep the BAM's reference orientation.
#[derive(Default)]
pub struct Read {
    pub name: u64,
    pub contig: usize,
    pub start: usize,
    pub mapq: u8,
    pub reverse: bool,
    pub mate: usize,
    /// Faces its mate on the same sequence. The aligner's own proper flag rejects long fragments.
    pub inward: bool,
    pub template: i32,
    pub hard: bool,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
    pub ops: Vec<(Kind, usize)>,
}

pub fn scan(path: &Path, reference: &[Contig], paired: bool, mut visit: impl FnMut(&Read)) -> Result<()> {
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
        if flags.is_segmented() != paired {
            return Err(if paired {
                "The BAM contains single-end reads. This version trains on paired Illumina reads only."
            } else {
                "The BAM mixes paired reads into long-read data."
            }.into());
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

pub fn mean(q: &[u8]) -> f64 {
    q.iter().map(|&x| x as f64).sum::<f64>() / q.len() as f64
}

pub fn normalise(row: &mut [f32]) {
    let total: f32 = row.iter().sum();
    if total > 0.0 {
        row.iter_mut().for_each(|x| *x /= total);
    }
}

/// Sequencing platform from the read groups, or None when the header does not say.
pub fn platform(path: &Path) -> Result<Option<String>> {
    let mut reader = bam::io::reader::Builder.build_from_path(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let header = reader.read_header().map_err(|e| format!("{} is not a readable BAM: {e}", path.display()))?;
    let mut found: Vec<String> = header.read_groups().values().filter_map(|g| {
        g.other_fields().iter().find(|(tag, _)| tag.as_ref() == b"PL").map(|(_, v)| match v.to_string().to_lowercase() {
            v if v == "ont" => "nanopore".into(),
            v => v,
        })
    }).collect();
    found.sort();
    found.dedup();
    if found.len() > 1 {
        return Err(format!("The BAM mixes platforms: {}. Train on one at a time.", found.join(", ")).into());
    }
    Ok(found.pop())
}
