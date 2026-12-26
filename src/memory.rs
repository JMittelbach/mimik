//! How much memory is free, so that a job which cannot fit is refused before it starts.

use crate::fasta::Contig;
use crate::net::Data;
use crate::Result;
use std::fs::{metadata, read_to_string};
use std::path::Path;

/// Memory this process can still take, within the limits of its control groups. None where the system does not tell.
pub fn free() -> Option<usize> {
    let mut free = field(&read_to_string("/proc/meminfo").ok()?, "MemAvailable:")? * 1024;
    let groups = read_to_string("/proc/self/cgroup").unwrap_or_default();
    let mut path = groups.lines().find_map(|l| l.strip_prefix("0::")).map(|p| Path::new("/sys/fs/cgroup").join(p.trim_start_matches('/')));
    while let Some(p) = path.filter(|p| p.starts_with("/sys/fs/cgroup")) {
        // Cached files count towards the group but are given up when needed.
        let most = read_to_string(p.join("memory.max")).ok().and_then(|x| x.trim().parse::<usize>().ok());
        let used = read_to_string(p.join("memory.stat")).ok().and_then(|x| field(&x, "anon"));
        if let (Some(most), Some(used)) = (most, used) { free = free.min(most.saturating_sub(used)) }
        path = p.parent().map(|p| p.to_path_buf());
    }
    Some(free)
}

fn field(text: &str, name: &str) -> Option<usize> {
    text.lines().find_map(|l| l.split_whitespace().next().filter(|&k| k == name).and(l.split_whitespace().nth(1)))?.parse().ok()
}

const ADVICE: &str = "Use a reference with only the sequences that the reads cover, or a computer with more memory.";

/// Marks of this many reference bases: one bit each, and two counts for every 100.
fn marks(bases: usize) -> usize { bases / 8 + bases * 8 / 100 }

fn size(path: &Path) -> usize { metadata(path).map_or(0, |m| m.len() as usize) }

/// Refuses a training that cannot fit, judged by its files before any is read. It rather asks for too little, as `plan`
/// knows more. `genome` is what the BAM header states and `sample` the most bases that the network learns from.
pub fn ahead(reference: &Path, genome: usize, bam: &Path, sample: usize) -> Result<()> {
    // Compressed references are about a quarter of their length.
    let bases = genome.min(size(reference) * if reference.extension().is_some_and(|e| e == "gz") { 5 } else { 1 });
    // A base with its quality takes less than a byte.
    check(bases + marks(bases) + sample.min(size(bam)) * Data::EACH, free(), ADVICE)
}

/// Refuses a training whose marks and sample of this many bases cannot fit beside the reference. Returns what is left for `Tiles`.
pub fn plan(reference: &[Contig], sample: usize) -> Result<usize> {
    let (need, free) = (marks(reference.iter().map(|c| c.seq.len()).sum()) + sample * Data::EACH, free());
    check(need, free, ADVICE)?;
    Ok(free.map_or(usize::MAX, |f| f - need))
}

/// Most bases that a BAM of this size can hold. Even without any qualities worth storing, a base takes an eighth of a byte.
pub fn most_bases(bam: &Path) -> usize { size(bam).saturating_mul(8) }

/// Refuses a job that needs more than there is.
pub fn check(need: usize, free: Option<usize>, advice: &str) -> Result<()> {
    match free {
        Some(free) if need > free => Err(format!("This needs about {:.1} GB of memory and {:.1} GB are free. {advice}", need as f64 / 1e9, free as f64 / 1e9).into()),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_cannot_fit_is_refused() {
        assert!(check(5, Some(5), "").is_ok() && check(5, None, "").is_ok());
        assert_eq!(check(6_000_000_000, Some(5_000_000_000), "Rest.").unwrap_err().to_string(), "This needs about 6.0 GB of memory and 5.0 GB are free. Rest.");
        assert_eq!(field("Mem: 7 kB\nMemAvailable:   12 kB\n", "MemAvailable:"), Some(12));
        let file = std::env::temp_dir().join(format!("mimik-size-{}", std::process::id()));
        std::fs::File::create(&file).unwrap().set_len(1 << 43).unwrap();
        // A header may name a whole genome where the reference holds one region, and the other way round.
        assert!(ahead(&file, 1000, Path::new("none"), 1000).is_ok() && ahead(Path::new("none"), 1 << 43, Path::new("none"), 1000).is_ok());
        #[cfg(target_os = "linux")]
        assert!(ahead(&file, 1 << 43, Path::new("none"), 0).is_err() && ahead(Path::new("none"), 0, &file, 1 << 43).is_err());
        std::fs::remove_file(&file).unwrap();
        #[cfg(target_os = "linux")]
        assert!(free().unwrap() > 1 << 20);
    }
}
