
use clap::{Parser, Subcommand};
use mimik::engine::{self, Out, Totals};
use mimik::model::{Model, Profile};
use mimik::{bam, fasta, illumina, long, memory, Result};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, IsTerminal};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Simulate sequencing reads that behave like real ones.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Simulate whole-genome reads
    Dna {
        /// Reference FASTA, one file per haplotype
        #[arg(long, required = true, num_args = 1..)]
        reference: Vec<PathBuf>,
        /// Trained .mimik model
        #[arg(long)]
        model: PathBuf,
        /// Total depth, such as 30x
        #[arg(long, value_parser = coverage)]
        coverage: f64,
        /// Output prefix
        #[arg(long)]
        output: String,
        /// Illumina only. Bases per mate, limited to lengths seen in training
        #[arg(long)]
        read_length: Option<usize>,
        /// Reproduces the same reads at any thread count
        #[arg(long)]
        seed: Option<u64>,
        #[command(flatten)]
        common: Common,
    },
    /// Learn a model from aligned reads
    Train {
        /// FASTA the reads were aligned to
        #[arg(long)]
        reference: PathBuf,
        /// Aligned paired Illumina, PacBio HiFi or Nanopore reads
        #[arg(long)]
        bam: PathBuf,
        /// illumina, pacbio or nanopore, read from the BAM when omitted
        #[arg(long)]
        platform: Option<String>,
        /// New .mimik file
        #[arg(long)]
        output: PathBuf,
        #[command(flatten)]
        common: Common,
    },
}

#[derive(clap::Args)]
struct Common {
    /// CPU threads, all available by default
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    threads: Option<u16>,
    /// Show only warnings and errors
    #[arg(long)]
    quiet: bool,
    /// Replace existing output files
    #[arg(long)]
    overwrite: bool,
}

fn coverage(text: &str) -> std::result::Result<f64, String> {
    match text.trim_end_matches(['x', 'X']).parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err("use a positive depth such as 30x".into()),
    }
}

/// Output written beside its destination and renamed only when complete.
struct Pending {
    path: PathBuf,
    temp: PathBuf,
    overwrite: bool,
}

impl Pending {
    fn new(path: PathBuf, inputs: &[&Path], overwrite: bool) -> Result<Self> {
        if path.is_dir() {
            return Err(format!("{} is a folder. Choose another output.", path.display()).into());
        }
        if path.exists() {
            let real = fs::canonicalize(&path)?;
            if inputs.iter().any(|i| fs::canonicalize(i).is_ok_and(|x| x == real)) {
                return Err(format!("{} is also an input. Choose another output.", path.display()).into());
            }
            if !overwrite {
                return Err(format!("{} already exists. Use --overwrite to replace it.", path.display()).into());
            }
        }
        let temp = beside(&path, "partial");
        OpenOptions::new().write(true).create_new(true).open(&temp)
            .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
        Ok(Pending { path, temp, overwrite })
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // Gone already when the file was published.
        let _ = fs::remove_file(&self.temp);
    }
}

/// A name of this process next to a file.
fn beside(path: &Path, end: &str) -> PathBuf {
    let mut name = path.to_path_buf().into_os_string();
    name.push(format!(".{}.{end}", std::process::id()));
    name.into()
}

/// Renames finished files to their destinations, all or none. Two mates of different runs would pass for a pair, so files
/// that are replaced are set aside until the last one is in place.
fn publish(files: Vec<Pending>) -> Result<()> {
    let place = |p: &Pending, old: &Path| -> Result<()> {
        let taken = fs::symlink_metadata(&p.path).is_ok();
        if taken && !p.overwrite {
            return Err("it was created while this run was writing. Use --overwrite to replace it".into());
        }
        // One file alone is replaced in a single step.
        if taken && files.len() > 1 { fs::rename(&p.path, old)? }
        Ok(fs::rename(&p.temp, &p.path)?)
    };
    let olds: Vec<PathBuf> = files.iter().map(|p| beside(&p.path, "old")).collect();
    for (i, (p, old)) in files.iter().zip(&olds).enumerate() {
        if let Err(e) = place(p, old) {
            for (p, old) in files.iter().zip(&olds).take(i) { let _ = fs::rename(&p.path, &p.temp); let _ = fs::rename(old, &p.path); }
            let _ = fs::rename(old, &p.path);
            let kept = olds.iter().find(|old| old.exists()).map_or("Nothing was changed.".into(), |old| format!("The previous file is now {}.", old.display()));
            return Err(format!("Cannot write {}: {e}. {kept}", p.path.display()).into());
        }
    }
    olds.iter().for_each(|old| { let _ = fs::remove_file(old); });
    Ok(())
}

fn run(cli: Cli) -> Result<()> {
    let clock = Instant::now();
    match cli.command {
        Command::Train { reference, bam, platform, output, common } => {
            if output.extension().is_none_or(|e| e != "mimik") {
                return Err("The model name must end in .mimik.".into());
            }
            let pending = Pending::new(output.clone(), &[&reference, &bam], common.overwrite)?;
            if let Some(n) = common.threads {
                rayon::ThreadPoolBuilder::new().num_threads(n as usize).build_global()?;
            }
            let bam::Info { platform: stated, genome, .. } = bam::info(&bam)?;
            if let (Some(a), Some(b)) = (&platform, &stated) {
                if a != b {
                    return Err(format!("The BAM says its platform is {b}, not {a}.").into());
                }
            }
            let illumina = platform.as_ref().or(stated.as_ref()).is_some_and(|p| p == "illumina");
            memory::ahead(&reference, genome, &bam, if illumina { illumina::train::SAMPLE } else { long::SAMPLE } as usize)?;
            let genome = fasta::read(&reference)?;
            let (profile, reads, identity) = match platform.or(stated).as_deref() {
                Some("illumina") => {
                    let m = illumina::train::train(&bam, &genome)?;
                    let (n, x) = (m.reads, m.mean_identity);
                    (Profile::Illumina(m), n, x)
                }
                Some(name @ ("pacbio" | "nanopore")) => {
                    let m = long::train(&bam, &genome)?;
                    let (n, x) = (m.reads, m.mean_identity);
                    (if name == "pacbio" { Profile::Pacbio(m) } else { Profile::Nanopore(m) }, n, x)
                }
                Some(other) => return Err(format!("Platform {other} is not supported yet. Use illumina, pacbio or nanopore.").into()),
                None => return Err("The BAM does not name its platform. Add --platform illumina, pacbio or nanopore.".into()),
            };
            Model::new(profile).save(&pending.temp)?;
            publish(vec![pending])?;
            if !common.quiet {
                eprintln!("learned from {reads} reads, mean identity {:.3}%, {:.1} s\nsaved {}",
                    100.0 * identity, clock.elapsed().as_secs_f64(), output.display());
            }
        }
        Command::Dna { reference, model, coverage, output, read_length, seed, common } => {
            let mut inputs: Vec<&Path> = reference.iter().map(|p| p.as_path()).collect();
            inputs.push(&model);
            let profile = Model::load(&model)?.profile;
            let length = match &profile {
                Profile::Illumina(m) => {
                    let n = read_length.unwrap_or(m.lengths[0]);
                    if !m.lengths.contains(&n) {
                        return Err(format!("The model does not support {n} bases per mate. It learned {:?}.", m.lengths).into());
                    }
                    n
                }
                Profile::Pacbio(_) | Profile::Nanopore(_) if read_length.is_some() => {
                    return Err("--read-length applies to Illumina only. Long-read lengths come from the model.".into());
                }
                Profile::Pacbio(_) | Profile::Nanopore(_) => 0,
            };
            let names = match &profile {
                Profile::Illumina(_) => vec![format!("{output}_R1.fastq.gz"), format!("{output}_R2.fastq.gz")],
                Profile::Pacbio(_) | Profile::Nanopore(_) => vec![format!("{output}.fastq.gz")],
            };
            let pending = names.into_iter().map(|n| Pending::new(n.into(), &inputs, common.overwrite)).collect::<Result<Vec<_>>>()?;
            if let Some(n) = common.threads {
                rayon::ThreadPoolBuilder::new().num_threads(n as usize).build_global()?;
            }
            let seed = seed.unwrap_or_else(|| {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.subsec_nanos() as u64)
            });
            let haplotypes = reference.iter().map(|p| fasta::read(p)).collect::<Result<Vec<_>>>()?;
            let shortest = match &profile { Profile::Illumina(_) => length, Profile::Pacbio(m) | Profile::Nanopore(m) => m.needs() };
            let genome = &engine::Genome::new(&haplotypes, shortest)?;
            if !common.quiet {
                eprintln!("{:.1} Mb genome, {} haplotype(s), {coverage}x, seed {seed}", genome.size / 1e6, haplotypes.len());
            }
            let (contigs, bases) = genome.left_out;
            if genome.missing() >= 0.01 || (contigs > 0 || bases > 0) && !common.quiet {
                eprintln!("{}{contigs} sequence(s) and {bases} known bases are left out ({:.1}%). They lie in stretches shorter than {shortest} bases and count neither for depth nor for reads.",
                    if genome.missing() >= 0.01 { "Warning: " } else { "" }, 100.0 * genome.missing());
            }
            let live = !common.quiet && std::io::stderr().is_terminal();
            let mut out = pending.iter().map(|p| Ok(Box::new(BufWriter::new(File::create(&p.temp)?)) as Out)).collect::<Result<Vec<_>>>()?;
            let platform = match profile { Profile::Illumina(_) => "illumina", Profile::Pacbio(_) => "pacbio", Profile::Nanopore(_) => "nanopore" };
            let mut shown = Instant::now();
            let progress = |f: f64| {
                if live && shown.elapsed().as_millis() > 100 {
                    eprint!("\rmimicking {platform} reads... {:.0}%", 100.0 * f);
                    shown = Instant::now();
                }
            };
            let room = 64 << 20;
            let totals: Totals = match &profile {
                Profile::Illumina(model) => {
                    illumina::simulate::run(&illumina::simulate::Job { model, genome, coverage, length, seed, room }, &mut out, progress)?
                }
                Profile::Pacbio(model) | Profile::Nanopore(model) => long::run(&long::Job { model, genome, coverage, seed, room }, &mut out, progress)?,
            };
            for o in &mut out {
                o.flush()?;
            }
            drop(out);
            publish(pending)?;
            if !common.quiet {
                eprintln!("{}{} reads, {:.2}x, mean identity {:.3}%, {:.1} s", if live { "\r" } else { "" },
                    totals.reads, totals.genomic as f64 / genome.size, 100.0 * totals.mean_identity(),
                    clock.elapsed().as_secs_f64());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_is_replaced_whole_or_not_at_all() {
        let d = std::env::temp_dir().join(format!("mimik-pair-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        let (one, two) = (d.join("1"), d.join("2"));
        let read = |p: &Path| fs::read_to_string(p).unwrap_or_default();
        let write = |overwrite: bool| -> Vec<Pending> {
            let files: Vec<Pending> = [&one, &two].map(|p| Pending::new(p.clone(), &[], overwrite).unwrap()).into();
            files.iter().for_each(|p| fs::write(&p.temp, "new").unwrap());
            files
        };
        let names = || fs::read_dir(&d).unwrap().count();
        // Nothing there yet, and the second place is taken while the reads are written.
        let files = write(false);
        fs::write(&two, "foreign").unwrap();
        assert!(publish(files).unwrap_err().to_string().contains("while this run was writing"));
        assert_eq!((read(&one), read(&two), names()), ("".into(), "foreign".into(), 1));
        // Both are replaced, but the second rename fails because its source is gone.
        fs::write(&one, "old").unwrap();
        let files = write(true);
        fs::remove_file(&files[1].temp).unwrap();
        assert!(publish(files).unwrap_err().to_string().contains("Nothing was changed"));
        assert_eq!((read(&one), read(&two), names()), ("old".into(), "foreign".into(), 2));
        publish(write(true)).unwrap();
        assert_eq!((read(&one), read(&two), names()), ("new".into(), "new".into(), 2));
        fs::remove_dir_all(&d).unwrap();
    }
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
