mod fasta;
mod model;
mod rng;
mod simulate;
mod train;

use clap::{Parser, Subcommand};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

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
        /// Bases per mate, limited to lengths seen in training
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
        /// Aligned paired Illumina reads
        #[arg(long)]
        bam: PathBuf,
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
    kept: bool,
}

impl Pending {
    fn new(path: PathBuf, inputs: &[&Path], overwrite: bool) -> Result<Self> {
        if path.exists() {
            let real = fs::canonicalize(&path)?;
            if inputs.iter().any(|i| fs::canonicalize(i).is_ok_and(|x| x == real)) {
                return Err(format!("{} is also an input. Choose another output.", path.display()).into());
            }
            if !overwrite {
                return Err(format!("{} already exists. Use --overwrite to replace it.", path.display()).into());
            }
        }
        let mut temp = path.clone().into_os_string();
        temp.push(format!(".{}.partial", std::process::id()));
        let temp = PathBuf::from(temp);
        OpenOptions::new().write(true).create_new(true).open(&temp)
            .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
        Ok(Pending { path, temp, kept: false })
    }

    fn keep(mut self) -> Result<()> {
        fs::rename(&self.temp, &self.path)?;
        self.kept = true;
        Ok(())
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !self.kept {
            let _ = fs::remove_file(&self.temp);
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    let clock = Instant::now();
    match cli.command {
        Command::Train { reference, bam, output, common } => {
            if output.extension().is_none_or(|e| e != "mimik") {
                return Err("The model name must end in .mimik.".into());
            }
            let pending = Pending::new(output.clone(), &[&reference, &bam], common.overwrite)?;
            let model = train::train(&bam, &fasta::read(&reference)?)?;
            model.save(&pending.temp)?;
            pending.keep()?;
            if !common.quiet {
                eprintln!("learned {} illumina reads, {} bases per mate, mean identity {:.3}%, {:.1} s\nsaved {}",
                    model.reads, model.lengths[0], 100.0 * model.mean_identity, clock.elapsed().as_secs_f64(), output.display());
            }
        }
        Command::Dna { reference, model, coverage, output, read_length, seed, common } => {
            let mut inputs: Vec<&Path> = reference.iter().map(|p| p.as_path()).collect();
            inputs.push(&model);
            let learned = model::Model::load(&model)?;
            let length = read_length.unwrap_or(learned.lengths[0]);
            if !learned.lengths.contains(&length) {
                return Err(format!("The model does not support {length} bases per mate. It learned {:?}.", learned.lengths).into());
            }
            let pending = [1, 2].map(|i| Pending::new(format!("{output}_R{i}.fastq.gz").into(), &inputs, common.overwrite));
            let [a, b] = pending;
            let (a, b) = (a?, b?);
            if let Some(n) = common.threads {
                rayon::ThreadPoolBuilder::new().num_threads(n as usize).build_global()?;
            }
            let seed = seed.unwrap_or_else(|| {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.subsec_nanos() as u64)
            });
            let haplotypes = reference.iter().map(|p| fasta::read(p)).collect::<Result<Vec<_>>>()?;
            let genome = simulate::genome(&haplotypes);
            if !common.quiet {
                eprintln!("{:.1} Mb genome, {} haplotype(s), {coverage}x, {length} bases per mate, seed {seed}",
                    genome / 1e6, haplotypes.len());
            }
            let live = !common.quiet && std::io::stderr().is_terminal();
            let mut out: [Box<dyn Write>; 2] = [
                Box::new(BufWriter::new(File::create(&a.temp)?)),
                Box::new(BufWriter::new(File::create(&b.temp)?)),
            ];
            let job = simulate::Job { model: &learned, haplotypes: &haplotypes, coverage, length, seed };
            let mut shown = Instant::now();
            let totals = simulate::run(&job, &mut out, |f| {
                if live && shown.elapsed().as_millis() > 100 {
                    eprint!("\rmimicking illumina reads... {:.0}%", 100.0 * f);
                    shown = Instant::now();
                }
            })?;
            for o in &mut out {
                o.flush()?;
            }
            drop(out);
            a.keep()?;
            b.keep()?;
            if !common.quiet {
                eprintln!("{}{} reads in {} pairs, {:.2}x, mean identity {:.3}%, {:.1} s", if live { "\r" } else { "" },
                    totals.reads, totals.reads / 2, totals.genomic as f64 / genome, 100.0 * totals.mean_identity(),
                    clock.elapsed().as_secs_f64());
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
