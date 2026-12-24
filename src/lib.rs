pub mod bam;
pub mod engine;
pub mod fasta;
pub mod hidden;
pub mod illumina;
pub mod long;
pub mod model;
pub mod rng;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
