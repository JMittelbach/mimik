pub mod align;
pub mod bam;
pub mod engine;
pub mod fasta;
pub mod illumina;
pub mod long;
pub mod memory;
pub mod model;
pub mod net;
pub mod rng;
pub mod site;
pub mod tiles;
pub mod uneven;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
