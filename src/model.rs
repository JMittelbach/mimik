use crate::bam::MAX_PHRED;
use crate::illumina::Illumina;
use crate::long::Long;
use crate::Result;
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const FORMAT: u32 = 20;

#[derive(Serialize, Deserialize)]
pub struct Model {
    format: u32,
    mimik: String,
    pub profile: Profile,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "platform", rename_all = "lowercase")]
pub enum Profile {
    Illumina(Illumina),
    Pacbio(Long),
    Nanopore(Long),
}

impl Model {
    pub fn new(profile: Profile) -> Self {
        Model { format: FORMAT, mimik: env!("CARGO_PKG_VERSION").into(), profile }
    }

    fn check(&self) -> std::result::Result<(), &'static str> {
        match &self.profile {
            Profile::Illumina(p) => p.check(),
            Profile::Pacbio(p) | Profile::Nanopore(p) => p.check(),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.check().map_err(|e| format!("The trained model is not usable: {e}. Check the reads it learned from."))?;
        let mut out = GzEncoder::new(BufWriter::new(File::create(path)?), Compression::default());
        serde_json::to_writer(&mut out, self)?;
        out.finish()?.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bad = |why: String| format!("Cannot use model {}: {why}", path.display());
        let file = File::open(path).map_err(|e| bad(e.to_string()))?;
        let mut text = String::new();
        BufReader::new(GzDecoder::new(file)).read_to_string(&mut text).map_err(|e| bad(e.to_string()))?;
        let head: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        if head["format"] != FORMAT {
            return Err(bad(format!("format {} is not supported by this version. Train it again.", head["format"])).into());
        }
        let m: Model = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        m.check().map_err(|e| bad(e.into()))?;
        Ok(m)
    }
}

/// Whether these are different Phred values in rising order.
pub fn alphabet(values: &[u8]) -> bool {
    values.windows(2).all(|x| x[0] < x[1]) && values.last().is_some_and(|&q| q <= MAX_PHRED)
}

/// Whether every row of a table can be drawn from.
pub fn drawable(table: &[f32], width: usize) -> bool {
    table.chunks(width).all(|row| row.iter().all(|&x| x >= 0.0) && (f32::MIN_POSITIVE..f32::INFINITY).contains(&row.iter().sum::<f32>()))
}

pub fn chances(table: &[f32]) -> bool {
    table.iter().all(|x| (0.0..=1.0).contains(x))
}
