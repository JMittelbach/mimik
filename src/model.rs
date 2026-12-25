use crate::illumina::Illumina;
use crate::long::Long;
use crate::Result;
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const FORMAT: u32 = 18;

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

    pub fn save(&self, path: &Path) -> Result<()> {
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
        match &m.profile {
            Profile::Illumina(p) => p.check(),
            Profile::Pacbio(p) | Profile::Nanopore(p) => p.check(),
        }.map_err(|e| bad(e.into()))?;
        Ok(m)
    }
}
