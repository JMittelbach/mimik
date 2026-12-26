use crate::bam::MAX_PHRED;
use crate::illumina::Illumina;
use crate::long::Long;
use crate::Result;
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use serde::de::{value::MapAccessDeserializer, DeserializeSeed, Deserializer, Error, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const FORMAT: u32 = 20;
/// Unpacked size that no model comes near. A small file can unpack to more than fits in memory.
const MOST: u64 = 256 << 20;

#[derive(Serialize)]
pub struct Model {
    format: u32,
    mimik: String,
    pub profile: Profile,
}

#[derive(Serialize)]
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
        Self::read(BufReader::new(file)).map_err(|e| bad(e).into())
    }

    fn read(file: impl std::io::BufRead) -> std::result::Result<Self, String> {
        let mut text = Vec::new();
        GzDecoder::new(file).take(MOST + 1).read_to_end(&mut text).map_err(|e| format!("it is damaged or not a .mimik file ({e})"))?;
        if text.len() as u64 > MOST { return Err(format!("it unpacks to more than {} MB, which no model does", MOST >> 20)) }
        let mut foreign = None;
        let mut json = serde_json::Deserializer::from_slice(&text);
        let m = Reader(&mut foreign).deserialize(&mut json).and_then(|m| json.end().map(|_| m));
        if let Some(n) = foreign { return Err(format!("format {n} is not supported by this version. Train it again.")) }
        let m = m.map_err(|e| format!("its content is not that of a model ({e})"))?;
        m.check()?;
        Ok(m)
    }
}

/// Reads a model in one pass. Another format is reported before its tables are looked at, as they may differ.
struct Reader<'a>(&'a mut Option<serde_json::Value>);

impl<'de> DeserializeSeed<'de> for Reader<'_> {
    type Value = Model;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Model, D::Error> { d.deserialize_map(self) }
}

impl<'de> Visitor<'de> for Reader<'_> {
    type Value = Model;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("a model") }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Model, A::Error> {
        let (mut format, mut mimik, mut profile) = (None, None, None);
        while let Some(key) = map.next_key::<String>()? {
            match &key[..] {
                "format" => {
                    let n: serde_json::Value = map.next_value()?;
                    if n != FORMAT {
                        *self.0 = Some(n);
                        return Err(A::Error::custom("another format"));
                    }
                    format = Some(FORMAT);
                }
                "mimik" => mimik = Some(map.next_value()?),
                "profile" => profile = Some(map.next_value()?),
                _ => { map.next_value::<IgnoredAny>()?; }
            }
        }
        Ok(Model {
            format: format.ok_or_else(|| A::Error::missing_field("format"))?,
            mimik: mimik.ok_or_else(|| A::Error::missing_field("mimik"))?,
            profile: profile.ok_or_else(|| A::Error::missing_field("profile"))?,
        })
    }
}

impl<'de> Deserialize<'de> for Profile {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Tagged;
        impl<'de> Visitor<'de> for Tagged {
            type Value = Profile;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("a platform and its tables") }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Profile, A::Error> {
                // Mimik writes the platform first, so the tables that follow go straight to their place.
                let mut key = map.next_key::<String>()?;
                if key.as_deref() == Some("platform") {
                    let name: String = map.next_value()?;
                    return tables(&name, MapAccessDeserializer::new(map));
                }
                // Other programs may have sorted the names.
                let mut all = serde_json::Map::new();
                while let Some(k) = key {
                    all.insert(k, map.next_value()?);
                    key = map.next_key()?;
                }
                let name = all.remove("platform").and_then(|x| x.as_str().map(String::from)).ok_or_else(|| A::Error::missing_field("platform"))?;
                tables(&name, serde_json::Value::Object(all)).map_err(A::Error::custom)
            }
        }
        d.deserialize_map(Tagged)
    }
}

fn tables<'de, D: Deserializer<'de>>(platform: &str, d: D) -> std::result::Result<Profile, D::Error> {
    match platform {
        "illumina" => Illumina::deserialize(d).map(Profile::Illumina),
        "pacbio" => Long::deserialize(d).map(Profile::Pacbio),
        "nanopore" => Long::deserialize(d).map(Profile::Nanopore),
        _ => Err(D::Error::custom(format!("unknown platform {platform}"))),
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
