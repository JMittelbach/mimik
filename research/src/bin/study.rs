//! study PLATFORM REF BAM OUT [seed=1] [budget=1] [guided=no] [unseen=BAM] [threads=4]
//! Trains like `mimik train` with settings that only experiments need, and prints one line of JSON: what the network saw,
//! its loss on an unseen run, seconds and peak memory.
use mimik::model::{Model, Profile};
use mimik::{bam, fasta, illumina, long, memory, Effort};
fn main() -> mimik::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 4 { return Err("study PLATFORM REF BAM OUT [name=value ...]".into()) }
    let mut effort = Effort::default();
    let mut threads = 4;
    for x in &a[4..] {
        match x.split_once('=').ok_or(format!("no name=value: {x}"))? {
            ("seed", v) => effort.seed = v.parse()?,
            ("budget", v) => effort.budget = v.parse()?,
            ("guided", v) => effort.guided = v == "yes",
            ("unseen", v) => effort.unseen = Some(v.into()),
            ("threads", v) => threads = v.parse()?,
            _ => return Err(format!("unknown setting {x}").into()),
        }
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let (genome, clock) = (fasta::read(a[1].as_ref())?, std::time::Instant::now());
    let mut quiet = |_: &'static str, _: f64| {};
    let (profile, made) = if a[0] == "illumina" {
        let (m, made) = illumina::train::train(a[2].as_ref(), &genome, &effort, &mut quiet)?;
        (Profile::Illumina(m), made)
    } else {
        let (m, made) = long::train(a[2].as_ref(), &genome, &effort, &mut quiet)?;
        (if a[0] == "pacbio" { Profile::Pacbio(m) } else { Profile::Nanopore(m) }, made)
    };
    let mut row = serde_json::to_value(&made)?;
    row["seconds"] = clock.elapsed().as_secs_f64().round().into();
    row["peak_mib"] = memory::used().map_or(0, |x| x[1] >> 20).into();
    Model { made: Some(made), ..Model::new(bam::info(a[2].as_ref())?.about, profile) }.save(a[3].as_ref())?;
    println!("{row}");
    Ok(())
}
