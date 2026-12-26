//! Genome sampling, scheduling and output shared by every platform.

use crate::fasta::Contig;
use crate::problem::Problem;
use crate::rng::Rng;
use crate::Result;
use flate2::{write::GzEncoder, Compression};
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::{Condvar, Mutex, MutexGuard};

pub type Out = Box<dyn Write>;
/// Compressed records per output file with their totals.
pub type Block = std::result::Result<(Vec<Vec<u8>>, Totals), Problem>;

#[derive(Default, Clone)]
pub struct Totals {
    /// Threads that memory allowed.
    pub threads: usize,
    /// Lengths of long reads.
    pub lengths: Vec<u32>,
    pub reads: u64,
    /// Read bases that stand on a reference base, right or wrong. Adapters, inserted bases and ragged ends do not.
    pub genomic: u64,
    /// Sum over the reads that hold any aligned base, and their number.
    pub identity: f64,
    pub scored: u64,
}

impl Totals {
    /// Counts one written read.
    pub fn read(&mut self, genomic: usize, right: usize, aligned: usize) {
        self.reads += 1;
        self.genomic += genomic as u64;
        if aligned > 0 {
            self.identity += right as f64 / aligned as f64;
            self.scored += 1;
        }
    }
    fn add(&mut self, o: &Totals) {
        self.reads += o.reads;
        self.genomic += o.genomic;
        self.identity += o.identity;
        self.scored += o.scored;
        self.lengths.extend_from_slice(&o.lengths);
    }
    /// Half of all bases lie in reads of this length or more.
    pub fn n50(&mut self) -> u32 {
        self.lengths.sort_unstable_by(|a, b| b.cmp(a));
        let mut left = self.lengths.iter().map(|&x| x as u64).sum::<u64>().div_ceil(2);
        self.lengths.iter().copied().find(|&x| { left = left.saturating_sub(x as u64); left == 0 }).unwrap_or(0)
    }
    pub fn mean_identity(&self) -> f64 {
        self.identity / self.scored.max(1) as f64
    }
}

pub struct Place<'a> {
    pub hap: usize,
    /// Number that stands for the contig name.
    pub key: u64,
    pub contig: &'a Contig,
    /// Longest stretch without unknown bases.
    pub longest: usize,
}

/// What a simulation can read: stretches of known bases that hold the shortest usable read. Contigs are drawn by these
/// bases, and depth means depth over them. Everything else is left out of both.
pub struct Genome<'a> {
    pub places: Vec<Place<'a>>,
    ends: Vec<usize>,
    /// Bases per haplotype that can be read.
    pub size: f64,
    pub shortest: usize,
    /// Sequences that yield no read at all, and all known bases that cannot be read.
    pub left_out: (usize, usize),
}

impl<'a> Genome<'a> {
    pub fn new(haplotypes: &'a [Vec<Contig>], shortest: usize) -> Result<Self> {
        let (mut places, mut ends, mut sum, mut left_out) = (Vec::new(), Vec::new(), 0, (0, 0));
        for (hap, contigs) in haplotypes.iter().enumerate() {
            for contig in contigs {
                let n = contig.usable(shortest);
                left_out = (left_out.0 + (n == 0) as usize, left_out.1 + contig.usable(1) - n);
                if n == 0 { continue }
                sum += n;
                places.push(Place { hap: hap + 1, key: crate::uneven::name(&contig.name), contig, longest: contig.longest() });
                ends.push(sum);
            }
        }
        if places.is_empty() {
            let longest = haplotypes.iter().flatten().map(Contig::longest).max().unwrap_or(0);
            return Err(Problem::new("The reference is too fragmented for this model")
                .fact("Needed", format!("{shortest} known bases in a row")).fact("Longest found", format!("{longest} bases"))
                .advice("Use a reference with longer sequences, or a model of shorter reads.").into());
        }
        Ok(Genome { places, ends, size: sum as f64 / haplotypes.len() as f64, shortest, left_out })
    }

    /// Share of all known bases that cannot be read.
    pub fn missing(&self) -> f64 {
        let out = self.left_out.1 as f64;
        out / (out + *self.ends.last().unwrap() as f64)
    }

    pub fn index(&self, rng: &mut Rng) -> usize {
        let u = rng.below(*self.ends.last().unwrap());
        self.ends.partition_point(|&e| e <= u)
    }

    pub fn pick(&self, rng: &mut Rng) -> &Place<'a> {
        &self.places[self.index(rng)]
    }
}

/// Start of `n` known bases that `keep` accepts. Where few places fit, one of them is drawn without asking `keep`.
pub fn start(contig: &Contig, n: usize, rng: &mut Rng, keep: impl Fn(usize) -> f64) -> Option<usize> {
    for _ in 0..40_000 {
        let s = rng.below(contig.seq.len() - n + 1);
        if rng.unit() < keep(s) && contig.all_known(s..s + n) { return Some(s) }
    }
    any(contig, n, rng)
}

/// Start of `n` known bases, all places alike.
pub fn anywhere(contig: &Contig, n: usize, rng: &mut Rng) -> Option<usize> {
    for _ in 0..100 {
        let s = rng.below(contig.seq.len() - n + 1);
        if contig.all_known(s..s + n) { return Some(s) }
    }
    any(contig, n, rng)
}

fn any(contig: &Contig, n: usize, rng: &mut Rng) -> Option<usize> {
    let fits = contig.places(n);
    if fits == 0 { return None }
    contig.place(n, rng.below(fits))
}

/// Concatenated gzip members form one valid file.
pub fn compress(text: Vec<u8>) -> Vec<u8> {
    let mut z = GzEncoder::new(Vec::with_capacity(text.len() / 2), Compression::new(4));
    z.write_all(&text).unwrap();
    z.finish().unwrap()
}

/// Finished blocks that wait for an earlier one.
struct Queue {
    done: BTreeMap<u64, Block>,
    /// Their size, the next block to start and the next to write.
    held: usize,
    next: u64,
    written: u64,
    stop: bool,
}

struct Line { queue: Mutex<Queue>, changed: Condvar }

impl Line {
    fn lock(&self) -> MutexGuard<'_, Queue> { self.queue.lock().unwrap_or_else(|e| e.into_inner()) }
}

/// Ends the other workers when one leaves early.
struct Leave<'a>(&'a Line);
impl Drop for Leave<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() { self.0.lock().stop = true }
        self.0.changed.notify_all();
    }
}

/// Makes blocks in parallel while the calling thread writes them in order. Nobody waits for a whole round to end. No block
/// starts while `room` bytes wait for a slow one, except the one that everybody waits for.
pub fn run(blocks: u64, threads: usize, room: usize, out: &mut [Out], mut progress: impl FnMut(f64), work: impl Fn(u64) -> Block + Sync) -> Result<Totals> {
    let line = Line { queue: Mutex::new(Queue { done: BTreeMap::new(), held: 0, next: 0, written: 0, stop: false }), changed: Condvar::new() };
    let worker = || {
        let _leave = Leave(&line);
        loop {
            let mut q = line.lock();
            while !q.stop && q.next < blocks && q.next > q.written && q.held >= room { q = line.changed.wait(q).unwrap_or_else(|e| e.into_inner()) }
            if q.stop || q.next >= blocks { return }
            let b = q.next;
            q.next += 1;
            drop(q);
            let made = work(b);
            let mut q = line.lock();
            q.held += size(&made);
            q.done.insert(b, made);
            if b == q.written { line.changed.notify_all() }
        }
    };
    // Threads of their own, as a caller that is itself a worker of the pool would wait for its own place in it.
    std::thread::scope(|s| {
        for _ in 0..threads.min(blocks as usize) { s.spawn(&worker); }
        let mut write = || {
            let mut totals = Totals { threads, ..Default::default() };
            for b in 0..blocks {
                let mut q = line.lock();
                let made = loop {
                    if let Some(x) = q.done.remove(&b) { break x }
                    if q.stop { return Ok(totals) } // a worker panicked, which the scope passes on
                    q = line.changed.wait(q).unwrap_or_else(|e| e.into_inner());
                };
                drop(q);
                let n = size(&made);
                let (text, t) = made?;
                totals.add(&t);
                for (o, x) in out.iter_mut().zip(&text) { o.write_all(x).map_err(unwritten)? }
                drop(text);
                let mut q = line.lock();
                q.held -= n;
                q.written = b + 1;
                line.changed.notify_all();
                drop(q);
                progress((b + 1) as f64 / blocks as f64);
            }
            Ok(totals)
        };
        let end = write();
        line.lock().stop = true;
        line.changed.notify_all();
        end
    })
}

/// No room on the disk, most of the time.
pub fn unwritten(e: std::io::Error) -> Problem {
    Problem::new("Cannot write the output").cause(e).advice("Free some space or choose another --output. No unfinished file was left behind.")
}

fn size(b: &Block) -> usize { b.as_ref().map_or(0, |x| x.0.iter().map(Vec::len).sum()) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_start_only_where_all_bases_are_known() {
        let mut seq = vec![b'N'; 100_000];
        seq[50_000..50_010].copy_from_slice(b"ACGTACGTAC");
        let mut rng = Rng::new(1, 1);
        let contig = Contig::new("x".into(), seq);
        for _ in 0..3 { assert!((50_000..=50_002).contains(&start(&contig, 8, &mut rng, |_| 0.0).unwrap())) }
        assert_eq!(start(&contig, 11, &mut rng, |_| 1.0), None);
    }

    /// Collects what is written.
    #[derive(Clone, Default)]
    struct Shared(std::sync::Arc<Mutex<Vec<u8>>>);
    impl Write for Shared {
        fn write(&mut self, x: &[u8]) -> std::io::Result<usize> { self.0.lock().unwrap().extend_from_slice(x); Ok(x.len()) }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }

    #[test]
    fn half_of_the_bases_lie_in_reads_of_n50_or_more() {
        assert_eq!(Totals { lengths: vec![2, 3, 10, 5], ..Default::default() }.n50(), 10);
        assert_eq!(Totals { lengths: vec![4, 4, 4, 4, 4], ..Default::default() }.n50(), 4);
        assert_eq!(Totals::default().n50(), 0);
    }

    #[test]
    fn blocks_are_written_in_order_whoever_ends_first() {
        for (threads, room) in [(1, 0), (3, 0), (8, 20), (8, 1 << 20)] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let (file, mut seen) = (Shared::default(), Vec::new());
            let made = std::sync::atomic::AtomicU64::new(0);
            let totals = pool.install(|| run(100, threads, room, &mut [Box::new(file.clone()) as Out], |f| seen.push(f), |b| {
                // Early blocks take longest.
                std::thread::sleep(std::time::Duration::from_micros(if b % 7 == 0 { 3000 } else { 10 }));
                made.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok((vec![format!("{b} ").into_bytes()], Totals { reads: b, ..Default::default() }))
            })).unwrap();
            let want: String = (0..100).map(|b| format!("{b} ")).collect();
            assert_eq!((String::from_utf8(file.0.lock().unwrap().clone()).unwrap(), totals.reads, made.into_inner()), (want, 4950, 100));
            assert!(seen.len() == 100 && seen[99] == 1.0 && seen.windows(2).all(|x| x[0] < x[1]));
        }
    }

    #[test]
    fn a_failure_ends_all_workers() {
        struct Full;
        impl Write for Full {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> { Err(std::io::Error::other("full")) }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let good = |b: u64| -> Block { Ok((vec![vec![b as u8; 10]], Totals::default())) };
        for room in [0, 1 << 20] {
            let sink = || [Box::new(std::io::sink()) as Out];
            assert_eq!(run(1 << 40, 4, room, &mut [Box::new(Full) as Out], |_| {}, good).err().unwrap().to_string().lines().nth(1).unwrap(), "  Cause   full");
            assert_eq!(run(1 << 40, 4, room, &mut sink(), |_| {}, |b| if b == 50 { Err(Problem::new("no place")) } else { good(b) }).err().unwrap().to_string(), "no place");
            let panicked = std::panic::catch_unwind(|| run(1 << 40, 4, room, &mut sink(), |_| {}, |b| if b == 50 { panic!("bug") } else { good(b) }).is_ok());
            assert!(panicked.is_err());
        }
    }

    #[test]
    fn depth_and_sampling_share_the_same_bases() {
        let contig = |name: &str, seq: &[u8]| Contig::new(name.into(), seq.to_vec());
        // Stretches of 4 and 6 bases, a contig that is too short, one of gaps only, and one whose bases are too scattered.
        let one = || vec![contig("a", b"ACGTNACGTACNN"), contig("short", b"ACG"), contig("gap", b"NNNNNNNNN"), contig("bits", b"ACNGTNACNGTNAC")];
        let two = vec![contig("a", b"ACGTACGTAC"), contig("b", b"ACGTACGT")];
        let haplotypes = [one(), two];
        let g = Genome::new(&haplotypes, 5).unwrap();
        assert_eq!(g.places.iter().map(|p| (p.hap, &p.contig.name[..], p.longest)).collect::<Vec<_>>(), [(1, "a", 6), (2, "a", 10), (2, "b", 8)]);
        assert_eq!((g.size, g.left_out), ((6.0 + 18.0) / 2.0, (3, 4 + 3 + 10)));
        assert!((g.missing() - 17.0 / 41.0).abs() < 1e-12);
        // Every contig is drawn as often as its share of the bases that count.
        let (mut rng, mut seen) = (Rng::new(1, 2), [0; 3]);
        for _ in 0..24_000 { seen[g.index(&mut rng)] += 1 }
        assert!(seen.iter().zip([6_000, 10_000, 8_000]).all(|(&n, x)| (n as i32 - x).abs() < 400), "{seen:?}");
        let scattered = [vec![contig("bits", b"ACNGT")]];
        assert!(Genome::new(&scattered, 5).is_err());
    }
}
