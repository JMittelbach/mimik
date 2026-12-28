"""Panels from the runs that catalogue.py drew at random, one panel for each genome.

python benchmark/drawn.py rehearse PROFILE      the same steps with drawn runs of the training part, to test this program
python benchmark/drawn.py final PROFILE MODEL   calibration and final runs. Refuses before everything is frozen
"""

import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pysam

import haploid
from catalogue import FILE, PLATFORMS, damage, measure as measure_run, verdict
from character import FEWEST
from freeze import frozen
from run import measure
from score import PANELS, publish
from windows import compete, native, reals

FEW = 400_000  # pairs are enough for a rehearsal, about 25x of E. coli
LEAST = 0.5  # of the genome must agree with the reference, or the run is of another strain
JOBS = 4  # runs that are fetched and mapped side by side
OWN = ("11", "23", "31", "41")  # seeds of the option --vary-run, where every seed is another run


def chosen(profile, part, book):
    """Runs by genome, each with its role. A rehearsal takes up to six training runs of the two most common genomes, which play
    calibration and final runs in turn. Platforms whose drawn runs are all sealed rehearse with their development panel."""
    runs = book["draws"][profile]["runs"]
    if part == "final":
        out = {}
        for r in runs:
            if r[3] in ("calibration", "final"):
                out.setdefault(r[2], []).append((r[0], r[3], r[5]))
        return out
    out = {}
    for genome, n in Counter(r[2] for r in runs if r[3] == "training").most_common(2):
        mine = [r for r in runs if r[3] == "training" and r[2] == genome][:min(6, n // 2 * 2)]
        if mine:
            out[genome] = [(r[0], ("calibration", "final")[i % 2], r[5]) for i, r in enumerate(mine)]
    known = json.loads(haploid.FILE.read_text())
    if not out and profile in known["profiles"]:
        spec = known["profiles"][profile]
        out[known["references"][spec["reference"]]["url"]] = [(r, ("calibration", "final")[i % 2], known["spots"][r]) for i, r in enumerate(spec["test"])]
    return out


def named(accession):
    """Name of a reference in haploid.json, where yeasts are listed by their assembly."""
    return next(n for n, r in json.loads(haploid.FILE.read_text())["references"].items() if accession in r["url"])


def flowcell(run):
    """From the first read name that still has its original form."""
    with pysam.FastxFile(str(haploid.HOME / f"{run}_1.fastq")) as f:
        r = next(f)
    return next((p.split(":")[2] for p in f"{r.name} {r.comment or ''}".split() if p.count(":") >= 4), None)


def examine(run, spots, most, profile, genome, root, ref):
    """Fetches and maps a run. Returns what its reads tell, its flow cell, where it agrees with the reference, the share of
    confident errors that are damage of the DNA, and pairs in random order."""
    try:
        haploid.fetch(run, spots, most)
    except LookupError:  # the archive called it paired, but it is not
        return dict(pairs=0), None, {n: b"" for n in ref}, 0, []
    bam = haploid.align(root / f"map-{run}", run)
    good = haploid.known(bam, ref)
    usable = {n: "".join(b if k else "N" for b, k in zip(s, good[n])) for n, s in ref.items()}
    with pysam.AlignmentFile(str(bam)) as f:
        harm = damage(islice(f, 60_000), usable)
    return measure_run(run), flowcell(run), good, harm, haploid.mapped(bam, 10 * haploid.PAIRS)


def build(profile, part):
    book, made = json.loads(FILE.read_text()), []
    if part == "final":
        frozen()
    flowcells = {r.get("flowcell") for r in book["runs"] if r["profile"] == profile and r["part"] == "training"} - {None}
    for genome, runs in chosen(profile, part, book).items():
        root = PANELS / f"{profile}-{part}-{named(genome)}"
        root.mkdir(parents=True, exist_ok=True)
        ref, taken, left = haploid.reference(named(genome), root), {}, {}
        with ProcessPoolExecutor(JOBS) as pool:
            jobs = [pool.submit(examine, run, spots, haploid.MOST if part == "final" else FEW, profile, genome, root, ref) for run, _, spots in runs]
            for (run, role, _), job in zip(runs, jobs):
                seen, cell, good, harm, reads = job.result()
                # The same rules as for every other run, fixed before this one was opened.
                why = verdict(dict(run=run, profile=profile, donor=genome, source=run, licence="public", seen=seen))[0]
                if cell in flowcells:
                    why = [*why, f"flow cell {cell} trained the model"]
                share = sum(map(sum, good.values())) / sum(map(len, ref.values()))
                if share < LEAST:
                    why = [*why, f"only {share:.0%} of the genome agrees with the reference"]
                print(run, role, cell, f"{share:.1%} usable, {harm:.0%} of confident errors are damage", why or "taken", flush=True)
                if why:
                    left[run] = why
                else:
                    # The role is part of the name in a rehearsal, so that every later step sees it.
                    taken[f"{'train' if role == 'calibration' else 'valid'}-{run}" if part == "rehearse" else run] = good, reads
        if not taken:
            print(root.name, "has no run left", flush=True)
            continue
        mask = haploid.both([x[0] for x in taken.values()])
        (root / "mask.bin").write_bytes(b"".join(mask[n] for n in ref))
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
        kept, wanted, short = reals(root, "sr", {n: x[1] for n, x in taken.items()}, haploid.PAIRS, ref, mask, native(profile))
        names, failed, insert, cycles = compete(root, profile, "sr", ref, mask, 0, wanted["cycles"], wanted["pairs"], Path(os.environ["CONDA_PREFIX"]).parent)
        publish(root, "sr", kept, names, failed=failed, masked=True, target=dict(bases=2 * wanted["pairs"] * cycles), **wanted, insert=insert, left_out={**left, **short})
        made.append(root.name)
    return made


def simulate(name, model, label="mimik", seeds=None, more=()):
    """Reads of Mimik for a panel, with the seeds of the protocol."""
    from score import candidate, wanted
    from workload import genomic
    root = PANELS / name
    info = dict(json.loads((root / "panel.json").read_text()), profile=name)
    ask, paired = wanted(root, info), info["preset"] == "sr"
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        size = sum(len(r.sequence) for r in f)
    depth = (2 * ask["pairs"] * ask["cycles"] * genomic(model, ask["cycles"]) if paired else ask["bases"]) / size
    command = lambda ref, seed, depth, out: [str(Path("target/release/mimik").resolve()), "dna", "--reference", str(ref), "--model", str(Path(model).resolve()), "--coverage", f"{depth:.6f}",
                                             *(["--read-length", str(ask["cycles"])] if paired else []), "--seed", seed, "--threads", "2", "--output", str(out), *more]
    for seed in seeds or json.loads(FILE.with_name("protocol.json").read_text())["seeds"]:
        need = depth
        if more and paired:  # a run of its own has its own fragment lengths, so its pairs are counted once before
            with TemporaryDirectory() as tmp:
                subprocess.run(command(root / "ref.fa", seed, depth, Path(tmp) / "m"), check=True, capture_output=True)
                with pysam.FastxFile(f"{tmp}/m_R1.fastq.gz") as f:
                    need = depth * ask["pairs"] / sum(1 for _ in f)
        candidate(root, info, f"{label}-{seed}", ["m_R1.fastq.gz", "m_R2.fastq.gz"] if paired else ["m.fastq.gz"], command("../ref.fa", seed, need, "m"))


def varies(model):
    """Whether a model knows enough runs for the option --vary-run."""
    with gzip.open(model) as f:
        return len(json.load(f).get("runs") or []) >= FEWEST


if __name__ == "__main__":
    part, profile = sys.argv[1:3]
    if part not in ("rehearse", "final") or profile not in PLATFORMS:
        raise SystemExit(__doc__)
    model = sys.argv[3] if sys.argv[3:] else f"data/models/{profile}.mimik"
    for panel in build(profile, part):
        simulate(panel, model)
        if varies(model):
            simulate(panel, model, "varied", OWN, ["--vary-run"])
        print("built", panel, flush=True)
