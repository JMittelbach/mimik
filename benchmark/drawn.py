"""Panels from the runs that catalogue.py drew at random, one panel for each genome.

python benchmark/drawn.py rehearse PROFILE      the same steps with drawn runs of the training part, to test this program
python benchmark/drawn.py final PROFILE MODEL   calibration and final runs. Refuses before everything is frozen
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import pysam

import haploid
from catalogue import FILE, PLATFORMS, measure as measure_run, verdict
from freeze import frozen
from run import measure
from score import PANELS, publish
from windows import compete, native, reals

FEW = 400_000  # pairs are enough for a rehearsal, about 25x of E. coli
LEAST = 0.5  # of the genome must agree with the reference, or the run is of another strain


def chosen(profile, part, book):
    """Runs by genome, each with its role. A rehearsal takes up to six training runs of the two most common genomes, which play
    calibration and final runs in turn."""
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
    return out


def named(accession):
    """Name of a reference in haploid.json, where yeasts are listed by their assembly."""
    return next(n for n, r in json.loads(haploid.FILE.read_text())["references"].items() if accession in r["url"])


def flowcell(run):
    """From the first read name that still has its original form."""
    with pysam.FastxFile(str(haploid.HOME / f"{run}_1.fastq")) as f:
        r = next(f)
    return next((p.split(":")[2] for p in f"{r.name} {r.comment or ''}".split() if p.count(":") >= 4), None)


def build(profile, part):
    book, made = json.loads(FILE.read_text()), []
    if part == "final":
        frozen()
    flowcells = {r.get("flowcell") for r in book["runs"] if r["profile"] == profile and r["part"] == "training"} - {None}
    for genome, runs in chosen(profile, part, book).items():
        root = PANELS / f"{profile}-{part}-{named(genome)}"
        root.mkdir(parents=True, exist_ok=True)
        ref, bams, left = haploid.reference(named(genome), root), {}, {}
        for run, role, spots in runs:
            haploid.fetch(run, spots, haploid.MOST if part == "final" else FEW)
            cell, bam = flowcell(run), haploid.align(root / f"map-{run}", run)
            # The same rules as for every other run, fixed before this one was opened.
            why = verdict(dict(run=run, profile=profile, donor=genome, source=run, licence="public", seen=measure_run(run)))[0]
            if cell in flowcells:
                why = [*why, f"flow cell {cell} trained the model"]
            good = haploid.known(bam, ref)
            share = sum(map(sum, good.values())) / sum(map(len, ref.values()))
            if share < LEAST:
                why = [*why, f"only {share:.0%} of the genome agrees with the reference"]
            print(run, role, cell, f"{share:.1%} usable", why or "taken", flush=True)
            if why:
                left[run] = why
            else:
                bams[run] = (role, bam, good)
        mask = haploid.both([x[2] for x in bams.values()])
        (root / "mask.bin").write_bytes(b"".join(mask[n] for n in ref))
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
        # The role is part of the name, so that every later step sees it.
        real = {f"{'train' if role == 'calibration' else 'valid'}-{run}" if part == "rehearse" else run: haploid.mapped(bam) for run, (role, bam, _) in bams.items()}
        kept, wanted, short = reals(root, "sr", real, haploid.PAIRS, ref, mask, native(profile))
        names, failed, insert, cycles = compete(root, profile, "sr", ref, mask, 0, wanted["cycles"], wanted["pairs"], Path(os.environ["CONDA_PREFIX"]).parent)
        publish(root, "sr", kept, names, failed=failed, masked=True, target=dict(bases=2 * wanted["pairs"] * cycles), **wanted, insert=insert, left_out={**left, **short})
        made.append(root.name)
    return made


def simulate(name, model, label="mimik"):
    """Reads of Mimik for a panel, with the seeds of the protocol."""
    from score import candidate, wanted
    from workload import genomic
    root = PANELS / name
    info = dict(json.loads((root / "panel.json").read_text()), profile=name)
    ask = wanted(root, info)
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        size = sum(len(r.sequence) for r in f)
    depth = 2 * ask["pairs"] * ask["cycles"] * genomic(model, ask["cycles"]) / size
    for seed in json.loads(FILE.with_name("protocol.json").read_text())["seeds"]:
        candidate(root, info, f"{label}-{seed}", ["m_R1.fastq.gz", "m_R2.fastq.gz"],
                  [str(Path("target/release/mimik").resolve()), "dna", "--reference", "../ref.fa", "--model", str(Path(model).resolve()), "--coverage", f"{depth:.6f}",
                   "--read-length", str(ask["cycles"]), "--seed", seed, "--threads", "2", "--output", "m"])


if __name__ == "__main__":
    part, profile = sys.argv[1:3]
    if part not in ("rehearse", "final") or profile not in PLATFORMS:
        raise SystemExit(__doc__)
    for panel in build(profile, part):
        simulate(panel, sys.argv[3] if sys.argv[3:] else f"data/models/{profile}.mimik")
        print("built", panel)
