"""Sequel II CLR and HiFi reads from one Drosophila cross against transferred simulators."""

import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Lock
from pathlib import Path
from statistics import mean, pstdev
from tempfile import mkdtemp

import pysam

from acquire import DATA, acquire
from competitors import train
from metrics import alignments, reads
from run import measure

ARMS = "chr2L", "chr2R", "chr3L", "chr3R", "chr4", "chrX"
A4 = {f"CM01054{i}.1": f"A4_{arm}" for i, arm in enumerate(("X", "2L", "2R", "3L", "3R", "4"), 1)}
MAPPING = Lock()  # one 280 Mb index in memory at a time


def load(root):
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        return {r.name: r.sequence for r in f}


def simulate(folder, tool, seed, target, size):
    """Quantity and length moments follow the real sample. Error behaviour is not fitted to it."""
    if tool == "pbsim":
        model = Path(os.environ["CONDA_PREFIX"]) / "data/ERRHMM-SEQUEL.model"
        depth = target["bases"] / size
        measure(folder, ["pbsim", "--strategy", "wgs", "--method", "errhmm", "--errhmm", str(model), "--genome",
                         "../ref.fa", "--depth", f"{depth:.6f}", "--length-mean", str(round(target["mean"])),
                         "--length-sd", str(round(target["sd"])), "--length-max", str(target["max"]),
                         "--seed", str(seed)], "stdout.log", "generate")
        with (folder / "reads.fq").open("w") as out:
            for path in sorted(folder.glob("sd_*.fq.gz")):
                with pysam.FastxFile(str(path)) as records:
                    for r in records:
                        print(r, file=out)
    else:
        binary = Path(os.environ["CONDA_PREFIX"]).parent / "competitors/bin/cycsim"
        measure(folder, [str(binary), "sim", "-t", "1", "-s", str(seed), "-D", str(target["bases"]),
                         "-o", "truth.bam", "../training/model", "../ref.fa"], "stdout.log", "generate")
        measure(folder, ["samtools", "fastq", "-n", "truth.bam"], "reads.fq", "convert")


def job(root, name, preset, tool, seed, target):
    folder = root / name
    folder.mkdir()
    ref = load(root)
    if tool:
        simulate(folder, tool, seed, target, sum(map(len, ref.values())))
    else:
        (folder / "reads.fq").write_bytes((DATA / f"dmel-{name.split('-')[1]}.fastq").read_bytes())
    summary = reads([folder / "reads.fq"])
    with MAPPING:
        measure(folder, ["minimap2", "-t", "2", "-ax", preset, "../ref.fa", "reads.fq"], "map.sam", "map")
    row = dict(**summary, **alignments(folder / "map.sam", ref))
    if row["counts"]["primary"] != row["reads"]:
        raise ValueError(f"lost reads in {folder}")
    parents = Counter()
    with pysam.AlignmentFile(str(folder / "map.sam")) as sam:
        for r in sam:
            if not (r.is_unmapped or r.is_secondary or r.is_supplementary):
                parents["A4" if r.reference_name.startswith("A4_") else "ISO1"] += 1
    row["parents"] = parents
    (folder / "metrics.json").write_text(json.dumps(row))
    return name, row


def block_interval(path, size=25, repeats=1000):
    """Bootstrap pooled identity over spot blocks, the independent sampling unit within a run."""
    order, table = {}, {}
    with pysam.FastxFile(str(path / "reads.fq")) as f:
        for i, r in enumerate(f):
            order[r.name] = i // size
    with pysam.AlignmentFile(str(path / "map.sam")) as sam:
        for r in sam:
            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue
            n = sum(r.get_cigar_stats()[0][i] for i in (0, 1, 2, 7, 8))
            cell = table.setdefault(order[r.query_name], [0, 0])
            cell[0] += n - r.get_tag("NM")
            cell[1] += n
    rng, cells = random.Random(42), list(table.values())
    draws = sorted(sum(x[0] for x in s) / sum(x[1] for x in s)
                   for s in (rng.choices(cells, k=len(cells)) for _ in range(repeats)))
    return len(cells), draws[int(0.025 * repeats)], draws[int(0.975 * repeats)]


def main():
    items = acquire()
    root = Path(mkdtemp(prefix="sequel-", dir="data"))
    print(root, flush=True)
    with pysam.FastxFile(str(DATA / "dm6.fa.gz")) as f, (root / "ref.fa").open("w") as out:
        for r in f:
            if r.name in ARMS:
                print(f">{r.name}\n{r.sequence.upper()}", file=out)
        with pysam.FastxFile(str(DATA / "dmel-a4.fa.gz")) as maternal:
            for r in maternal:
                if r.name in A4:
                    print(f">{A4[r.name]}\n{r.sequence.upper()}", file=out)
    env = Path(os.environ["CONDA_PREFIX"]).parent / "competitors"
    os.environ["PATH"] += os.pathsep + str(env / "bin")
    train(root, "map-hifi", next(i for i in items if i["group"] == "HG005" and "ONT" not in i["file"]))
    target = {}
    for mode in ("clr", "hifi"):
        with pysam.FastxFile(str(DATA / f"dmel-{mode}.fastq")) as f:
            n = [len(r.sequence) for r in f]
        target[mode] = dict(bases=sum(n), mean=mean(n), sd=pstdev(n), max=max(n))
    jobs = [("real-clr", "map-pb", None, 0), ("real-hifi", "map-hifi", None, 0)]
    for seed in (11, 23):
        jobs += [(f"pbsim-clr-{seed}", "map-pb", "pbsim", seed), (f"cycsim-hifi-{seed}", "map-hifi", "cycsim", seed)]
    with ProcessPoolExecutor(2) as pool:
        futures = [pool.submit(job, root, *j, target["clr" if j[1] == "map-pb" else "hifi"]) for j in jobs]
        rows = dict(f.result() for f in futures)
    intervals = {name: block_interval(root / name) for name in ("real-clr", "real-hifi")}
    (root / "intervals.json").write_text(json.dumps(intervals))
    print(intervals)
    for name, r in sorted(rows.items()):
        c, d = r["counts"], r["details"]
        print(name, "reads", r["reads"], "n50", r["n50"], "L%", r["lengths"], "\n  unmapped", c["unmapped"], "clipped", c["clipped_reads"],
              "split", d["flags"]["split_alignment"], "identity", round(r["identity"], 4), "small events", round(r["small_event_identity"], 4), dict(r["parents"]), "per-read", r["identities"],
              "\n  sub/ins/del", [round(c[k] / c["aligned"], 5) for k in ("sub", "ins", "del")],
              "run error", round(d["run_error"], 3), "balanced", round(d["balanced_run_error"], 3),
              "perfect", c["perfect_full"], "Q", round(r["mean_phred"], 1), "levels", len(r["qualities"]))


if __name__ == "__main__":
    main()
