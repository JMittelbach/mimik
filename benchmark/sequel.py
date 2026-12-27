"""Sequel II panels. HiFi from HG002 with known variants, then HiFi and CLR from one Drosophila cross."""

import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Lock
from pathlib import Path
from statistics import mean, pstdev

import pysam

from acquire import DATA, acquire
from competitors import train
from development import evaluate, hg_mask, prepare
from metrics import alignments, reads
from run import measure
from score import PANELS, publish
from workload import check, level

ARMS = "chr2L", "chr2R", "chr3L", "chr3R", "chr4", "chrX"
A4 = {f"CM01054{i}.1": f"A4_{arm}" for i, arm in enumerate(("X", "2L", "2R", "3L", "3R", "4"), 1)}
BLOCK = 25  # consecutive spots per stratum in the registered inputs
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
    folder.mkdir(exist_ok=True)
    if (folder / "metrics.json").exists():
        return
    ref = load(root)
    if tool:
        simulate(folder, tool, seed, target, sum(map(len, ref.values())))
    summary = reads([folder / "reads.fq"])
    check(name, summary, dict(bases=target["bases"]))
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


def human(root, training, env):
    """Every SMRT cell of HG002 is one real dataset. Simulators keep what they learned from HG005."""
    root.mkdir(parents=True, exist_ok=True)
    ref, _ = prepare(root, 20)
    if not (root / "training").exists():
        (root / "training").symlink_to(training)
    cells = {}
    with pysam.AlignmentFile(str(DATA / "HG002-sequel2-11kb.bam")) as bam:
        for r in bam:
            if not (r.is_secondary or r.is_supplementary):
                quality = pysam.array_to_qualitystring(r.get_forward_qualities())
                cells.setdefault(r.query_name.split("/")[0], []).append(f"@{r.query_name}\n{r.get_forward_sequence()}\n+\n{quality}\n")
    # One amount for every cell and tool, at most the mean yield of a cell.
    mean_yield = round(sum(len(x.split("\n")[1]) for c in cells.values() for x in c) / len(cells))
    for c in cells.values():
        random.Random(42).shuffle(c)
    cells, wanted, left = level({n: [(x,) for x in c] for n, c in cells.items()}, mean_yield, False)
    bases = wanted["bases"]
    tools = ["cycsim-11", "cycsim-23"]
    for name in [*cells, *tools]:
        folder = root / name
        folder.mkdir(exist_ok=True)
        if (folder / "metrics.json").exists():
            continue
        if name in cells:
            (folder / "reads.fq").write_text("".join(x for x, in cells[name]))
        else:
            simulate(folder, "cycsim", int(name.split("-")[1]), dict(bases=bases), len(ref["chr"]))
        evaluate(folder, ["reads.fq"], "map-hifi", ref, (), hg_mask(ref), wanted=wanted)
    publish(root, "map-hifi", sorted(cells), tools, masked=True, target=wanted, left_out=left)


def main():
    items = acquire()
    root = PANELS / "sequel2-fly"
    root.mkdir(parents=True, exist_ok=True)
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
    if not (root / "training/training.json").exists():
        train(root, "map-hifi", next(i for i in items if i["group"] == "HG005" and "ONT" not in i["file"]))
    human(PANELS / "sequel2-hifi", root / "training", env)
    target = {}
    for mode in ("clr", "hifi"):
        # Alternate spot blocks give two halves of one library, a floor on technical variation only.
        halves, n = {f"real-{mode}-0": [], f"real-{mode}-1": []}, []
        with pysam.FastxFile(str(DATA / f"dmel-{mode}.fastq")) as f:
            for i, r in enumerate(f):
                halves[f"real-{mode}-{i // BLOCK % 2}"].append((f"@{r.name}\n{r.sequence}\n+\n{r.quality}\n",))
                n.append(len(r.sequence))
        halves, wanted, _ = level(halves, sum(n) // 2, False)
        for name, records in halves.items():
            (root / name).mkdir(exist_ok=True)
            (root / name / "reads.fq").write_text("".join(x for x, in records))
        target[mode] = dict(**wanted, mean=mean(n), sd=pstdev(n), max=max(n))
    presets = dict(clr="map-pb", hifi="map-hifi")
    tools = dict(clr="pbsim", hifi="cycsim")
    real = {m: [f"real-{m}-{h}" for h in (0, 1)] for m in presets}
    simulated = {m: [f"{t}-{m}-{s}" for s in (11, 23)] for m, t in tools.items()}
    jobs = [(n, presets[m], None, 0, m) for m in presets for n in real[m]]
    jobs += [(n, presets[m], tools[m], int(n.rsplit("-", 1)[1]), m) for m in presets for n in simulated[m]]
    with ProcessPoolExecutor(2) as pool:
        for f in [pool.submit(job, root, *j, target[m]) for *j, m in jobs]:
            f.result()
    for mode, folder in (("hifi", root), ("clr", PANELS / "sequel2-clr")):
        folder.mkdir(exist_ok=True)
        if folder != root:  # one genome and one set of scored reads serve both panels
            for name in ["ref.fa", *real[mode], *simulated[mode]]:
                if not (folder / name).exists():
                    (folder / name).symlink_to(root / name)
        publish(folder, presets[mode], real[mode], simulated[mode], masked=False, target=target[mode],
                note="Real gap compares two halves of one library and understates variation between libraries")


if __name__ == "__main__":
    main()
