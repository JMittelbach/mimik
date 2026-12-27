"""How good is `mimik train` on somebody's own run? One run is cut by genome into three parts that share no molecule and no
place: the first trains the simulators, the second trains the classifier, the third judges it.

half        the other half of the same run, the best that anything can reach
own         Mimik trained on the first part
shipped     the distributed model, which never saw this run
the others  competitors trained on the first part

pixi run custom PROFILE [MODEL]      the run is the held-out one of data/train/PROFILE-many
"""

import json
import os
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pysam

import realism
from provenance import aside
from regions import ROOT as TRAINED, preset_of
from run import measure
from score import PANELS, candidate, publish
from windows import compete, native, reals
from workload import genomic

SEEDS = ("11", "23")


def pieces(contigs, parts=3):
    """Equal pieces of all contigs by part. Every contig gives one piece to each part, in changing order."""
    out = {p: [] for p in range(parts)}
    for i, (name, size) in enumerate(contigs):
        for k in range(parts):
            out[(i + k) % parts].append((name, size * k // parts, size * (k + 1) // parts))
    return out


def inside(bam, places, paired):
    """Molecules that lie completely in one piece, as FASTQ. Those across a border would tie two parts together."""
    where, out, mates = defaultdict(list), defaultdict(list), {}
    for name, a, b in places:
        where[name].append((a, b))
    for r in bam.fetch(until_eof=True):
        if r.is_secondary or r.is_supplementary or r.is_unmapped or r.query_qualities is None:
            continue
        place = next(((r.reference_name, a, b) for a, b in where[r.reference_name] if a <= r.reference_start and r.reference_end <= b), None)
        text = f"@{r.query_name}\n{r.get_forward_sequence()}\n+\n{pysam.array_to_qualitystring(r.get_forward_qualities())}\n"
        if not paired:
            out[place].append((text,))
        elif (mate := mates.pop(r.query_name, None)) is None:
            mates[r.query_name] = r.is_read2, text, place
        elif mate[0] != r.is_read2:
            out[place if place == mate[2] else None].append((mate[1], text) if r.is_read2 else (text, mate[1]))
    out.pop(None, None)
    return [m for p in places for m in out[p]]


def fasta(path, places, sequence, label):
    path.write_text("".join(f">{label}{n}_{a}\n{sequence[n][a:b]}\n" for n, a, b in places))


def build(profile, model):
    paired, preset = preset_of(profile) == "sr", preset_of(profile)
    source = next(p for p in (TRAINED / f"{profile}{x}" for x in ("-judge", "-many", "")) if (p / "valid.bam").exists())
    with pysam.FastxFile(str(source / "ref.fa")) as f:
        ref = {r.name: r.sequence for r in f}
    data, good = np.frombuffer((source / "truth.bin").read_bytes(), np.uint8), {}
    for n, s in ref.items():
        good[n], data = data[:len(s)] == 1, data[len(s):]
    hidden = {n: "".join(b if k else "N" for b, k in zip(s, good[n])) for n, s in ref.items()}
    first, second, third = pieces([(n, len(s)) for n, s in ref.items()]).values()
    name = f"{profile}-own"
    train, root = TRAINED / name, PANELS / name
    for folder in (train, root):
        aside(folder, "built again")
        folder.mkdir(parents=True)
    with pysam.AlignmentFile(str(source / "valid.bam")) as bam:
        learn = inside(bam, first, paired)
    with pysam.AlignmentFile(str(source / "valid.bam")) as bam:
        rest = inside(bam, second + third, paired)
    random.Random(7).shuffle(learn)
    random.Random(7).shuffle(rest)
    fasta(train / "ref.fa", first, ref, "")
    fasta(train / "masked.fa", first, hidden, "")
    files = [f"train_{i + 1}.fq" for i in range(1 + paired)]
    for f, records in zip(files, zip(*learn)):
        (train / f).write_text("".join(records))
    measure(train, ["minimap2", "-t", "2", "-ax", preset, "ref.fa", *files], "train.sam", "map")
    measure(train, ["samtools", "sort", "-m", "512M", "-o", "train.bam", "train.sam"], "sort.txt", "sort")
    measure(train, ["samtools", "index", "train.bam"], "index.txt", "index")
    (train / "train.sam").unlink()
    platform = {"sr": "illumina", "map-ont": "nanopore"}.get(preset, "pacbio")
    measure(train, [str(Path("target/release/mimik").resolve()), "train", "--platform", platform, "--reference", "masked.fa", "--bam", "train.bam", "--output", "own.mimik", "--threads", "4"], "own.txt", "learn")
    (root / "ref.fa").write_text("")
    fasta(root / "ref.fa", second, ref, "learn_")
    with (root / "ref.fa").open("a") as f:
        f.writelines(f">judge_{n}_{a}\n{ref[n][a:b]}\n" for n, a, b in third)
    (root / "mask.bin").write_bytes(b"".join(good[n][a:b].astype(np.uint8).tobytes() for n, a, b in second + third))
    if paired:
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        target = {r.name: r.sequence for r in f}
    mask, at = {}, 0
    data = (root / "mask.bin").read_bytes()
    for n, s in target.items():
        mask[n], at = data[at:at + len(s)], at + len(s)
    runs = {"half-a": rest[::2], "half-b": rest[1::2]}
    amount = 20_000 if paired else sum(len(r[0].split("\n", 2)[1]) for r in rest) // 2
    names, wanted, left = reals(root, preset, runs, amount, target, mask, native(name))
    bases, pairs = wanted.get("bases", 0), wanted.get("pairs", 0)
    tools, failed, insert, cycles = compete(root, name, preset, target, mask, bases, wanted.get("cycles", 0), pairs, Path(os.environ["CONDA_PREFIX"]).parent)
    publish(root, preset, names, tools, failed=failed, masked=True, target=dict(bases=bases), pairs=pairs, cycles=cycles, insert=insert, left_out=left)
    info = json.loads((root / "panel.json").read_text())
    size = sum(map(len, target.values()))
    for label, file in (("own", train / "own.mimik"), ("shipped", Path(model))):
        ask = 2 * pairs * cycles * genomic(file, cycles) if paired else bases
        for seed in SEEDS:
            candidate(root, info, f"{label}-{seed}", ["m_R1.fastq.gz", "m_R2.fastq.gz"] if paired else ["m.fastq.gz"],
                      [str(Path("target/release/mimik").resolve()), "dna", "--reference", "../ref.fa", "--model", str(file.resolve()), "--coverage", f"{ask / size:.6f}", "--seed", seed, "--threads", "2",
                       "--output", "m", *(["--read-length", str(cycles)] if paired else [])])


def judge(profile):
    """The classifier learns on the second part of the genome and is judged on the third."""
    warnings.filterwarnings("ignore")
    root = PANELS / f"{profile}-own"
    info = json.loads((root / "panel.json").read_text())
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        ref = {r.name: realism.CODE[np.frombuffer(r.sequence.upper().encode(), np.uint8)] for r in f}
    data, mask, at = np.frombuffer((root / "mask.bin").read_bytes(), np.uint8), {}, 0
    for n, s in ref.items():
        mask[n], at = data[at:at + len(s)] == 1, at + len(s)
    load = lambda n: realism.load(root / n, ref, mask, info["preset"] == "sr")
    third, sizes = [n.startswith("judge_") for n in ref], [len(s) for s in ref.values()]
    real, out = load("half-a"), []
    for n in ["half-b", *info["baselines"], *sorted(p.name for p in root.glob("candidate-*"))]:
        x = load(n)
        for g in realism.GROUPS:
            out.append(dict(tool=n.removeprefix("candidate-"), features=g, **realism.tell(real, x, sizes, g, judge=third)))
        print(f"{out[-1]['tool']:12s} " + "  ".join(f"{r['features']} {r['auc']:.3f} ({r['low']:.3f} to {r['high']:.3f})" for r in out[-4:]), flush=True)
    out += [dict(tool="shuffled", features="all", **realism.tell(real, x, sizes, judge=third, shuffled=True))]
    print("shuffled", {k: round(v, 3) for k, v in out[-1].items() if k in ("auc", "low", "high")})
    (root / "custom.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    profile = sys.argv[1]
    if sys.argv[2:] != ["judge"]:
        build(profile, sys.argv[2] if sys.argv[2:] else f"data/models/{profile}.mimik")
    judge(profile)
