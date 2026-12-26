"""HG002 panels on three 1 Mb windows for every platform. Competitors learn from the reads Mimik learns from.
PROFILE:HG004 builds the same panel from another sample.

python benchmark/windows.py PROFILE[:SAMPLE] ...
"""

import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from subprocess import CalledProcessError

import pysam

from acquire import DATA, REGISTRY, digest
from development import evaluate
from regions import preset_of, ROOT as TRAINED, truth
from run import measure
from score import PANELS, publish
from workload import check

DEPTH, PAIRS = 10, 20000
CYCSIM_BASES = 120e6  # its training needs about 35 bytes per base, and more than 6 GB is not available


def run_of(name, item, illumina):
    if "flowcell" in item and not illumina:
        return item["flowcell"]
    return "-".join(name.split(":")[2:4]) if illumina else name.split("/")[0]


def real(item, illumina):
    """Molecules that lie inside a window, by sequencing run. Simulators also place reads inside."""
    out, mates = defaultdict(list), {}
    with pysam.AlignmentFile(str(DATA / item["file"])) as bam:
        spans = {c: (int(a) - 1, int(b)) for c, a, b in (r.replace(":", "-").split("-") for r in item["region"].split())}
        for r in bam:
            if r.is_secondary or r.is_supplementary or r.is_unmapped or r.is_duplicate or r.query_qualities is None:
                continue
            lo, hi = spans[r.reference_name]
            if r.reference_start < lo or r.reference_end > hi:
                continue
            text = f"@{r.query_name}\n{r.get_forward_sequence()}\n+\n{pysam.array_to_qualitystring(r.get_forward_qualities())}\n"
            run = run_of(r.query_name, item, illumina)
            if not illumina:
                out[run].append((text,))
            elif (mate := mates.pop(r.query_name, None)) is None:
                mates[r.query_name] = r.is_read2, text
            elif mate[0] != r.is_read2:
                out[run].append((mate[1], text) if r.is_read2 else (text, mate[1]))
    return out


def full_pairs(source, out, cycles):
    """Pairs of native length, cut to equal length. InSilicoSeq copies the length of whichever read it meets."""
    out.mkdir(exist_ok=True)
    if (out / "train_2.fq").exists():
        return
    with pysam.FastxFile(str(source / "train_1.fq")) as f:
        size = Counter(len(r.sequence) for r, _ in zip(f, range(5000))).most_common(1)[0][0]
    size = min(size, cycles)  # the test reads may be a cycle shorter
    with pysam.FastxFile(str(source / "train_1.fq")) as a, pysam.FastxFile(str(source / "train_2.fq")) as b, \
            (out / "train_1.fq").open("w") as x, (out / "train_2.fq").open("w") as y:
        for pair in zip(a, b):
            if min(len(r.sequence) for r in pair) >= size:
                for r, o in zip(pair, (x, y)):
                    o.write(f"@{r.name}\n{r.sequence[:size]}\n+\n{r.quality[:size]}\n")


def learn(folder, profile, env, cycles):
    """Competitor models from Mimik's own training reads."""
    source = TRAINED / profile
    folder.mkdir(exist_ok=True)
    for name in ("ref.fa", "train_1.fq", "train_2.fq"):
        if (source / name).exists() and not (folder / name).exists():
            (folder / name).symlink_to((source / name).resolve())
    if preset_of(profile) == "sr":
        from illumina import ISS, inserts
        full_pairs(source, folder / "fq", cycles)
        if not (folder / "train.bam.bai").exists():
            measure(folder, "minimap2 -t 2 --MD -ax sr ref.fa fq/train_1.fq fq/train_2.fq".split(), "train.sam", "align")
            # Hard-clipped supplementary records would shorten every InSilicoSeq read.
            measure(folder, "samtools view -b -F 2304 -o primary.bam train.sam".split(), "view.txt", "primary")
            measure(folder, "samtools sort -m 512M -o train.bam primary.bam".split(), "sort.txt", "sort")
            measure(folder, "samtools index train.bam".split(), "index.txt", "index")
            (folder / "train.sam").unlink()
            (folder / "primary.bam").unlink()
        jobs = [("artR2.txt", "art", "art_profiler_illumina art fq fq 1".split()),
                ("iss.npz", "iss", [str(env / "competitors/bin/python"), "-c", ISS])]
    else:
        inserts = None
        if not (folder / "train.sam").exists():
            preset = preset_of(profile)
            measure(folder, ["minimap2", "-t", "2", "-ax", preset, "ref.fa", "train_1.fq"], "all.sam", "align")
            with pysam.FastxFile(str(folder / "train_1.fq")) as f:
                share = CYCSIM_BASES / sum(len(r.sequence) for r in f)
            # A random part of the reads if there are too many.
            measure(folder, ["samtools", "view", "-h", *(["-s", f"{42 + share:.4f}"] if share < 1 else []), "all.sam"], "train.sam", "share")
            (folder / "all.sam").unlink()
        kind = "nanopore" if profile.startswith("ont") else "hifi"
        jobs = [("model", "cycsim", [str(env / "competitors/bin/cycsim"), "train", "-r", kind, "-k", "7", "-t", "1",
                                     "-o", "model", "train.sam", "ref.fa"])]
        if kind == "nanopore":
            if not (folder / "train.paf").exists():
                measure(folder, ["minimap2", "-t", "2", "-c", "-x", "map-ont", "ref.fa", "train_1.fq"], "train.paf", "paf")
            args = ["--reference", "ref.fa", "--reads", "train_1.fq", "--alignment", "train.paf", "--max_alignments", "2000"]
            jobs += [("error.model", "badread-error", ["badread", "error_model", *args]),
                     ("qscore.model", "badread-qscore", ["badread", "qscore_model", *args])]
    for product, label, cmd in jobs:
        if not (folder / product).exists():
            out = product if product.endswith(".model") else label + ".out"
            try:
                measure(folder, cmd, out, label)
            except CalledProcessError:
                # Its simulations then fail and are reported as such. InSilicoSeq cannot learn binned qualities.
                print(label, "could not learn from these reads", flush=True)
                continue
        if not (folder / product).stat().st_size:
            raise ValueError(f"{label} produced no model")
    return inserts(folder / "train.bam") if inserts else None


def moments(profile):
    """Read length and identity moments of the training reads for Badread, which takes them as options."""
    lengths, identity = [], []
    with pysam.AlignmentFile(str(TRAINED / profile / "train.bam")) as bam:
        for r in bam:
            if not (r.is_secondary or r.is_supplementary or r.is_unmapped):
                lengths.append(r.query_length)
                n = sum(r.get_cigar_stats()[0][i] for i in (0, 1, 2, 7, 8))
                identity.append(100 * (1 - r.get_tag("NM") / n))
    def stats(x):
        m = sum(x) / len(x)
        return m, (sum((v - m) ** 2 for v in x) / len(x)) ** 0.5
    return stats(lengths), stats(identity), max(identity)


def simulate(folder, profile, tool, seed, bases, cycles, insert, env, pairs, contigs):
    if tool == "cycsim":
        measure(folder, [str(env / "competitors/bin/cycsim"), "sim", "-t", "1", "-s", seed, "-D", str(bases), "-o",
                         "truth.bam", "../training/model", "../ref.fa"], "sim.txt", "generate")
        measure(folder, ["samtools", "fastq", "-n", "truth.bam"], "reads.fq", "convert")
        return ["reads.fq"]
    if tool == "badread":
        (mean, sd), (idm, ids), top = moments(profile)
        measure(folder, ["badread", "simulate", "--reference", "../ref.fa", "--quantity", str(bases), "--seed", seed,
                         "--error_model", "../training/error.model", "--qscore_model", "../training/qscore.model",
                         "--length", f"{mean:.0f},{sd:.0f}", "--identity", f"{idm:.2f},{min(99.99, top):.2f},{ids:.2f}"],
                "reads.fq", "generate")
        return ["reads.fq"]
    mean, sd = map(str, insert)
    if tool == "art":
        profiles = sorted(p.name for p in (folder.parent / "training").glob("art*R[12].txt"))
        # ART counts reads per sequence, so unequal chromosomes need a depth instead.
        amount = ["-c", str(pairs // len(contigs))] if len(set(contigs)) == 1 else ["-f", f"{2 * pairs * cycles / sum(contigs):.4f}"]
        measure(folder, ["art_illumina", "-1", f"../training/{profiles[0]}", "-2", f"../training/{profiles[1]}", "-i",
                         "../ref.fa", "-p", "-l", str(cycles), *amount, "-m", mean, "-s", sd, "-rs", seed,
                         "-na", "-o", "r"], "sim.txt", "generate")
        return ["r1.fq", "r2.fq"]
    measure(folder, [str(env / "competitors/bin/iss"), "generate", "--model", "../training/iss.npz", "--genomes",
                     "../ref.fa", "--seed", seed, "--cpus", "1", "--n_reads", str(2 * pairs), "--fragment-length", mean,
                     "--fragment-length-sd", sd, "--output", "r"], "sim.txt", "generate")
    return ["r_R1.fastq", "r_R2.fastq"]


def compete(root, profile, preset, ref, mask, bases, cycles, pairs, env):
    # Panels of one platform share the models that competitors learned.
    if not (root / "training").exists():
        (TRAINED / profile / "competitors").mkdir(exist_ok=True)
        (root / "training").symlink_to(TRAINED / profile / "competitors")
    insert = learn(root / "training", profile, env, cycles)
    if preset == "sr":
        # Competitors cannot write longer reads than they learned from, so then every tool writes that length.
        with pysam.FastxFile(str(root / "training/fq/train_1.fq")) as f:
            cycles = min(cycles, len(next(f).sequence))
    wanted = dict(cycles=cycles, pairs=pairs) if preset == "sr" else dict(bases=bases)
    names, failed = [], []
    for tool in ("art", "iss") if preset == "sr" else ("badread", "cycsim") if profile.startswith("ont") else ("cycsim",):
        for seed in ("11", "23"):
            name = f"{tool}-{seed}"
            folder = root / name
            folder.mkdir(exist_ok=True)
            try:
                if (folder / "metrics.json").exists():
                    check(f"{root.name}/{name}", json.loads((folder / "metrics.json").read_text()), wanted)
                else:
                    evaluate(folder, simulate(folder, profile, tool, seed, bases, cycles, insert, env, pairs, [len(s) for s in ref.values()]), preset, ref, (), mask, wanted=wanted)
                names.append(name)
            except CalledProcessError as error:
                print(name, "failed", error.returncode, flush=True)
                failed.append(name)
    return names, failed, insert, cycles


def again(profile):
    """The GRCh37 panel of HG002 with competitors that learn from Mimik's present training reads."""
    from development import hg_mask
    old, root = PANELS / profile, PANELS / f"{profile}-38"
    root.mkdir(parents=True, exist_ok=True)
    info = json.loads((old / "panel.json").read_text())
    for source in [*old.glob("ref.fa*"), *(old / run for run in info["real"])]:
        if not (root / source.name).exists():
            (root / source.name).symlink_to(source)
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        ref = {r.name: r.sequence for r in f}
    bases = 2 * info["pairs"] * info["cycles"]
    names, failed, insert, cycles = compete(root, profile, info["preset"], ref, hg_mask(ref), bases, info["cycles"], info["pairs"],
                                    Path(os.environ["CONDA_PREFIX"]).parent)
    publish(root, info["preset"], info["real"], names, failed=failed, masked=True, pairs=info["pairs"], cycles=cycles, insert=insert)


def build(profile, sample="HG002"):
    registry = json.loads(REGISTRY.read_text())["development"]
    windows = [dict(i, dna=json.loads((DATA / i["file"]).read_text())["dna"]) for i in registry if i["file"].startswith("test-chr")]
    items = [i for i in registry if i.get("profile") == profile and i["sample"] == sample]
    env = Path(os.environ["CONDA_PREFIX"]).parent
    illumina = preset_of(profile) == "sr"
    preset = preset_of(profile)
    root = PANELS / f"{profile}-{38 if sample == 'HG002' else sample}"
    root.mkdir(parents=True, exist_ok=True)
    (root / "ref.fa").write_text("".join(f">{w['chrom']}\n{w['dna']}\n" for w in windows))
    mask = truth(sample, windows)
    (root / "mask.bin").write_bytes(b"".join(bytes(mask[w["chrom"]]) for w in windows))
    ref = {w["chrom"]: w["dna"] for w in windows}
    bases = DEPTH * sum(map(len, ref.values()))
    runs = {}
    for item in items:
        if digest(DATA / item["file"]) != item["sha256"]:
            raise ValueError(f"corrupt {item['file']}")
        for run, reads in real(item, illumina).items():
            random.Random(42).shuffle(reads)
            total = keep = 0
            while keep < len(reads) and (keep < PAIRS if illumina else total < bases):
                total += len(reads[keep][0].split("\n")[1])
                keep += 1
            if illumina and keep < PAIRS // 2:
                continue
            runs[run] = reads[:keep], total
    cycles = len(next(iter(runs.values()))[0][0][0].split("\n")[1]) if illumina else 0
    yield_ = min(bases, round(sum(t for _, t in runs.values()) / len(runs)))
    if illumina:
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
    for run, (reads, _) in runs.items():
        folder = root / run
        if (folder / "metrics.json").exists():
            continue
        folder.mkdir(exist_ok=True)
        files = [f"r{i + 1}.fq" for i in range(len(reads[0]))]
        for name, records in zip(files, zip(*reads)):
            (folder / name).write_text("".join(records))
        evaluate(folder, files, preset, ref, (), mask, wanted=None)
    names, failed, insert, cycles = compete(root, profile, preset, ref, mask, yield_, cycles, PAIRS, env)
    publish(root, preset, sorted(runs), names, failed=failed, masked=True, target=dict(bases=yield_), pairs=PAIRS,
            cycles=cycles, insert=insert)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        again(name) if name.startswith("hiseq") else build(*name.split(":"))
