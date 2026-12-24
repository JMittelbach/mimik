"""HiSeq 2500 panel. Models trained on HG005 and transferred to HG002, 2x250."""

import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from subprocess import CalledProcessError

import pysam

from acquire import DATA, acquire
from development import evaluate, extract, hg_mask, prepare
from metrics import reads
from run import measure
from score import PANELS, publish

PAIRS, CYCLES, TRAINING = 5000, 249, 50000


def full_length(folder):
    """Shuffled pairs with both mates complete, cut to one cycle count for every tool and sample."""
    with pysam.FastxFile(str(folder / "g0-0.fq")) as a, pysam.FastxFile(str(folder / "g0-1.fq")) as b:
        for pair in zip(a, b, strict=True):
            if min(len(r.sequence) for r in pair) >= CYCLES:
                yield tuple(f"@{r.name}\n{r.sequence[:CYCLES]}\n+\n{r.quality[:CYCLES]}\n" for r in pair)


def inserts(path):
    """Robust location and scale of inserts in the training sample. The aligner's proper flag would drop
    fragments above about 800 bases, so pairs only need to face each other."""
    with pysam.AlignmentFile(str(path)) as bam:
        sizes = [r.template_length for r in bam if 0 < r.template_length <= 3000 and not r.is_reverse
                 and r.mate_is_reverse and r.mapping_quality >= 20 and not r.is_secondary and not r.is_supplementary]
    centre = median(sizes)
    return round(centre), round(1.4826 * median(abs(s - centre) for s in sizes))


# InSilicoSeq 2.0.1 needs an alias NumPy 2 removed, then hides the error and exits zero.
ISS = ("import numpy; numpy.linalg.linalg = numpy.linalg; from iss import bam; "
       "bam.to_model('train.bam', 'iss')")


def train(folder, source, env):
    """Resumable. Every product is checked because an exit status alone is not reliable."""
    folder.mkdir(exist_ok=True)
    if not (folder / "train.bam.bai").exists():
        seq = json.loads((DATA / "training.json").read_text())["dna"].upper()
        (folder / "train.fa").write_text(f">chr\n{seq}\n")
        extract(source, folder, True)
        (folder / "fq").mkdir(exist_ok=True)
        chosen = [p for p, _ in zip(full_length(folder), range(TRAINING))]
        for mate, records in enumerate(zip(*chosen), 1):
            (folder / f"fq/hg005_{mate}.fq").write_text("".join(records))
        # Shared alignment, so no tool benefits from the vendor's original mapping.
        measure(folder, "minimap2 -t 2 --MD -ax sr train.fa fq/hg005_1.fq fq/hg005_2.fq".split(), "train.sam", "align")
        # Hard-clipped supplementary records would shorten every InSilicoSeq read.
        measure(folder, "samtools view -b -F 2304 -o primary.bam train.sam".split(), "view.txt", "primary")
        measure(folder, "samtools sort -o train.bam primary.bam".split(), "sort.txt", "sort")
        measure(folder, "samtools index train.bam".split(), "index.txt", "index")
    for product, label, cmd in [
        ("artR2.txt", "art", "art_profiler_illumina art fq fq 1".split()),
        ("iss.npz", "iss", [str(env / "competitors/bin/python"), "-c", ISS]),
    ]:
        if not (folder / product).exists():
            measure(folder, cmd, label + ".out", label)
        if not (folder / product).stat().st_size:
            raise ValueError(f"{label} produced no model")
    size = inserts(folder / "train.bam")
    (folder / "training.json").write_text(json.dumps(dict(insert=size)))
    return size


def generate(folder, tool, seed, size, env):
    mean, sd = map(str, size)
    if tool == "art":
        profiles = sorted(p.name for p in (folder.parent / "training").glob("art*R[12].txt"))
        if len(profiles) != 2:
            raise ValueError(f"unexpected ART profiles {profiles}")
        cmd = ["art_illumina", "-1", f"../training/{profiles[0]}", "-2", f"../training/{profiles[1]}", "-i", "../ref.fa",
               "-p", "-l", str(CYCLES), "-c", str(PAIRS), "-m", mean, "-s", sd, "-rs", seed, "-na", "-o", "r"]
        files = ["r1.fq", "r2.fq"]
    else:
        cmd = [str(env / "competitors/bin/iss"), "generate", "--model", "../training/iss.npz", "--genomes", "../ref.fa",
               "--seed", seed, "--cpus", "1", "--n_reads", str(2 * PAIRS),
               "--fragment-length", mean, "--fragment-length-sd", sd, "--output", "r"]
        files = ["r_R1.fastq", "r_R2.fastq"]
    measure(folder, cmd, "sim.txt", "generate")
    return files


def check(summary):
    """A tool can deliver the requested count with truncated reads and still exit zero."""
    if summary["lengths"]["50"] != CYCLES or abs(summary["reads"] - 2 * PAIRS) > 0.05 * 2 * PAIRS:
        raise ValueError(f"unmatched workload, {summary['reads']} reads of median {summary['lengths']['50']}")


def job(root, name, tool, seed, size, env):
    folder = root / name
    folder.mkdir(exist_ok=True)
    if (folder / "metrics.json").exists():
        return name, True
    try:
        files = generate(folder, tool, seed, size, env) if tool else ["r1.fq", "r2.fq"]
    except CalledProcessError as error:
        # Keep a crash as a result. Other tools can still be compared.
        (folder / "failed.json").write_text(json.dumps(dict(exit=error.returncode)))
        return name, False
    if tool:
        check(reads([folder / f for f in files]))
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        ref = {r.name: r.sequence for r in f}
    evaluate(folder, files, "sr", ref, (), hg_mask(ref))
    return name, True


def split_flowcells(root, source):
    """At most PAIRS shuffled complete pairs per physical flowcell."""
    folder = root / "source"
    folder.mkdir(exist_ok=True)
    extract(source, folder, True)
    chosen = defaultdict(list)
    for pair in full_length(folder):
        flow = "-".join(pair[0][1:].split(":")[0:3:2])
        if len(chosen[flow]) < PAIRS:
            chosen[flow].append(pair)
    for flow, pairs in chosen.items():
        (root / flow).mkdir(exist_ok=True)
        for mate, records in enumerate(zip(*pairs), 1):
            (root / flow / f"r{mate}.fq").write_text("".join(records))
    return sorted(chosen)


def main():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    acquire()
    # Fixed location. Finished models and scores are reused after an interruption.
    root = PANELS / "hiseq-2500"
    root.mkdir(parents=True, exist_ok=True)
    env = Path(os.environ["CONDA_PREFIX"]).parent
    training = root / "training"
    if not (root / "ref.fa.sa").exists():
        prepare(root, 20)
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
    size = train(training, DATA / "HG005-pe250-novo.bam", env)
    if (root / "flowcells.json").exists():
        flows = json.loads((root / "flowcells.json").read_text())
    else:
        flows = split_flowcells(root, DATA / "HG002-pe250.bam")
        (root / "flowcells.json").write_text(json.dumps(flows))
    tools = [f"{t}-{s}" for t in ("art", "iss") for s in ("11", "23")]
    jobs = [(f, None, None) for f in flows] + [(t, *t.split("-")) for t in tools]
    with ProcessPoolExecutor(2) as pool:
        done = dict(f.result() for f in [pool.submit(job, root, *j, size, env) for j in jobs])
    publish(root, "sr", flows, [t for t in tools if done[t]], failed=[t for t in tools if not done[t]], pairs=PAIRS, cycles=CYCLES, insert=size, masked=True)


if __name__ == "__main__":
    main()
