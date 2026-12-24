"""Three Illumina models trained on the same HG005 reads and transferred to HG002, 2x250."""

import json
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import median
from subprocess import CalledProcessError
from tempfile import mkdtemp

import pysam

from acquire import DATA, acquire
from development import evaluate, extract, hg_mask, prepare
from metrics import reads
from report import discrepancies
from run import measure

PAIRS, CYCLES = 5000, 249


def inserts(path):
    """Robust location and scale of proper-pair inserts in the training sample."""
    with pysam.AlignmentFile(str(path)) as bam:
        sizes = [r.template_length for r in bam if r.is_proper_pair and r.template_length > 0
                 and r.mapping_quality >= 20 and not r.is_secondary and not r.is_supplementary]
    centre = median(sizes)
    return round(centre), round(1.4826 * median(abs(s - centre) for s in sizes))


# InSilicoSeq 2.0.1 needs an alias NumPy 2 removed, then hides the error and exits zero.
ISS = ("import numpy; numpy.linalg.linalg = numpy.linalg; from iss import bam; "
       "bam.to_model('train.bam', 'iss')")


def train(folder, source, env):
    """Resumable. Every product is checked because an exit status alone is not reliable."""
    folder.mkdir(exist_ok=True)
    adapter = env / "additional/etc/reseq/adapters/TruSeq_single"
    reseq = [str(env / "additional/bin/reseq"), "illuminaPE", "-j", "2"]
    if not (folder / "train.bam.bai").exists():
        seq = json.loads((DATA / "training.json").read_text())["dna"].upper()
        (folder / "train.fa").write_text(f">chr\n{seq}\n")
        extract(source, folder, True)
        (folder / "fq").mkdir(exist_ok=True)
        for mate in (0, 1):
            shutil.copyfile(folder / f"g0-{mate}.fq", folder / f"fq/hg005_{mate + 1}.fq")
        # Shared alignment, so no tool benefits from the vendor's original mapping.
        measure(folder, "minimap2 -t 2 --MD -ax sr train.fa g0-0.fq g0-1.fq".split(), "train.sam", "align")
        # Hard-clipped supplementary records would shorten every InSilicoSeq read.
        measure(folder, "samtools view -b -F 2304 -o primary.bam train.sam".split(), "view.txt", "primary")
        measure(folder, "samtools sort -o train.bam primary.bam".split(), "sort.txt", "sort")
        measure(folder, "samtools index train.bam".split(), "index.txt", "index")
    for product, label, cmd in [
        ("artR2.txt", "art", "art_profiler_illumina art fq fq 1".split()),
        ("iss.npz", "iss", [str(env / "competitors/bin/python"), "-c", ISS]),
        ("reseq", "reseq-train", [*reseq, "-b", "train.bam", "-r", "train.fa", "--statsOnly", "-S", "reseq",
                                  "--adapterFile", f"{adapter}.fa", "--adapterMatrix", f"{adapter}.mat"]),
        # Otherwise the first simulation silently pays for this fit.
        ("reseq.ipf", "reseq-fit", [*reseq, "-s", "reseq", "-R", "train.fa", "--stopAfterEstimation"]),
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
    elif tool == "iss":
        cmd = [str(env / "competitors/bin/iss"), "generate", "--model", "../training/iss.npz", "--genomes", "../ref.fa",
               "--seed", seed, "--cpus", "1", "--n_reads", str(2 * PAIRS), "--output", "r"]
        files = ["r_R1.fastq", "r_R2.fastq"]
    else:
        cmd = [str(env / "additional/bin/reseq"), "illuminaPE", "-j", "1", "-s", "../training/reseq", "-R", "../ref.fa",
               "-1", "r1.fq", "-2", "r2.fq", "--numReads", str(PAIRS), "--seed", seed]
        files = ["r1.fq", "r2.fq"]
    measure(folder, cmd, "sim.txt", "generate")
    return files


def numeric(table):
    """JSON turns integer histogram keys into strings. Restore them for distances."""
    return {int(k) if k.lstrip("-").isdigit() else k: v for k, v in table.items()}


def check(summary):
    """A tool can deliver the requested count with truncated reads and still exit zero."""
    if summary["lengths"]["50"] != CYCLES or abs(summary["reads"] - 2 * PAIRS) > 0.05 * 2 * PAIRS:
        raise ValueError(f"unmatched workload, {summary['reads']} reads of median {summary['lengths']['50']}")


def job(root, name, tool, seed, size, env):
    folder = root / name
    folder.mkdir(exist_ok=True)
    if (folder / "metrics.json").exists():
        return name, json.loads((folder / "metrics.json").read_text(), object_hook=numeric)
    try:
        files = generate(folder, tool, seed, size, env) if tool else ["r1.fq", "r2.fq"]
    except CalledProcessError as error:
        # Keep a crash as a result. Other tools can still be compared.
        (folder / "failed.json").write_text(json.dumps(dict(exit=error.returncode)))
        return name, None
    if tool:
        check(reads([folder / f for f in files]))
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        ref = {r.name: r.sequence for r in f}
    evaluate(folder, files, "sr", ref, (), hg_mask(ref))
    return name, json.loads((folder / "metrics.json").read_text(), object_hook=numeric)


def split_flowcells(root, source):
    """At most PAIRS shuffled complete pairs per physical flowcell."""
    folder = root / "source"
    folder.mkdir()
    extract(source, folder, True)
    chosen = defaultdict(list)
    with pysam.FastxFile(str(folder / "g0-0.fq")) as a, pysam.FastxFile(str(folder / "g0-1.fq")) as b:
        for pair in zip(a, b, strict=True):
            flow = "-".join(pair[0].name.split(":")[0:3:2])
            if len(chosen[flow]) < PAIRS:
                chosen[flow].append(tuple(map(str, pair)))
    for flow, pairs in chosen.items():
        (root / flow).mkdir()
        for mate, records in enumerate(zip(*pairs), 1):
            (root / flow / f"r{mate}.fq").write_text("\n".join(records) + "\n")
    return sorted(chosen)


def main():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    acquire()
    # Pass an existing directory to resume. Finished models and scores are reused.
    root = Path(sys.argv[1] if len(sys.argv) > 1 else mkdtemp(prefix="illumina-", dir="data")).resolve()
    print(root, flush=True)
    env = Path(os.environ["CONDA_PREFIX"]).parent
    training = root / "training"
    if not (root / "ref.fa.sa").exists():
        prepare(root, 20)
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
    size = train(training, DATA / "HG005-pe250.bam", env)
    if (root / "flowcells.json").exists():
        flows = json.loads((root / "flowcells.json").read_text())
    else:
        flows = split_flowcells(root, DATA / "HG002-pe250.bam")
        (root / "flowcells.json").write_text(json.dumps(flows))
    jobs = [(f, None, None) for f in flows] + [(f"{t}-{s}", t, s) for t in ("art", "iss", "reseq") for s in ("11", "23")]
    with ProcessPoolExecutor(2) as pool:
        rows = dict(f.result() for f in [pool.submit(job, root, *j, size, env) for j in jobs])
    failed = sorted(k for k, v in rows.items() if v is None)
    rows = {k: v for k, v in rows.items() if v is not None}
    print("failed", failed)
    real = [discrepancies(rows[a], rows[b]) for a, b in combinations(flows, 2)]
    table = dict(real={k: sorted(r[k] for r in real) for k in real[0]})
    for tool in ("art", "iss", "reseq"):
        if any(k.startswith(tool) for k in failed):
            continue
        # Average seeds within a flowcell first. Seeds are not independent evidence.
        gaps = [[discrepancies(rows[f"{tool}-{s}"], rows[f]) for s in ("11", "23")] for f in flows]
        table[tool] = {k: sorted(sum(g[k] for g in pair) / 2 for pair in gaps) for k in real[0]}
    (root / "gaps.json").write_text(json.dumps(table, indent=1))
    print("training insert", size)
    for name, r in rows.items():
        e, n = r["masked"]["categories"]["clean"]
        c = r["counts"]
        print(name.ljust(18), r["reads"], f"id {r['identity']:.5f} clean sub {1e6 * e / n:.0f}/Mb ins {1e6 * c['ins'] / c['aligned']:.0f}/Mb",
              f"del {1e6 * c['del'] / c['aligned']:.0f}/Mb Q30 {r['q30']:.3f} r {r['neighbour_r']:.2f} unmapped {c.get('unmapped', 0)}",
              f"insert {r['details']['insert'].get(10)}/{r['details']['insert'].get(50)}/{r['details']['insert'].get(90)}",
              f"depth1k cv {r['details']['depth'][1000]['sd'] / r['details']['depth'][1000]['mean']:.2f}")
    for k in real[0]:
        print(k.ljust(30), {t: (round(v[k][0], 4), round(median(v[k]), 4), round(v[k][-1], 4)) for t, v in table.items()})


if __name__ == "__main__":
    main()
