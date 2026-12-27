"""HG002 panels on three 1 Mb windows for every platform. Competitors learn from the reads Mimik learns from.
PROFILE:HG004 builds the same panel from another sample. PROFILE:HG001 is that of the final test. Its sources are in
final.json, and `python benchmark/windows.py fetch` downloads them. Both refuse to run before the protocol is frozen.

python benchmark/windows.py PROFILE[:SAMPLE] ...
"""

import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from subprocess import CalledProcessError

import pysam

from acquire import DATA, REGISTRY, digest, fetch
from development import evaluate
from freeze import frozen
from provenance import aside, current, sha, stamp
from regions import preset_of, ROOT as TRAINED, truth
from run import measure
from score import PANELS, publish
from workload import level

DEPTH, PAIRS = 10, 20000
FINAL, SEALED = Path(__file__).with_name("final.json"), "HG001"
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
            # The final test uses only the lanes that were sealed.
            if "lane" in item and run not in {f"{f}-{item['lane']}" for f in item["flowcells"]}:
                continue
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


def native(profile):
    """Length of most reads that a platform learns from. No tool writes longer ones. None for long reads."""
    if preset_of(profile) != "sr":
        return None
    with pysam.FastxFile(str(TRAINED / profile / "train_1.fq")) as f:
        return Counter(len(r.sequence) for r, _ in zip(f, range(5000))).most_common(1)[0][0]


def basis(root):
    """What every score of a panel depends on."""
    return {n: sha(root / n) for n in ("ref.fa", "mask.bin") if (root / n).exists()}


def reals(root, preset, runs, most, ref, mask, cap=None):
    """Scores real runs, all cut to one amount. Returns their names, the amount and why others were left out."""
    kept, wanted, left = level(runs, most, preset == "sr", cap)
    for run, why in left.items():
        print(f"{root.name}: {run} left out, {why}", flush=True)
    for run, reads in kept.items():
        folder, text = root / run, {f"r{i + 1}.fq": "".join(x) for i, x in enumerate(zip(*reads))}
        made = dict(reads={n: hashlib.sha256(t.encode()).hexdigest() for n, t in text.items()}, preset=preset, wanted=wanted, **basis(root))
        if current(folder, made):
            continue
        folder.mkdir(exist_ok=True)
        for name, records in text.items():
            (folder / name).write_text(records)
        evaluate(folder, list(text), preset, ref, (), mask, wanted=wanted, made=made)
    return sorted(kept), wanted, left


def compete(root, profile, preset, ref, mask, bases, cycles, pairs, env):
    # Panels of one platform share the models that competitors learned.
    folder, link = TRAINED / profile / "competitors", root / "training"
    if preset == "sr" and cycles < native(profile):
        # InSilicoSeq always writes the length it learned from.
        folder = folder.with_name(f"competitors-{cycles}")
    made = dict(reads={f.name: sha(f) for f in sorted((TRAINED / profile).glob("train_[12].fq"))}, cycles=cycles)
    if not current(folder, made, "made.json", ()):
        if folder.exists() and any(folder.iterdir()):
            aside(folder, "nothing tells what its models learned from")
        folder.mkdir(exist_ok=True)
        # Written first, so that learning goes on where it was interrupted.
        stamp(folder, made, ())
    if link.resolve() != folder.resolve():
        aside(link, "the competitors learn anew")
        link.symlink_to(folder)
    insert = learn(link, profile, env, cycles)
    models = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.name in ("iss.npz", "model", "error.model", "qscore.model") or p.name.startswith("art") and p.suffix == ".txt"}
    wanted = dict(cycles=cycles, pairs=pairs) if preset == "sr" else dict(bases=bases)
    names, failed = [], []
    for tool in ("art", "iss") if preset == "sr" else ("badread", "cycsim") if profile.startswith("ont") else ("cycsim",):
        for seed in ("11", "23"):
            name = f"{tool}-{seed}"
            made = dict(tool=tool, seed=seed, models=models, insert=insert, preset=preset, wanted=wanted, **basis(root))
            if current(root / name, made):
                names.append(name)
                continue
            (root / name).mkdir(exist_ok=True)
            try:
                evaluate(root / name, simulate(root / name, profile, tool, seed, bases, cycles, insert, env, pairs, [len(s) for s in ref.values()]), preset, ref, (), mask,
                         wanted=wanted, made=made)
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
    if sample == SEALED:
        frozen()
    registry = json.loads(REGISTRY.read_text())["development"]
    windows = [dict(i, dna=json.loads((DATA / i["file"]).read_text())["dna"]) for i in registry if i["file"].startswith("test-chr")]
    if sample == SEALED:
        registry += json.loads(FINAL.read_text())
    items = [i for i in registry if i.get("profile") == profile and i["sample"] == sample]
    if not items:
        raise SystemExit(f"No reads of {sample} for {profile} in datasets.json{' or final.json' if sample == SEALED else ''}")
    env = Path(os.environ["CONDA_PREFIX"]).parent
    illumina = preset_of(profile) == "sr"
    preset = preset_of(profile)
    root = PANELS / f"{profile}-{38 if sample == 'HG002' else sample}"
    root.mkdir(parents=True, exist_ok=True)
    (root / "ref.fa").write_text("".join(f">{w['chrom']}\n{w['dna']}\n" for w in windows))
    mask = truth(sample, windows)
    (root / "mask.bin").write_bytes(b"".join(bytes(mask[w["chrom"]]) for w in windows))
    ref = {w["chrom"]: w["dna"] for w in windows}
    if illumina:
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
    runs = {}
    for item in items:
        if digest(DATA / item["file"]) != item["sha256"]:
            raise ValueError(f"corrupt {item['file']}")
        for run, reads in real(item, illumina).items():
            random.Random(42).shuffle(reads)
            runs[run] = reads
    names, wanted, left = reals(root, preset, runs, PAIRS if illumina else DEPTH * sum(map(len, ref.values())), ref, mask, native(profile))
    bases, pairs = wanted.get("bases", 0), wanted.get("pairs", 0)
    tools, failed, insert, cycles = compete(root, profile, preset, ref, mask, bases, wanted.get("cycles", 0), pairs, env)
    publish(root, preset, names, tools, failed=failed, masked=True, target=dict(bases=bases), pairs=pairs, cycles=cycles, insert=insert, left_out=left)


def unseal():
    """Downloads the sources of the final test. Checksums are written down at the first download and hold from then on."""
    frozen()
    items = json.loads(FINAL.read_text())
    for item in items:
        path = DATA / item["file"]
        if not path.exists():
            fetch(item, first=True)
        item.setdefault("sha256", digest(path))
        if digest(path) != item["sha256"]:
            raise ValueError(f"corrupt {path}")
        FINAL.write_text(json.dumps(items, indent=1) + "\n")


def route(name):
    """Only the HG002 panel of HiSeq 2500 is older than the others and keeps its GRCh37 reads."""
    profile, _, sample = name.partition(":")
    again(profile) if profile.startswith("hiseq") and sample in ("", "HG002") else build(profile, sample or "HG002")


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        raise SystemExit(unseal())
    for name in sys.argv[1:]:
        route(name)
