"""Exploratory regional comparisons. No access to sealed read data."""

import json
import os
import random
import shutil
from collections import Counter, defaultdict
from itertools import combinations
from functools import lru_cache
from pathlib import Path
from tempfile import mkdtemp

import pysam
from acquire import DATA, acquire
from downstream import assembly, polyester, quantify, remap, transcripts
from metrics import alignments, reads, mask_region
from provenance import stamp
from run import measure
from sv import call, variants
from workload import check


def prepare(root, chrom):
    seq = json.loads((DATA / f"{chrom}.json").read_text())["dna"].upper()
    (root / "ref.fa").write_text(">chr\n" + seq + "\n")
    junctions = set()
    if chrom == 1:
        shutil.copyfile(DATA / "Homo_sapiens.GRCh37.75_subset.gtf", root / "genes.gtf")
        junctions = transcripts(root, seq)
    return {"chr": seq}, junctions


@lru_cache(maxsize=2)
def truth_intervals(version):
    chrom = "20" if version==37 else "chr20"
    path=DATA/f"GRCh{version}-benchmark"
    with path.with_suffix(".bed").open() as bed:
        intervals=[(int(a),int(b)) for c,a,b,*_ in map(str.split,bed) if c==chrom]
    with path.with_suffix(".vcf").open() as stream:
        variants=[(int(p)-1,ref) for c,p,_,ref,*_ in
                  (line.split() for line in stream if not line.startswith("#")) if c==chrom]
    if not intervals or not variants:
        raise ValueError(f"missing HG002 benchmark intervals or variants for {chrom}")
    return intervals,variants


def hg_mask(ref,version=37,offset=10000000):
    return {"chr":mask_region(ref["chr"],offset,*truth_intervals(version))}


def extract(path, folder, paired):
    pending, groups, counts, seen = {}, defaultdict(list), Counter(), {}
    with pysam.AlignmentFile(path) as bam:
        for read in bam:
            counts["source"] += 1
            if read.is_secondary or read.is_supplementary or read.is_unmapped:
                counts["excluded"] += 1
                continue
            name = read.query_name
            quality = read.get_forward_qualities()
            if quality is None:
                raise ValueError(f"missing qualities in {path}")
            record = f"@{name}\n{read.get_forward_sequence()}\n+\n{pysam.array_to_qualitystring(quality)}\n"
            # Some public BAMs repeat records after a faulty merge. Collapse exact copies only.
            key = name, paired and read.is_read1
            if key in seen:
                if seen[key] != hash(record):
                    raise ValueError(f"conflicting records for {name}")
                counts["repeated_record"] += 1
                continue
            seen[key] = hash(record)
            if paired:
                if not read.is_paired or read.is_read1 == read.is_read2:
                    raise ValueError("unidentifiable paired read")
                if name not in pending:
                    pending[name] = read.is_read1, record
                    continue
                first, previous = pending.pop(name)
                if first == read.is_read1:
                    raise ValueError("two identical mate flags")
                groups["paired"].append((previous, record) if first else (record, previous))
            else:
                groups[read.get_tag("RG")].append((record,))
    counts["orphan"] = len(pending)
    for i, (rg, records) in enumerate(sorted(groups.items())):
        counts[rg] = len(records)
        random.Random(42).shuffle(records)
        for mate, stream in enumerate(zip(*records)):
            (folder / f"g{i}-{mate}.fq").write_text("".join(stream))
    (folder / "source.json").write_text(json.dumps(counts, indent=2))
    return len(groups)


def evaluate(folder, files, preset, ref, junctions, mask=None, *, wanted, made=None):
    """Scores one set of reads. `wanted` is the amount that it must hold, or None where nothing is compared. `made` tells what
    the reads were made from, for `provenance.current`."""
    summary = reads([folder / f for f in files])
    if wanted is not None:
        check(folder.name, summary, wanted)
    if preset == "splice:sr":
        quantify(folder, files)
    if preset == "sr":
        remap(folder, files, ref, mask)
    cost = measure(
        folder, ["minimap2", "-t", "2", "-ax", preset, "../ref.fa", *files], "map.sam", "map"
    )
    scores = alignments(folder / "map.sam", ref, junctions,mask)
    if scores["counts"]["primary"] != summary["reads"]:
        raise ValueError(f"lost reads in {folder}")
    row = dict(
        name=folder.name,
        depth=summary["bases"] / sum(map(len, ref.values())),
        **summary,
        **scores,
        mapping=cost,
    )
    (folder / "metrics.json").write_text(json.dumps(row))
    if made is not None:
        stamp(folder, made)
    print(folder.name, summary["reads"], scores["identity"], flush=True)
    return row


def main():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    items = acquire()
    root = Path(mkdtemp(prefix="dev-", dir="data"))
    print(root, flush=True)
    truth = [(p, n, "unknown") for p, n in variants(DATA / "truth.vcf.gz", 10000000)]
    mask = [
        (int(a) - 10000000, int(b) - 10000000)
        for chrom, a, b, *_ in map(str.split, (DATA / "truth.bed").read_text().splitlines())
        if chrom == "20"
    ]
    report = root / "report.md"
    report.write_text(
        "# Regional remapping differences\n\n"
        "| Assay | Sample A | Sample B | Absolute identity gap (pp) |\n"
        "|---|---|---|---:|\n"
    )
    for preset, platform in [
        ("splice:sr", "Illumina HiSeq 2000"),
        ("sr", "HiSeq"),
        ("map-hifi", "Revio"),
        ("map-ont", "PromethION"),
    ]:
        parent = root / preset
        parent.mkdir()
        paired = preset.endswith("sr")
        ref, junctions = prepare(parent, 1 if preset == "splice:sr" else 20)
        substitution_mask=None if preset=="splice:sr" else hg_mask(ref)
        if preset == "sr":
            measure(parent, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
        rows = []
        for item in items:
            if item.get("panel") != "development":
                continue
            if item.get("platform") != platform or item["group"] not in ("HG002", "airway"):
                continue
            folder = parent / Path(item["file"]).stem
            folder.mkdir()
            groups = extract(DATA / item["file"], folder, paired)
            for i in range(groups):
                sub = parent / f"{folder.name}-{i}"
                sub.mkdir()
                paths = sorted(folder.glob(f"g{i}-*.fq"))
                for p in paths:
                    # Bound scoring to a deterministic sample of complete molecules.
                    with p.open() as stream, (sub / p.name).open("w") as out:
                        for line_no, line in enumerate(stream):
                            if line_no >= 4 * (5000 if paired else 100):
                                break
                            out.write(line)
                rows.append(evaluate(sub, [p.name for p in paths], preset, ref, junctions, substitution_mask, wanted=None))
            if not paired:
                files = sorted(p.name for p in folder.glob("*.fq"))
                measure(
                    folder,
                    ["minimap2", "-t", "2", "-ax", preset, "../ref.fa", *files],
                    "full.sam",
                    "map",
                )
                assembly(folder, files, preset)
                call(folder, "../ref.fa", "full.sam", truth, mask)
        for seed in (11, 23):
            sub = parent / f"sim-{seed}"
            sub.mkdir()
            if preset == "sr":
                cmd = [
                    "art_illumina",
                    "-ss",
                    "HS25",
                    "-i",
                    "../ref.fa",
                    "-p",
                    "-l",
                    "150",
                    "-c",
                    "5000",
                    "-m",
                    "350",
                    "-s",
                    "35",
                    "-rs",
                    str(seed),
                    "-na",
                    "-o",
                    "short",
                ]
                measure(sub, cmd, "stdout.log", "generate")
                files, wanted = ["short1.fq", "short2.fq"], dict(cycles=150, pairs=5000)
            elif not paired:
                model, identity = (
                    ("pacbio2021", "99,100,1")
                    if preset == "map-hifi"
                    else ("nanopore2020", "90,99,5")
                )
                cmd = [
                    "badread",
                    "simulate",
                    "--reference",
                    "../ref.fa",
                    "--quantity",
                    "3x",
                    "--length",
                    "17000,8000",
                    "--seed",
                    str(seed),
                    "--error_model",
                    model,
                    "--qscore_model",
                    model,
                    "--identity",
                    identity,
                ]
                measure(sub, cmd, "long.fq", "generate")
                files, wanted = ["long.fq"], dict(bases=3 * sum(map(len, ref.values())))
            else:
                files = polyester(sub, seed)
                wanted = dict(cycles=63, pairs=sum(map(int, (sub / "requested.txt").read_text().split())))
            rows.append(evaluate(sub, files, preset, ref, junctions, substitution_mask, wanted=wanted))
        with report.open("a") as out:
            for a, b in combinations(rows, 2):
                gap = abs(a["identity"] - b["identity"]) * 100
                print(f"| {preset} | {a['name']} | {b['name']} | {gap:.4f} |", file=out)


if __name__ == "__main__":
    main()
