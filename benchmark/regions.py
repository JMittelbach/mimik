"""Training and validation reads from ten GRCh38 windows, split by whole sequencing run."""

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import pysam

from acquire import DATA, REGISTRY, digest
from metrics import mask_region
from run import measure
from score import PANELS, publish

ROOT = PANELS.parent / "train"
FLANK = 50000


def preset_of(profile):
    """minimap2 preset of a platform. Everything that is neither Illumina nor nanopore is PacBio."""
    if profile.startswith(("hiseq", "novaseq", "nextseq", "miseq")):
        return "sr"
    return "map-ont" if profile.startswith("ont") else "map-hifi"


def truth(sample, windows):
    """Per-base status of every window. 1 is confident and away from known variants."""
    intervals, variants = defaultdict(list), defaultdict(list)
    with (DATA / f"{sample}-benchmark.bed").open() as f:
        for line in f:
            chrom, a, b = line.split()[:3]
            intervals[chrom].append((int(a), int(b)))
    with (DATA / f"{sample}-benchmark.vcf").open() as f:
        for line in f:
            if line[0] != "#":
                chrom, p, _, ref = line.split()[:4]
                variants[chrom].append((int(p) - 1, ref))
    return {w["chrom"]: mask_region(w["dna"], w["start"], intervals[w["chrom"]], variants[w["chrom"]]) for w in windows}


def run_of(read, profile, item):
    if profile.startswith("ont"):
        return item["flowcell"]
    if profile.startswith("nova"):  # all samples shared one flow cell
        return item["sample"]
    return read.query_name.split("/")[0] if "hifi" in profile else read.query_name.split(":")[2]


def molecules(path, item, profile):
    """Complete reads by run and window, whole pairs only for Illumina."""
    out, open_mates = defaultdict(list), {}
    paired = preset_of(profile) == "sr"
    with pysam.AlignmentFile(str(path)) as bam:
        for r in bam:
            if r.is_secondary or r.is_supplementary or r.query_qualities is None or r.is_duplicate:
                continue
            if any(n == 5 for n, _ in r.cigartuples or ()):
                continue
            text = f"@{r.query_name}\n{r.get_forward_sequence()}\n+\n{pysam.array_to_qualitystring(r.get_forward_qualities())}\n"
            key = run_of(r, profile, item), r.reference_name
            if not paired:
                out[key].append((text,))
            elif (mate := open_mates.pop(r.query_name, None)) is None:
                open_mates[r.query_name] = key, r.is_read2, text
            elif mate[1] != r.is_read2:
                out[mate[0]].append((mate[2], text) if r.is_read2 else (text, mate[2]))
    return out


def build(profile, limit=6000):
    """At most `limit` pairs per run and window for Illumina. Long reads are all kept."""
    if profile in json.loads(Path(__file__).with_name("pools.json").read_text()):
        raise SystemExit(f"{profile} learns from several runs. Use pools.py {profile}, then pools.py {profile} keep")
    items = [i for i in json.loads(REGISTRY.read_text())["training"] if i.get("profile") == profile]
    windows = [dict(i, dna=json.loads((DATA / i["file"]).read_text())["dna"])
               for i in json.loads(REGISTRY.read_text())["training"] if i["file"].startswith("window-")]
    if not items:
        raise SystemExit(f"No training data for {profile}")
    root = ROOT / profile
    root.mkdir(parents=True, exist_ok=True)
    (root / "ref.fa").write_text("".join(f">{w['chrom']}\n{w['dna']}\n" for w in windows))
    # Where several samples are pooled, a base must be confident and free of variants in all of them.
    each = [truth(sample, windows) for sample in sorted({i["sample"] for i in items})]
    status = {w["chrom"]: [1 if all(s == 1 for s in x) else 0 for x in zip(*(t[w["chrom"]] for t in each))] for w in windows}
    (root / "truth.bin").write_bytes(b"".join(bytes(status[w["chrom"]]) for w in windows))
    # The trainer skips N, so known variants and unverified sequence cannot be learned as errors.
    (root / "masked.fa").write_text("".join(
        f">{w['chrom']}\n{''.join(b if s == 1 else 'N' for b, s in zip(w['dna'], status[w['chrom']]))}\n" for w in windows))
    chosen, table, cells = {"train": [], "valid": []}, {}, {}
    for item in items:
        if digest(DATA / item["file"]) != item["sha256"]:
            raise ValueError(f"corrupt {item['file']}")
        for (run, chrom), reads in sorted(molecules(DATA / item["file"], item, profile).items()):
            random.Random(42).shuffle(reads)
            if len(reads[0]) == 2:
                reads = reads[:limit]
            split = "valid" if run in item["validation"] else "train"
            chosen[split] += reads
            if profile.startswith("ont"):  # their names do not tell the flow cell
                cells.update((r[0][1:].split(maxsplit=1)[0], run) for r in reads)
            table.setdefault(split, {}).setdefault(run, {})[chrom] = len(reads)
    preset = preset_of(profile)
    platform = {"sr": "ILLUMINA", "map-ont": "ONT"}.get(preset, "PACBIO")
    for split, reads in chosen.items():
        random.Random(43).shuffle(reads)
        files = [f"{split}_{i + 1}.fq" for i in range(len(reads[0]))]
        for name, records in zip(files, zip(*reads)):
            (root / name).write_text("".join(records))
        measure(root, ["minimap2", "-t", "2", "-ax", preset, "-R", f"@RG\\tID:1\\tSM:{items[0]['sample']}\\tPL:{platform}", "ref.fa",
                       *files], f"{split}.sam", f"map-{split}")
        measure(root, ["samtools", "sort", "-m", "512M", "-o", f"{split}.bam", f"{split}.sam"], "sort.txt", f"sort-{split}")
        measure(root, ["samtools", "index", f"{split}.bam"], "index.txt", f"index-{split}")
        (root / f"{split}.sam").unlink()
    (root / "runs.json").write_text(json.dumps(table, indent=1))
    (root / "cells.json").write_text(json.dumps(cells))
    print(profile, {k: {r: sum(v.values()) for r, v in t.items()} for k, t in table.items()}, flush=True)


def panel(profile, pairs=20000, bases=20_000_000):
    """The scorecard on training windows, with every run as one real dataset and competitors. No HG002 involved."""
    from development import evaluate
    source, root = ROOT / profile, PANELS / f"{profile}-train"
    root.mkdir(parents=True, exist_ok=True)
    preset = preset_of(profile)
    (root / "ref.fa").write_bytes((source / "ref.fa").read_bytes())
    (root / "mask.bin").write_bytes((source / "truth.bin").read_bytes())
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        ref = {r.name: r.sequence for r in f}
    if preset == "sr":
        measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
    data, mask = (root / "mask.bin").read_bytes(), {}
    for name, seq in ref.items():
        mask[name], data = data[:len(seq)], data[len(seq):]
    names, cycles = [], 0
    cells = json.loads((source / "cells.json").read_text()) if (source / "cells.json").exists() else {}
    for split in ("valid", "train"):
        files = sorted(p for p in source.glob(f"{split}_[12].fq"))
        runs = defaultdict(list)
        for records in zip(*(pysam.FastxFile(str(f)) for f in files)):
            runs[cells.get(records[0].name) or label(records[0].name, profile, split)].append([f"@{r.name}\n{r.sequence}\n+\n{r.quality}\n" for r in records])
        for run, reads in sorted(runs.items()):
            total = keep = 0
            while keep < len(reads) and (keep < pairs if preset == "sr" else total < bases):
                total += len(reads[keep][0].split("\n")[1])
                keep += 1
            folder = root / f"{split}-{run}"
            folder.mkdir(exist_ok=True)
            cycles = max(cycles, max(len(r[0].split("\n")[1]) for r in reads[:200])) if preset == "sr" else 0
            local = [f"r{i + 1}.fq" for i in range(len(files))]
            for name, records in zip(local, zip(*reads[:keep])):
                (folder / name).write_text("".join(records))
            if not (folder / "metrics.json").exists():
                evaluate(folder, local, preset, ref, (), mask, wanted=None)
            names.append(folder.name)
    from windows import compete
    tools, failed, insert, cycles = compete(root, profile, preset, ref, mask, bases, cycles, pairs, Path(os.environ["CONDA_PREFIX"]).parent)
    publish(root, preset, names, tools, failed=failed, masked=True, target=dict(bases=bases), pairs=pairs, cycles=cycles, insert=insert)


def label(name, profile, split):
    """Run of one read by its name. Nanopore reads of older sets fall back to the split, which held one flow cell."""
    if profile.startswith("ont"):
        return split
    return name.split("/")[0] if "hifi" in profile else name.split(":")[2]


if __name__ == "__main__":
    for name in sys.argv[1:]:
        panel(name.removeprefix("panel=")) if name.startswith("panel=") else build(name)
