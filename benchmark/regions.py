"""Training and validation reads from ten GRCh38 windows, split by whole sequencing run."""

import json
import random
import sys
from collections import defaultdict

import pysam

from acquire import DATA, REGISTRY, digest
from metrics import mask_region
from run import measure
from score import PANELS

ROOT = PANELS.parent / "train"
PRESETS = {"hiseq": "sr", "nova": "sr", "next": "sr", "miseq": "sr", "ont": "map-ont"}
FLANK = 50000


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
    paired = PRESETS.get(profile.split("-")[0]) == "sr"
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
    chosen, table = {"train": [], "valid": []}, {}
    for item in items:
        if digest(DATA / item["file"]) != item["sha256"]:
            raise ValueError(f"corrupt {item['file']}")
        for (run, chrom), reads in sorted(molecules(DATA / item["file"], item, profile).items()):
            random.Random(42).shuffle(reads)
            if len(reads[0]) == 2:
                reads = reads[:limit]
            split = "valid" if run in item["validation"] else "train"
            chosen[split] += reads
            table.setdefault(split, {}).setdefault(run, {})[chrom] = len(reads)
    preset = PRESETS.get(profile.split("-")[0], "map-hifi")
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
    print(profile, {k: {r: sum(v.values()) for r, v in t.items()} for k, t in table.items()}, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        build(name)
