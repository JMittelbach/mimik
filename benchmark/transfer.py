"""Cross-genome evaluation of a model learned on the HG005 training interval."""

import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import repeat, zip_longest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import pysam
from acquire import DATA, acquire
from competitors import train
from development import evaluate
from metrics import reads
from run import measure


def prefix(source, out):
    # A range stops inside a compressed stream. Only accept complete FASTQ quartets.
    content = source.read_bytes()
    lines = []
    while content:
        decoder = zlib.decompressobj(31)
        lines.append(decoder.decompress(content))
        content = decoder.unused_data
    records = b"".join(lines).split(b"\n")[:-1]
    out.write_bytes(b"\n".join(records[: len(records) // 4 * 4]) + b"\n")


def sample(streams, full, limit=5000, seed=42):
    """Reservoir sampling on whole fragments. Retain the same-sized prefix as a control."""
    rng = random.Random(seed)
    first, selected = [], []
    orphans = [0] * len(streams)
    total = 0
    for group in zip_longest(*streams):
        if None in group:
            if full:
                raise ValueError("orphan in a complete archive")
            for i, record in enumerate(group):
                orphans[i] += record is not None
            continue
        if len(group) == 2 and group[0].name.removesuffix("/1") != group[1].name.removesuffix("/2"):
            raise ValueError("archive mate mismatch")
        if total < limit:
            first.append(group)
            selected.append(group)
        elif full:
            j = rng.randrange(total + 1)
            if j < limit:
                selected[j] = group
        total += 1
    return total, orphans, first, selected


def characterise(root, run, items):
    items.sort(key=lambda i:i["mate"])
    full = all("prefix_bytes" not in i for i in items)
    with TemporaryDirectory(dir=root) as temp, ExitStack() as stack:
        sources = []
        for item in items:
            path = DATA / item["file"]
            if "prefix_bytes" in item:
                path = Path(temp) / (item["file"]+".fq")
                prefix(DATA/item["file"],path)
            sources.append(stack.enter_context(pysam.FastxFile(str(path))))
        total, orphans, first, selected = sample(sources,full)
        row = dict(run=run,platform=items[0]["platform"],assay=items[0]["assay"],
                   complete=full,available=total,orphan_tails=orphans)
        for name, records in [("prefix",first),("random",selected)] if full else [("prefix",first)]:
            paths = []
            for i,mate in enumerate(zip(*records)):
                path=Path(temp)/f"mate{i}.fq"
                with path.open("w") as out:
                    for record in mate:
                        print(record,file=out)
                paths.append(path)
            row[name]=reads(paths)
    return row


def survey():
    groups = defaultdict(list)
    for item in acquire():
        if item.get("panel") == "survey":
            groups[item["run"]].append(item)
    root = Path(mkdtemp(prefix="survey-",dir="data"))
    print(root,flush=True)
    # Runs are independent and separately seeded, so output does not depend on scheduling.
    with ProcessPoolExecutor(2) as pool, (root/"survey.jsonl").open("w") as out:
        for row in pool.map(characterise,repeat(root),*zip(*sorted(groups.items()))):
            print(json.dumps(row),file=out,flush=True)
            print(row["run"],row["available"],row["orphan_tails"],row["prefix"]["n50"],flush=True)


def main():
    items = acquire()
    root = Path(mkdtemp(prefix="transfer-", dir="data"))
    print(root, flush=True)
    env = Path(os.environ["CONDA_PREFIX"]).parent / "competitors"
    os.environ["PATH"] += os.pathsep + str(env / "bin")
    train(root, "map-ont", next(i for i in items if i["group"] == "HG005" and "ONT" in i["file"]))
    for name, tax in [("yeast", 559292), ("plant", 3702)]:
        parent = root / name
        parent.mkdir()
        with pysam.FastxFile(str(DATA / (name + ".fa.gz"))) as fasta:
            ref = {r.name: r.sequence.upper() for r in fasta}
        with (parent / "ref.fa").open("w") as out:
            for chrom, seq in ref.items():
                print(f">{chrom}\n{seq}", file=out)
        bases = None
        for label in ("real", "11", "23"):
            folder = parent / label
            folder.mkdir()
            if label == "real":
                prefix(DATA / f"{tax}.part", folder / "reads.fq")
            else:
                cmd = [
                    "cycsim",
                    "sim",
                    "-t",
                    "1",
                    "-s",
                    label,
                    "-D",
                    str(bases),
                    "-o",
                    "truth.bam",
                    "../../training/model",
                    "../ref.fa",
                ]
                measure(folder, cmd, "stdout.log", "generate")
                measure(folder, ["samtools", "fastq", "-n", "truth.bam"], "reads.fq", "convert")
            row = evaluate(folder, ["reads.fq"], "map-ont", ref, set(), wanted=None if label == "real" else dict(bases=bases))
            if label == "real":
                bases = row["bases"]
            with (root / "summary.jsonl").open("a") as out:
                print(
                    json.dumps([name, label, row["reads"], row["bases"], row["identity"]]), file=out
                )


if __name__ == "__main__":
    survey() if sys.argv[1:]==["survey"] else main()
