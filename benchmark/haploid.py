"""Training sets and test panels from public runs of haploid genomes with an exact reference.

Every run comes from another study, so training and test data share neither library nor flow cell. Places where the
sequenced strain differs from the reference are found in the reads themselves: at least a quarter of the reads on each
strand disagree. Systematic errors that strong on both strands are lost. This is a weaker truth than for human samples.

python benchmark/haploid.py PROFILE ...
"""

import fcntl
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pysam

from regions import ROOT as TRAINED
from run import measure
from score import PANELS, publish
from windows import compete, native, reals

FILE = Path(__file__).with_name("haploid.json")
HOME = PANELS.parent / "haploid"
MOST = 900_000  # pairs taken from a run, more than 20x
PAIRS, DEPTH, FLANK = 20000, 10, 5


def lock(path):
    """Records the digest of a new file and checks it on every later use. Several programs may do so at once."""
    with path.open("rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    with (HOME / "lock").open("w") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        known = json.loads(FILE.read_text())
        if known["sha256"].get(path.name, found) != found:
            raise ValueError(f"{path.name} changed")
        if path.name not in known["sha256"]:
            known["sha256"][path.name] = found
            fresh = FILE.with_suffix(".json.part")
            fresh.write_text(json.dumps(known, indent=2) + "\n")
            fresh.replace(FILE)
    return path


def fetch(run, spots=None, most=MOST, tries=4):
    """Pairs from the middle of a run, away from the edge of the flow cell where files begin."""
    files = [HOME / f"{run}_{i}.fastq" for i in (1, 2)]
    if not all(f.exists() for f in files):
        spots = spots or json.loads(FILE.read_text())["spots"][run]
        first = max(0, spots - most) // 2 + 1
        dump = Path(os.environ["CONDA_PREFIX"]).parent / "additional/bin/fastq-dump"
        cmd = [str(dump), "--split-3", "--origfmt", "-N", str(first), "-X", str(first + most - 1), "-O", str(HOME / "part"), run]
        # A failing network says nothing about a run, so it is asked for again.
        for i in range(tries):
            if subprocess.run(cmd).returncode == 0:
                break
            time.sleep(20 * i)
        else:
            raise OSError(f"{run} could not be downloaded")
        if not all((HOME / "part" / f.name).exists() for f in files):
            raise LookupError(f"{run} holds no pairs")
        for f in files:
            (HOME / "part" / f.name).rename(f)
    return [lock(f) for f in files]


def pairs(run):
    """Full-length pairs. Shorter reads were trimmed after sequencing."""
    files = [str(f) for f in fetch(run)]
    size = [Counter(len(r.sequence) for r, _ in zip(pysam.FastxFile(f), range(20000))).most_common(1)[0][0] for f in files]
    kept = 0
    for i, pair in enumerate(zip(*map(pysam.FastxFile, files), strict=True)):
        if i == 0:
            print(run, pair[0].name, end=" ")
        if all(len(r.sequence) == n for r, n in zip(pair, size)):
            kept += 1
            yield [f"@{run}.{i}\n{r.sequence}\n+\n{r.quality}\n" for r in pair]
    print("pairs", i + 1, "full length", kept, "cycles", size, flush=True)


def reference(name, folder):
    path = HOME / f"{name}.fa"
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(json.loads(FILE.read_text())["references"][name]["url"], timeout=120).read())
    data = lock(path).read_bytes()
    text = (gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data).decode()
    ref = {}
    for part in text.split(">")[1:]:
        head, *seq = part.split("\n")
        if "itochondri" not in head and head.split()[0] != "Mito":  # present in hundreds of copies
            ref[head.split()[0]] = "".join(seq).upper()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ref.fa").write_text("".join(f">{n}\n{s}\n" for n, s in ref.items()))
    return ref


def align(folder, run):
    """Maps a run and keeps pairs of which both reads belong to the genome."""
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "map.bam.bai").exists():
        with (folder / "a1.fq").open("w") as x, (folder / "a2.fq").open("w") as y:
            for a, b in pairs(run):
                x.write(a)
                y.write(b)
        measure(folder, ["minimap2", "-t", "2", "-ax", "sr", "-R", f"@RG\\tID:{run}\\tSM:{run}\\tPL:ILLUMINA", "../ref.fa", "a1.fq", "a2.fq"], "map.sam", "map")
        measure(folder, "samtools sort -m 512M -o map.bam map.sam".split(), "sort.txt", "sort")
        measure(folder, ["samtools", "index", "map.bam"], "index.txt", "index")
        (folder / "map.sam").unlink()
    return folder / "map.bam"


def tally(reads, size):
    """Counts of A, C, G, T, N or deletion, and inserted bases, per strand and position."""
    code = np.full(256, 4)
    code[list(b"ACGT")] = range(4)
    seen = np.zeros((2, size, 6), np.int32)
    for r in reads:
        if r.is_secondary or r.is_supplementary or r.mapping_quality < 20:
            continue
        table, letters = seen[int(r.is_reverse)], code[np.frombuffer(r.query_sequence.encode(), np.uint8)]
        p = i = 0
        for op, n in r.cigartuples:
            at = r.reference_start + p
            if op in (0, 7, 8):
                table[np.arange(at, at + n), letters[i:i + n]] += 1
            elif op == 2:
                table[at:at + n, 4] += 1
            elif op == 1:
                table[max(at - 1, 0), 5] += 1
            p += n if op in (0, 2, 3, 7, 8) else 0
            i += n if op in (0, 1, 4, 7, 8) else 0
    return seen


def agrees(seen, seq, share=0.25, each=3, least=DEPTH):
    """1 where the sample has the base of the reference, 0 where it differs or coverage is thin, FLANK bases wide.
    It differs where this share of the reads on each strand disagrees. Each strand needs some reads."""
    code = np.full(256, 4)
    code[list(b"ACGT")] = range(4)
    want = code[np.frombuffer(seq.encode(), np.uint8)]
    depth = seen[:, :, :5].sum(2)
    other = depth - seen[:, np.arange(len(seq)), want] + seen[:, :, 5]
    bad = (want == 4) | (depth.min(0) < each) | (depth.sum(0) < least) | (other >= share * depth).all(0)
    return (np.convolve(bad, np.ones(2 * FLANK + 1), "same") < 0.5).astype(np.uint8).tobytes()


def known(bam, ref):
    with pysam.AlignmentFile(str(bam)) as f:
        return {name: agrees(tally(f.fetch(name), len(seq)), seq) for name, seq in ref.items()}


def mapped(bam, most=None):
    """Pairs with both reads placed, in original orientation and random order, up to `most`."""
    open_mates, out = {}, []
    with pysam.AlignmentFile(str(bam)) as f:
        for r in f:
            if r.flag & 0x90c:
                continue
            text = f"@{r.query_name}\n{r.get_forward_sequence()}\n+\n{pysam.array_to_qualitystring(r.get_forward_qualities())}\n"
            if any(op == 5 for op, _ in r.cigartuples):
                continue
            if (mate := open_mates.pop(r.query_name, None)) is None:
                open_mates[r.query_name] = r.is_read2, text
            else:
                out.append((mate[1], text) if r.is_read2 else (text, mate[1]))
    random.Random(42).shuffle(out)
    return out[:most]


def write(folder, names, reads):
    for name, group in zip(names, zip(*reads)):
        (folder / name).write_text("".join(group))


def both(masks):
    return {n: bytes(all(x) for x in zip(*(m[n] for m in masks))) for n in masks[0]}


def train(profile, spec, limit=225_000):
    root = TRAINED / profile
    ref = reference(spec["reference"], root)
    bams = [align(root / run, run) for run in spec["train"]]
    good = both([known(b, ref) for b in bams])
    (root / "truth.bin").write_bytes(b"".join(good[n] for n in ref))
    (root / "masked.fa").write_text("".join(f">{n}\n{''.join(b if g else 'N' for b, g in zip(s, good[n]))}\n" for n, s in ref.items()))
    each = [mapped(b) for b in bams]
    # InSilicoSeq holds all reads in memory, so longer reads must be fewer.
    limit = limit * 151 // max(151, len(each[0][0][0].split("\n")[1])) // len(bams)
    reads = [pair for group in each for pair in group[:limit]]
    random.Random(43).shuffle(reads)
    write(root, ["train_1.fq", "train_2.fq"], reads)
    measure(root, ["minimap2", "-t", "2", "-ax", "sr", "-R", "@RG\\tID:1\\tSM:1\\tPL:ILLUMINA", "ref.fa", "train_1.fq", "train_2.fq"], "train.sam", "map-train")
    measure(root, "samtools sort -m 512M -o train.bam train.sam".split(), "sort.txt", "sort-train")
    measure(root, ["samtools", "index", "train.bam"], "index.txt", "index-train")
    (root / "train.sam").unlink()
    print(profile, "training pairs", len(reads), "usable reference", round(sum(map(sum, good.values())) / sum(map(len, ref.values())), 3), flush=True)


def test(profile, spec):
    root = PANELS / f"{profile}-lab"
    ref = reference(spec["reference"], root)
    bams = [align(root / f"map-{run}", run) for run in spec["test"]]
    mask = both([known(b, ref) for b in bams])
    (root / "mask.bin").write_bytes(b"".join(mask[n] for n in ref))
    measure(root, ["bwa", "index", "ref.fa"], "bwa.txt", "index")
    runs, wanted, left = reals(root, "sr", {run: mapped(bam) for run, bam in zip(spec["test"], bams)}, PAIRS, ref, mask, native(profile))
    names, failed, insert, cycles = compete(root, profile, "sr", ref, mask, 0, wanted["cycles"], wanted["pairs"], Path(os.environ["CONDA_PREFIX"]).parent)
    publish(root, "sr", runs, names, failed=failed, masked=True, target=dict(bases=2 * wanted["pairs"] * cycles), **wanted, insert=insert, left_out=left)


if __name__ == "__main__":
    HOME.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "fetch":
        for run in sys.argv[2:]:
            fetch(run)
        raise SystemExit
    for profile in sys.argv[1:]:
        spec = json.loads(FILE.read_text())["profiles"][profile]
        if spec["train"]:
            train(profile, spec)
        test(profile, spec)
