"""What single reads look like, and how their properties hang together: one row for every read, then distributions, tails and
relationships, real against simulated and run by run.

python benchmark/anatomy.py real PROFILE                       all real runs at hand, cut to one amount and mapped alike
python benchmark/anatomy.py simulate PROFILE LABEL MODEL SEED ...   as many reads of a model
"""

import json
import sys
from pathlib import Path

import numpy as np
import pysam

from provenance import HERE, aside, sha

CODE = np.full(256, 4, np.uint8)
CODE[[65, 67, 71, 84]] = range(4)
PARTS, WINDOW, RUN, DEPTH = 10, 100, 12, 1000
ADAPTERS = "AGATCGGAAGAGC", "CTGTCTCTTATA"
# One row for every read, or for every mate of a pair.
COLUMNS = ("contig", "start", "end", "mate", "length", "quality", "promised", "known", "subs", "ins", "dels", "clipped", "densest", "gc", "insert", "adapter", "other", "both", "alone",
           *(f"q{i}" for i in range(PARTS)), *(f"e{i}" for i in range(PARTS)), *(f"n{i}" for i in range(PARTS)))
# Counted over all reads of a set: quality as (value, right or wrong), runs as (length, exact, shorter or longer), context as (base before, base, base after, right or wrong).
TABLES = dict(quality=(64, 2), runs=(RUN + 1, 3), context=(4, 4, 4, 2))


def one(read, ref, mask, tables):
    """Numbers of one read in the order in which it was read, and its errors by reference position for the other mate."""
    seq, q = CODE[np.frombuffer(read.query_sequence.encode(), np.uint8)], np.asarray(read.query_qualities, int)
    n, pos, at = len(seq), read.reference_start, 0
    wrong, known, place = np.zeros(n, np.int32), np.zeros(n, bool), np.full(n, -1)
    subs = ins = dels = clipped = 0
    for op, size in read.cigartuples:
        if op in (0, 7, 8):
            r, ok = ref[pos:pos + size], mask[pos:pos + size]
            bad = (seq[at:at + size] != r) & ok
            wrong[at:at + size] += bad
            known[at:at + size], place[at:at + size] = ok, np.arange(pos, pos + size)
            subs += int(bad.sum())
            pos, at = pos + size, at + size
        elif op in (4, 5):
            clipped += size
            at += size * (op == 4)
        elif op in (1, 2):
            if size < 50 and mask[max(0, pos - 1)] and mask[min(len(mask) - 1, pos)]:
                ins, dels = ins + size * (op == 1), dels + size * (op == 2)
                wrong[min(at, n - 1)] += size
            pos += size * (op == 2)
            at += size * (op == 1)
    good = known & (seq < 4)
    np.add.at(tables["quality"], (np.minimum(q[good], 63), (seq[good] != ref[place[good]]).astype(int)), 1)
    i = np.flatnonzero(good[1:-1] & (place[:-2] == place[1:-1] - 1) & (place[2:] == place[1:-1] + 1)) + 1
    before, here, after = ref[place[i] - 1], ref[place[i]], ref[np.minimum(place[i] + 1, len(ref) - 1)]
    fine = (before < 4) & (here < 4) & (after < 4)
    miss = (seq[i] != here).astype(int)
    if read.is_reverse:  # as the machine saw it
        before, here, after = 3 - after.astype(int), 3 - here.astype(int), 3 - before.astype(int)
    np.add.at(tables["context"], (before[fine], here[fine], after[fine], miss[fine]), 1)
    homopolymers(seq, ref, mask, place, tables["runs"])
    total = np.concatenate([[0], np.cumsum(wrong)])
    densest = int((total[WINDOW:] - total[:-WINDOW]).max()) if n > WINDOW else int(total[-1])
    if read.is_reverse:
        q, wrong, known = q[::-1], wrong[::-1], known[::-1]
    edge = np.linspace(0, n, PARTS + 1).astype(int)
    part = lambda x: np.add.reduceat(x, edge[:-1]) if n >= PARTS else np.full(PARTS, np.nan)
    size = np.diff(edge)
    text = read.get_forward_sequence()
    row = dict(start=read.reference_start, end=read.reference_end, mate=1 + read.is_read2, length=n, quality=q.mean(), promised=(10 ** (-q / 10)).mean(), known=known.sum(), subs=subs, ins=ins, dels=dels,
               clipped=clipped, densest=densest, gc=np.isin(seq, (1, 2)).mean(), adapter=max((text.find(a) >= 0) for a in ADAPTERS),
               **{f"q{i}": x for i, x in enumerate(part(q) / np.maximum(1, size))}, **{f"e{i}": x for i, x in enumerate(part(wrong))}, **{f"n{i}": x for i, x in enumerate(part(known.astype(int)))})
    errors = place[good & (seq != ref[place])]
    return row, (place[good], errors, dict(zip(errors, seq[good & (seq != ref[place])])))


def homopolymers(seq, ref, mask, place, table):
    """Runs of one base in the reference that a read spans, by true length and whether the read has as many."""
    there = np.flatnonzero(place >= 0)
    if len(there) < 3:
        return
    a, b = place[there[0]], place[there[-1]] + 1
    r = ref[a:b]
    edge = np.concatenate([[0], np.flatnonzero(np.diff(r)) + 1, [len(r)]])
    first, size = edge[:-1], np.diff(edge)
    at = np.full(b - a, -1)
    at[place[there] - a] = there
    # Every base from one before to one after must be judgeable, and both neighbours aligned, so that all between belongs to the run.
    f, s = first[1:-1], size[1:-1]
    keep = (s >= 2) & (r[f] < 4)
    f, s = f[keep], s[keep]
    clear = np.concatenate([[0], np.cumsum(~mask[a:b])])
    left, right = at[f - 1], at[f + s]
    fine = (clear[f + s + 1] == clear[f - 1]) & (left >= 0) & (right >= 0)
    inside, s = (right - left - 1)[fine], s[fine]
    np.add.at(table, (np.minimum(s, RUN), np.where(inside == s, 0, np.where(inside < s, 1, 2))), 1)


def rows(folder, ref, mask, paired):
    """All reads of a set, with the tables. Kept until the alignment or this program changes."""
    source, kept = folder / "map.sam", folder / "rows.npz"
    origin = f"{source.stat().st_size} {source.stat().st_mtime_ns} {sha(HERE / 'anatomy.py')}"
    if kept.exists():
        with np.load(kept) as z:
            if str(z["origin"]) == origin:
                return {k: z[k] for k in z.files if k != "origin"}
    tables, out, open_, names = {k: np.zeros(s, np.int64) for k, s in TABLES.items()}, [], {}, list(ref)
    depth = {n: np.zeros(len(s) // DEPTH + 1) for n, s in ref.items()}
    unmapped = 0
    with pysam.AlignmentFile(str(source)) as bam:
        for r in bam:
            if r.is_secondary or r.is_supplementary:
                continue
            if r.is_unmapped or r.query_qualities is None or r.query_length < 30:
                unmapped += 1
                continue
            row, seen = one(r, ref[r.reference_name], mask[r.reference_name], tables)
            row["contig"] = names.index(r.reference_name)
            depth[r.reference_name][r.reference_start // DEPTH:r.reference_end // DEPTH + 1] += 1
            if paired:
                mate = open_.pop(r.query_name, None)
                if mate is None:
                    open_[r.query_name] = row, seen, r.is_read2
                elif mate[2] != r.is_read2 and mate[0]["contig"] == row["contig"]:
                    a, b = mate[0], row
                    a["insert"] = b["insert"] = max(a["end"], b["end"]) - min(a["start"], b["start"])
                    a["other"], b["other"] = b["quality"], a["quality"]
                    shared = np.intersect1d(mate[1][0], seen[0])
                    x, y = mate[1][2], seen[2]
                    lo = set(shared.tolist())
                    # Same place and same wrong base in both mates: an error of the molecule, not of the machine.
                    both = sum(1 for p, base in x.items() if p in y and y[p] == base)
                    a["both"] = b["both"] = both
                    a["alone"] = sum(p in lo for p in x) - both
                    b["alone"] = sum(p in lo for p in y) - both
                    a["overlap"] = b["overlap"] = len(shared)
            out.append(row)
    fields = [*COLUMNS, "overlap"]
    data = np.array([[r.get(c, np.nan) for c in fields] for r in out], np.float64)
    result = dict(tables, data=data, fields=np.array(fields), depth=np.concatenate([d[1:-1] for d in depth.values()]), unmapped=np.array(unmapped))
    np.savez_compressed(kept, origin=origin, **result)
    return result


HOME = Path("data/anatomy")
# Folder with the reference and the judged places. All real runs of a profile lie on this one genome.
BASE = {"hiseq-2500": "train/hiseq-2500", "miseq": "train/miseq-judge", "novaseq-6000": "train/novaseq-6000-many", "novaseq-x": "train/novaseq-x-judge", "nextseq-2000": "panel/nextseq-2000-lab",
        "ont-r10-hac": "train/ont-r10-hac-many", "ont-r10-sup": "train/ont-r10-sup", "revio-hifi": "train/revio-hifi-many", "sequel2-hifi": "train/sequel2-hifi", "sequel2-hifi-20kb": "train/sequel2-hifi-20kb"}
# Flow cells that are at hand but in no training set.
MORE = {"ont-r10-hac": [dict(run="PAW88001", file="data/real/HG005-PAW88001-hac.bam"), dict(run="PBA20413", file="data/pools/hac-PBA20413.bam")]}
PAIRS, BASES = 30_000, 60_000_000


def reference(base):
    with pysam.FastxFile(str(base / "ref.fa")) as f:
        ref = {r.name: CODE[np.frombuffer(r.sequence.upper().encode(), np.uint8)] for r in f}
    kept = next(p for p in (base / "truth.bin", base / "mask.bin") if p.exists())
    data, mask, at = np.frombuffer(kept.read_bytes(), np.uint8), {}, 0
    for n, s in ref.items():
        mask[n], at = data[at:at + len(s)] == 1, at + len(s)
    return ref, mask


def real(profile):
    """Reads of every real run, `train-` for those the model learned from and `new-` for all others."""
    from regions import label, molecules, preset_of
    base, out = Path("data") / BASE[profile], {}
    spec = json.loads((HERE / "pools.json").read_text()).get(profile, {})
    if "file" in spec.get("valid", {}):
        from pools import uncoded
        for role, x in [*(("train", x) for x in spec["train"]), ("new", spec["valid"]), *(("new", x) for x in MORE.get(profile, []))]:
            found = molecules(x["file"], dict(flowcell=x["run"], sample=""), "hiseq" if preset_of(profile) == "sr" else profile)
            reads = [r for (run, _), v in sorted(found.items()) if run == x["run"] for r in v]
            out[f"{role}-{x['run']}"] = [(uncoded(r[0], x["barcode"]),) for r in reads] if "barcode" in x else reads
        return out
    if base.parent.name == "panel":
        return {f"new-{n}": [tuple(f"@{r.name}\n{r.sequence}\n+\n{r.quality}\n" for r in pair) for pair in zip(*(pysam.FastxFile(str(p)) for p in sorted((base / n).glob("r[12].fq"))))]
                for n in json.loads((base / "panel.json").read_text())["real"]}
    cells = json.loads((base / "cells.json").read_text()) if (base / "cells.json").exists() else {}
    for split in ("train", "valid"):
        for pair in zip(*(pysam.FastxFile(str(p)) for p in sorted(base.glob(f"{split}_[12].fq")))):
            run = cells.get(pair[0].name) or label(pair[0].name, profile, split)
            # The second NovaSeq X run lies in the training file of this set but trained no model.
            role = "new" if split == "valid" or profile == "novaseq-x" else "train"
            out.setdefault(f"{role}-{run}", []).append(tuple(f"@{r.name}\n{r.sequence}\n+\n{r.quality}\n" for r in pair))
    return out


def align(folder, files, profile, threads=2):
    from regions import preset_of
    from run import measure
    measure(folder, ["minimap2", "-t", str(threads), "-ax", preset_of(profile), "../ref.fa", *files], "map.sam", "map")
    for f in files:
        (folder / f).unlink()


def prepare(profile):
    """All real runs of a profile, cut to the amount of the smallest and mapped alike."""
    import random
    import shutil
    from regions import preset_of
    home, paired = HOME / profile, preset_of(profile) == "sr"
    home.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path("data") / BASE[profile] / "ref.fa", home / "ref.fa")
    runs = real(profile)
    size = lambda v: len(v) if paired else sum(len(r[0].split("\n", 2)[1]) for r in v)
    amount = min(PAIRS if paired else BASES, *map(size, runs.values()))
    for name, reads in runs.items():
        folder = home / name
        if (folder / "map.sam").exists():
            continue
        folder.mkdir(exist_ok=True)
        random.Random(name).shuffle(reads)
        if not paired:
            total = np.cumsum([len(r[0].split("\n", 2)[1]) for r in reads])
            reads = reads[:int(np.searchsorted(total, amount)) + 1]
        files = [f"r{i + 1}.fq" for i in range(1 + paired)]
        for f, records in zip(files, zip(*(reads[:amount] if paired else reads))):
            (folder / f).write_text("".join(records))
        align(folder, files, profile)
    (home / "amount.json").write_text(json.dumps(dict(amount=amount, unit="pairs" if paired else "bases", runs=list(runs))))


def simulate(profile, label, model, seed):
    """As many reads of a model as each real run has."""
    from regions import preset_of
    from run import measure
    from workload import genomic
    home, paired = HOME / profile, preset_of(profile) == "sr"
    folder, amount = home / f"{label}-{seed}", json.loads((home / "amount.json").read_text())["amount"]
    program = HERE.parent / "target/release/mimik"
    made = dict(model=sha(model), program=sha(program), reference=sha(home / "ref.fa"), amount=amount)
    if (folder / "map.sam").exists() and (folder / "made.json").exists() and json.loads((folder / "made.json").read_text()) == made:
        return folder
    if folder.exists():
        aside(folder, "made by another model or program")
    folder.mkdir()
    with pysam.FastxFile(str(home / "ref.fa")) as f:
        size = sum(len(r.sequence) for r in f)
    first = next(p for p in home.iterdir() if p.name.startswith(("new-", "train-")) and (p / "map.sam").exists())
    with pysam.AlignmentFile(str(first / "map.sam")) as bam:
        cycles = max(r.query_length for _, r in zip(range(1000), bam) if r.query_length)
    depth = (2 * amount * cycles * genomic(model, cycles) if paired else amount) / size
    measure(folder, [str(program), "dna", "--reference", "../ref.fa", "--model", str(Path(model).resolve()), "--coverage", f"{depth:.6f}", "--seed", str(seed), "--threads", "2",
                     "--output", "m", *(["--read-length", str(cycles)] if paired else [])], "out.txt", "generate")
    align(folder, ["m_R1.fastq.gz", "m_R2.fastq.gz"] if paired else ["m.fastq.gz"], profile)
    (folder / "made.json").write_text(json.dumps(made))
    return folder


def load(profile, name):
    from regions import preset_of
    return rows(HOME / profile / name, *reference(Path("data") / BASE[profile]), preset_of(profile) == "sr")


if __name__ == "__main__":
    what, profile, *rest = sys.argv[1:]
    if what == "real":
        prepare(profile)
        for name in json.loads((HOME / profile / "amount.json").read_text())["runs"]:
            print(profile, name, len(load(profile, name)["data"]), "reads", flush=True)
    elif what == "simulate":
        label, model, *seeds = rest
        for seed in seeds:
            simulate(profile, label, model, seed)
            print(profile, label, seed, len(load(profile, f"{label}-{seed}")["data"]), "reads", flush=True)
