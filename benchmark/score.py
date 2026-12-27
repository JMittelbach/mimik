"""Score any candidate against real data and incumbents.

python benchmark/score.py PROFILE                         show the incumbents
python benchmark/score.py PROFILE NAME READS [READS2]     score existing FASTQ
python benchmark/score.py PROFILE NAME READS [READS2] -- COMMAND ...
    run COMMAND beside ../ref.fa, measure it, then score the files it wrote
"""

import json
import shutil
import sys
from itertools import combinations
from math import log2
from pathlib import Path
from statistics import median

from scipy.stats import wasserstein_distance

import provenance
import workload

PANELS = Path("data/panel").resolve()


def publish(root, preset, real, baselines, **info):
    """Finishes a panel, once every real run and every tool in it holds the same amount of reads."""
    panel = dict(preset=preset, real=real, baselines=baselines, **info)
    for name in [*real, *baselines]:
        row = json.loads((root / name / "metrics.json").read_text())
        workload.check(f"{root.name}/{name}", row, workload.of(panel, row))
    if (root / "panel.json").exists() and json.loads((root / "panel.json").read_text()) != json.loads(json.dumps(panel)):
        provenance.aside(root / "panel.json", "another panel takes its place")
    (root / "panel.json").write_text(json.dumps(panel, indent=1))


def w1(a, b):
    if not a or not b:
        return None
    return float(wasserstein_distance([int(k) for k in a], [int(k) for k in b], list(a.values()), list(b.values())))


def clean(row):
    """Counts away from known variants where truth exists, otherwise all aligned bases."""
    if row.get("masked"):
        errors, n = row["masked"]["categories"].get("clean", (0, 0))
        return errors, n, row["masked"]["indels"]
    spectrum = {k: v for k, v in row["details"]["spectrum"].items() if "N" not in k}
    return sum(v for k, v in spectrum.items() if k[0] != k[1]), sum(spectrum.values()), row["details"]["indels"]


def error_free(row):
    if row.get("masked"):
        counts = row["masked"]["errors_per_read"]
        return counts.get("0", 0) / sum(counts.values())
    return row["counts"].get("perfect_full", 0) / row["reads"]


def scalars(row):
    errors, n, indels = clean(row)
    c, d, mapped = row["counts"], row["details"], row["counts"]["primary"] - row["counts"].get("unmapped", 0)
    # Events of 50 bp or more are structural variation or split alignments, not base errors.
    bases = {k: sum(int(e[1:]) * v for e, v in indels.items() if e[0] == k and int(e[1:]) < 50) for k in "ID"}
    depth = d["depth"]["1000"]
    result = {
        "identity %": 100 * (1 - (errors + sum(bases.values())) / (n + bases["I"] + bases["D"])) if row.get("masked") else 100 * row["small_event_identity"],
        "substitutions /Mb": 1e6 * errors / n,
        "inserted bases /Mb": 1e6 * bases["I"] / n,
        "deleted bases /Mb": 1e6 * bases["D"] / n,
        # Without truth, reads carrying true variants count as imperfect.
        "error-free reads %": 100 * error_free(row),
        "clustered errors %": 100 * d["clustered"] / max(1, sum(d["spacing"].values())),
        "neighbouring quality r": row["neighbour_r"],
        "Q30 %": 100 * row["q30"] if row["q30"] is not None else None,
        "unmapped %": 100 * c.get("unmapped", 0) / c["primary"],
        "clipped reads %": 100 * c.get("clipped_reads", 0) / mapped,
        "split reads %": 100 * d["flags"].get("split_alignment", 0) / mapped,
        "adapter reads %": 100 * row["adapter_hits"] / row["reads"],
        "depth CV 1 kb": depth["sd"] / depth["mean"],
        "read N50": row["n50"],
    }
    if d["insert"]:
        result["median insert"] = d["insert"]["50"]
    for (low, high), (wrong, total) in runs(row).items():
        if total >= 20:
            result[f"homopolymer {low}-{high} error %"] = 100 * wrong / total
    return result


def runs(row):
    """Length error by true homopolymer length."""
    bins = {(3, 5): [0, 0], (6, 8): [0, 0], (9, 99): [0, 0]}
    for key, n in row["details"]["run_direction"].items():
        _, size, kind = key.split("/")
        cell = next(v for (a, b), v in bins.items() if a <= int(size) <= b)
        cell[0] += n * (kind != "exact")
        cell[1] += n
    return bins


def cycles(a, b):
    keys = a["cycles"].keys() & b["cycles"].keys()
    return sum(abs(a["cycles"][k][0] / a["cycles"][k][1] - b["cycles"][k][0] / b["cycles"][k][1]) for k in keys) / len(keys) if keys else None


def calibration(a, b, support=20000):
    """Mean absolute log2 ratio of observed substitution rate at the same reported quality."""
    tables = []
    for row in (a, b):
        table = {}
        for q, (errors, n) in (row["masked"]["quality"] if row.get("masked") else row["quality"]).items():
            cell = table.setdefault(int(q) // 5, [0, 0])
            cell[0] += errors
            cell[1] += n
        tables.append(table)
    keys = [k for k in tables[0].keys() & tables[1].keys() if min(t[k][1] for t in tables) >= support]
    rates = [[(t[k][0] + 0.5) / (t[k][1] + 1) for t in tables] for k in keys]
    return sum(abs(log2(x / y)) for x, y in rates) / len(rates) if rates else None


def context(a, b):
    """Shape of substitution risk across trinucleotides after removing the overall rate."""
    shapes = []
    for row in (a, b):
        table = {}
        for key, n in row["details"]["context"].items():
            kmer, wrong = key.split("/")
            if set(kmer) <= set("ACGT"):
                table.setdefault(kmer, [0, 0])[wrong == "True"] += n
        overall = sum(v[1] for v in table.values()) / sum(map(sum, table.values()))
        shapes.append({k: (v[1] + 0.5) / (sum(v) + 1) / overall for k, v in table.items()} if overall else {})
    keys = shapes[0].keys() & shapes[1].keys()
    return sum(abs(log2(shapes[0][k] / shapes[1][k])) for k in keys) / len(keys) if keys else None


def gc(a, b):
    shapes = []
    for row in (a, b):
        table = {int(k): v for k, v in row["gc_depth"].items() if 25 <= int(k) <= 65}
        level = sum(table.values()) / len(table)
        shapes.append({k: v / level for k, v in table.items()})
    keys = shapes[0].keys() & shapes[1].keys()
    return sum(abs(shapes[0][k] - shapes[1][k]) for k in keys) / len(keys)


SHAPES = {
    "read length distance (bp)": lambda a, b: w1(a["length_counts"], b["length_counts"]),
    "quality distance (Phred)": lambda a, b: w1(a["qualities"], b["qualities"]),
    "read quality distance (Phred)": lambda a, b: w1(a["read_phred"], b["read_phred"]),
    "read identity distance (bp of 10k)": lambda a, b: None if a.get("masked") else w1(a["identity_basis_points"], b["identity_basis_points"]),
    "errors per read distance": lambda a, b: w1(a["masked"]["errors_per_read"], b["masked"]["errors_per_read"]) if a.get("masked") else None,
    "quality by cycle (Phred)": cycles,
    "calibration (log2)": calibration,
    "sequence context (log2)": context,
    "GC coverage (relative)": gc,
}


def gaps(a, b):
    x, y = scalars(a), scalars(b)
    result = {k: abs(x[k] - y[k]) if None not in (x.get(k), y.get(k)) else None for k in x.keys() | y.keys()}
    result.update({k: f(a, b) for k, f in SHAPES.items()})
    return result


def centre(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def table(real, groups):
    """Median gap to the real datasets, seeds averaged by the median, beside the real-to-real ceiling."""
    noise = [gaps(a, b) for a, b in combinations(real, 2)]
    order = [*scalars(real[0]), *SHAPES]
    out = []
    for key in order:
        ceiling = [g[key] for g in noise if g.get(key) is not None]
        row = dict(endpoint=key, real=centre([scalars(r).get(key) for r in real]),
                   real_gap_max=max(ceiling) if ceiling else None, tools={})
        for name, rows in groups.items():
            gap = centre([gaps(c, r).get(key) for c in rows for r in real])
            row["tools"][name] = dict(value=centre([scalars(c).get(key) for c in rows]), gap=gap,
                                      close=None if None in (gap, row["real_gap_max"]) else gap <= row["real_gap_max"])
        out.append(row)
    return out


def show(rows, info):
    def f(v):
        return "-" if v is None else f"{v:.0f}" if abs(v) >= 1000 else f"{v:.3g}"

    names = list(rows[0]["tools"])
    lines = [f"# {info['profile']}", "",
             "Cells give value (median gap to real). `=` means the gap is within the largest gap between real datasets. "
             "This is a development signal, not a test of equivalence.", "",
             *([f"Crashed and not scored: {', '.join(info['failed'])}.", ""] if info.get("failed") else []),
             *([f"Real runs with another amount of reads than the tools: {', '.join(info['uneven'])}.", ""] if info.get("uneven") else []),
             "| Endpoint | Real | Real gap | " + " | ".join(names) + " |", "|---|---:|---:|" + "---:|" * len(names)]
    for r in rows:
        cells = []
        for n in names:
            t = r["tools"][n]
            gap = f(t["gap"])
            cells.append((f"{f(t['value'])} ({gap})" if t["value"] is not None else gap) + (" =" if t["close"] else ""))
        lines.append(f"| {r['endpoint']} | {f(r['real'])} | {f(r['real_gap_max'])} | " + " | ".join(cells) + " |")
    lines.append("| **Endpoints within real variation** | | | " + " | ".join(
        f"{sum(bool(r['tools'][n]['close']) for r in rows)}/{sum(r['tools'][n]['close'] is not None for r in rows)}" for n in names) + " |")
    return "\n".join(lines)


def baselines(root, info):
    """Scores of the competitors by tool. All must have written what the panel asks for."""
    groups = {}
    for name in info["baselines"]:
        row = json.loads((root / name / "metrics.json").read_text())
        workload.check(f"{root.name}/{name}", row, wanted(root, info))
        groups.setdefault(name.rsplit("-", 1)[0], []).append(row)
    return groups


def wanted(root, info):
    return workload.of(info, json.loads((root / info["real"][0] / "metrics.json").read_text()))


def candidate(root, info, name, files, command):
    from development import evaluate, hg_mask
    from run import measure
    import pysam

    folder = root / f"candidate-{name}"
    provenance.numbers(folder)
    folder.mkdir()
    cost = None
    if command:
        cost = measure(folder, command, "candidate.txt", "generate")
        local = files
    else:
        local = [f"r{i}.{'fq.gz' if f.endswith('.gz') else 'fq'}" for i, f in enumerate(files, 1)]
        for source, target in zip(files, local):
            shutil.copyfile(source, folder / target)
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        ref = {r.name: r.sequence for r in f}
    mask = None
    if (root / "mask.bin").exists():
        data, mask = (root / "mask.bin").read_bytes(), {}
        for contig, seq in ref.items():
            mask[contig], data = data[:len(seq)], data[len(seq):]
    elif info.get("masked"):
        mask = hg_mask(ref)
    row = evaluate(folder, local, info["preset"], ref, (), mask, wanted=wanted(root, info),
                   made=dict(command=command or files, files={p: provenance.sha(p) for p in command or files if p.startswith("/") and Path(p).is_file()}))
    if cost:
        cost["bases_per_s"] = row["bases"] / cost["wall_s"]
        (folder / "cost.json").write_text(json.dumps(cost))
        print(f"{name}: {cost['wall_s']:.2f} s, {cost['cpu_s']:.2f} CPU s, {cost['peak_kib'] / 1024:.0f} MiB, "
              f"{cost['bases_per_s'] / 1e6:.2f} Mb/s")


def main(args):
    if not args:
        raise SystemExit(__doc__ + "\nProfiles: " + ", ".join(sorted(p.parent.name for p in PANELS.glob("*/panel.json"))))
    root = PANELS / args[0]
    if not (root / "panel.json").exists():
        raise SystemExit(f"No panel for {args[0]}. Build it with pixi run illumina or pixi run sequel.")
    info = dict(json.loads((root / "panel.json").read_text()), profile=args[0])
    command = args[args.index("--") + 1:] if "--" in args else []
    args = args[:args.index("--")] if "--" in args else args
    if len(args) == 2:
        raise SystemExit("Name the FASTQ files to score")
    groups = baselines(root, info)
    if len(args) > 2:
        candidate(root, info, args[1], args[2:], command)

    def load(name):
        return json.loads((root / name / "metrics.json").read_text())

    if len(args) > 2:
        groups[args[1]] = [load(f"candidate-{args[1]}")]
    real = {n: load(n) for n in info["real"]}
    info["uneven"] = workload.uneven(real, wanted(root, info))
    rows = table([*real.values()], groups)
    text = show(rows, info)
    stem = args[1] if len(args) > 2 else "incumbents"
    (root / f"{stem}.md").write_text(text + "\n")
    (root / f"{stem}.json").write_text(json.dumps(rows, indent=1))
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
