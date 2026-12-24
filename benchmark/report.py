"""Generate paired regional uncertainty, quantities and resource tables."""

import json
import random
import sys
from itertools import combinations
from pathlib import Path
from statistics import median
from math import isfinite

from scipy.stats import binom, wasserstein_distance

from scaling import compressed_route
from sv import stratify


def bounds(values, quantile, alpha):
    """Distribution-free two-sided order-statistic interval. None denotes an open end."""
    x = sorted(values)
    if not 0 < quantile < 1 or not 0 < alpha < 1 or not all(map(isfinite,x)):
        raise ValueError("invalid interval input")
    if not x:
        return None,None
    lower=int(binom.ppf(alpha/2,len(x),quantile))
    upper=int(binom.isf(alpha/2,len(x),quantile))
    return x[lower-1] if lower else None, x[upper] if upper<len(x) else None


def classify(differences, real_gaps, safe_effect, family=1):
    """Independent cluster loss differences and separate matched calibration pairs."""
    if family<1 or not isinstance(family,int) or any(v<0 for v in real_gaps):
        raise ValueError("invalid family or negative absolute gap")
    if safe_effect is None or not isfinite(safe_effect) or safe_effect<=0:
        return "inconclusive"
    alpha=0.05/(2*family)
    lo,hi=bounds(differences,0.5,alpha)
    a,b=bounds(real_gaps,0.9,alpha)
    if lo is None or hi is None or a is None:
        return "inconclusive"
    # Even an unbounded upper limit on q90 is capped by a frozen safety margin.
    wide=safe_effect if b is None else min(b,safe_effect)
    narrow=min(a,safe_effect)
    if hi < -wide:
        return "win"
    if lo > wide:
        return "loss"
    if -narrow < lo and hi < narrow:
        return "tie"
    return "inconclusive"


def sign_power(n,probability,family=1):
    """One-direction power for crossing a fixed bound, excluding calibration uncertainty."""
    threshold=binom.isf(0.05/(4*family),n,0.5)
    return float(binom.sf(threshold,n,probability))


def distance(a,b):
    if not a or not b:
        return None
    return float(wasserstein_distance(list(map(int,a)),list(map(int,b)),list(a.values()),list(b.values())))


def rate(row):
    if not row.get("masked"):
        return None
    errors,n=row["masked"]["categories"].get("clean",(0,0))
    return errors/n if n else None


def discrepancies(a,b):
    x,y=rate(a),rate(b)
    return dict(identity_gap_pp=100*abs(a["identity"]-b["identity"]) if None not in (a["identity"],b["identity"]) else None,
                masked_substitution_gap_pp=100*abs(x-y) if None not in (x,y) else None,
                length_w1_bp=distance(a.get("length_counts"),b.get("length_counts")),
                quality_w1_phred=distance(a["qualities"],b["qualities"]),
                identity_w1_basis_points=distance(a.get("identity_basis_points"),b.get("identity_basis_points")),
                unmapped_gap_pp=100*abs(a["counts"].get("unmapped",0)/a["reads"]-b["counts"].get("unmapped",0)/b["reads"]))


def block_interval(first, second, repeats=1000):
    """Paired resampling of common 10 kb windows for mismatch-rate differences."""
    tables = [record["details"]["blocks"] for record in (first, second)]
    keys = sorted(
        set.intersection(
            *[
                {k.removesuffix("/aligned") for k in table if k.endswith("/aligned")}
                for table in tables
            ]
        )
    )
    if len(keys) < 2:
        return len(keys), None
    data = [[(t.get(k + "/error", 0), t[k + "/aligned"]) for t in tables] for k in keys]
    rng = random.Random(42)
    values = []
    for _ in range(repeats):
        sample = rng.choices(data, k=len(data))
        rates = [sum(x[i][0] for x in sample) / sum(x[i][1] for x in sample) for i in (0, 1)]
        values.append(100 * (rates[0] - rates[1]))
    values.sort()
    return len(keys), [values[int((repeats - 1) * p)] for p in (0.025, 0.975)]


def summarize(roots):
    records, resources, calls = {}, {}, []
    for root in roots:
        for path in sorted(root.rglob("metrics.json")):
            assay = path.parent.parent.name
            label = path.parent.name
            if label.startswith("reseq-"):
                assay = "sr"
            if label.startswith("nanosim-"):
                assay = "map-ont"
            if label.startswith("rsem-"):
                assay = "splice:sr"
            key = (assay, label)
            if key in records:
                raise ValueError(f"duplicate {key}, select one run of each suite")
            records[key] = json.loads(path.read_text())
        for path in sorted(root.rglob("calls.json")):
            for caller, row in json.loads(path.read_text()).items():
                sequence = "".join((path.parent.parent / "ref.fa").read_text().splitlines()[1:])
                row["strata"] = stratify(row, sequence)
                label = str(path.parent.relative_to(root))
                calls.append((label, caller, row))
        if (root / "scaling.jsonl").exists():
            for line in (root / "scaling.jsonl").read_text().splitlines():
                row = json.loads(line)
                key = (row["tool"], row["pairs"], row["threads"])
                resources.setdefault(key, []).append(row)
    report = [
        "# Development measurements",
        "",
        "Exploratory regional estimates. No equivalence or superiority claims.",
        "",
        "| Assay | Sample | Reads | N50 | Identity | Unmapped | MAPQ 0 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (assay, label), row in sorted(records.items()):
        c = row["counts"]
        identity = f'{row["identity"]:.3%}' if row["identity"] is not None else "NA"
        report.append(
            f"| {assay} | {label} | {row['reads']} | {row['n50']} | "
            f"{identity} | {c.get('unmapped', 0)} | {c.get('mapq0', 0)} |"
        )
    report.extend(
        [
            "",
            "## PASS insertion and deletion calls",
            "",
            "| Dataset | Caller | TP | FP | FN |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for label, caller, row in calls:
        report.append(f"| {label} | {caller} | {row['tp']} | {row['fp']} | {row['fn']} |")
    report.extend(
        [
            "",
            "## Generation plus gzip",
            "",
            "| Tool | Pairs | CPU limit | Repeats | Pairs/s median (range) | Max KiB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for (tool, pairs, threads), rows in sorted(resources.items()):
        speeds = [r["pairs_s"] for r in rows]
        peak = max(r[stage]["peak_kib"] for r in rows for stage in ("generation", "compression"))
        report.append(
            f"| {tool} | {pairs} | {threads} | {len(rows)} | {median(speeds):.0f} "
            f"({min(speeds):.0f}–{max(speeds):.0f}) | {peak:.0f} |"
        )
    comparisons = []
    for (assay, first), (other, second) in combinations(sorted(records), 2):
        if assay != other:
            continue
        a, b = records[assay, first], records[other, second]
        n, ci = block_interval(a, b) if assay in ("sr", "map-ont", "map-hifi") else (0, None)
        comparisons.append(
            dict(
                assay=assay,
                a=first,
                b=second,
                shared_blocks=n,
                mismatch_difference_pp_95=ci,
                **discrepancies(a,b),
            )
        )
    if calls:
        (roots[0] / "variants.json").write_text(json.dumps(calls, indent=2))
    return report, comparisons


if __name__ == "__main__":
    roots = [Path(name) for name in sys.argv[1:]]
    if not roots or any(not p.is_dir() for p in roots):
        raise SystemExit("Pass one existing run directory for each suite")
    report, comparisons = summarize(roots)
    routes = {}
    for root in roots:
        for path in sorted(root.rglob("metrics.json")):
            route = compressed_route(path.parent)
            if route:
                routes[str(path.parent)] = route
    (roots[0] / "routes.json").write_text(json.dumps(routes, indent=2))
    (roots[0] / "summary.md").write_text("\n".join(report) + "\n")
    (roots[0] / "comparisons.json").write_text(json.dumps(comparisons, indent=2))
