"""Is a simulated run as close to real runs as real runs are to each other?

For every measure, the gap between simulated reads and the judged runs is divided by the gap between other real runs (the
calibration runs) and the same judged runs. 1 means that simulated reads differ from a real run as much as another real run
does. MARGIN is fixed beforehand and does not depend on any extreme run. Runs, not reads, are the units of all intervals.

equivalent     the ratio is surely below the margin
outside        surely above it
inconclusive   the runs at hand cannot tell. This is not a pass
not applicable the platform has no such measure

Runs are compared on one genome only. Several panels, one for each genome, give one verdict together. The primary measures of
protocol.json decide and are corrected for each other. All others are described, as a family of their own.

python benchmark/fidelity.py TOOL PANEL ... judged runs and calibration runs are taken from manifest.json
python benchmark/fidelity.py power          how many runs are needed
"""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import t as student

# A tool that always writes the average run has 0.7. At 1.25 its reads lie 1.3 standard deviations of real runs away from the
# average run, further than about four in five real runs.
MARGIN, LEVEL, FEWEST = 1.25, 0.05, 4


def middle(ours, theirs):
    """Mean gap of simulated reads over that of calibration runs. A judged run counts once, however many calibration runs share
    its genome."""
    there = ~np.isnan(theirs)
    some = there.any(0)
    return ours[some].mean() / (np.where(there, theirs, 0).sum(0)[some] / there.sum(0)[some]).mean()


def ratio(ours, theirs):
    """Log of the mean gap of simulated reads over that of calibration runs, its standard error and degrees of freedom.
    `ours` holds one gap per judged run, `theirs` one row per calibration run, empty (nan) where their genomes differ. Every run
    is left out once (jackknife)."""
    ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)

    value = lambda a, b: np.log(middle(a, b))
    spread = lambda x: (len(x) - 1) / len(x) * ((x - x.mean()) ** 2).sum()
    judged = np.array([value(np.delete(ours, j), np.delete(theirs, j, 1)) for j in range(len(ours))])
    others = np.array([value(ours, np.delete(theirs, i, 0)) for i in range(len(theirs))])
    a, b = spread(judged), spread(others)
    # Welch and Satterthwaite: two sources of error of unequal size.
    df = (a + b) ** 2 / max(1e-300, a * a / (len(ours) - 1) + b * b / (len(theirs) - 1))
    return value(ours, theirs), np.sqrt(a + b), df


def holm(p):
    """p-values that hold for all questions of a family together."""
    order, out, worst = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def judge(measures, margin=MARGIN, level=LEVEL):
    """Verdict for each measure. `measures` gives for each name the gaps of simulated reads and of calibration runs."""
    out, asked = {}, []
    for name, (ours, theirs) in measures.items():
        if ours is None or theirs is None:
            out[name] = dict(verdict="not applicable")
        elif len(ours) < FEWEST or len(theirs) < FEWEST:
            value = float(middle(np.asarray(ours, float), np.asarray(theirs, float))) if np.nansum(theirs) > 0 else None  # a description, without interval
            out[name] = dict(verdict="inconclusive", ratio=value, why=f"{len(ours)} judged and {len(theirs)} calibration runs, {FEWEST} of each are needed")
        elif not np.nansum(theirs):
            # All real runs agree exactly, so any difference is one.
            out[name] = dict(verdict="outside" if np.any(ours) else "equivalent", ratio=None)
        elif not np.any(ours):
            out[name] = dict(verdict="equivalent", ratio=0.0)
        else:
            value, error, df = ratio(ours, theirs)
            error = max(error, 1e-9)
            z = (value - np.log(margin)) / error
            # The ratio leans to the right with few runs, so failing a tool takes the stricter count of runs.
            below, above = student.cdf(z, df), student.sf(z, min(len(ours), len(theirs)) - 1)
            half = student.ppf(1 - level, df) * error
            out[name] = dict(ratio=float(np.exp(value)), low=float(np.exp(value - half)), high=float(np.exp(value + half)), runs=[len(ours), len(theirs)])
            asked.append((name, below, above))
    if asked:
        for (name, _, _), low, high in zip(asked, holm([a[1] for a in asked]), holm([a[2] for a in asked])):
            out[name] |= dict(p_equivalent=float(low), p_outside=float(high), verdict="equivalent" if low < level else "outside" if high < level else "inconclusive")
    return {n: out[n] for n in measures}


# Real reads enter a panel because they map to its genome, so no share of unmapped ones can be compared.
CHOSEN = {"unmapped %"}


def measures(sets):
    """Gaps for every measure of the scorecard. `sets` holds simulated, judged and calibration runs for each genome. Seeds of a
    tool are averaged, they are no independent runs."""
    from score import SHAPES, gaps, scalars
    tables = [([[gaps(s, r) for r in judged] for s in simulated], [[gaps(c, r) for r in judged] for c in calibration]) for simulated, judged, calibration in sets]
    out = {}
    for name in dict.fromkeys(n for _, judged, _ in sets for n in [*scalars(judged[0]), *SHAPES]):
        ours, blocks = [], []
        for a, b in tables:
            a, b = ([[g.get(name) for g in row] for row in x] for x in (a, b))
            known = [j for j in range(len(a[0])) if all(row[j] is not None for row in [*a, *b])]
            ours += [float(np.mean([row[j] for row in a])) for j in known]
            blocks += [[[row[j] for j in known] for row in b]] if known else []
        out[name] = (ours, together(blocks)) if ours and name not in CHOSEN else (None, None)
    return out


def together(blocks):
    """One table of all genomes. Runs of different genomes are never compared."""
    table, i, j = np.full((sum(len(b) for b in blocks), sum(len(b[0]) for b in blocks)), np.nan), 0, 0
    for b in blocks:
        table[i:i + len(b), j:j + len(b[0])] = b
        i, j = i + len(b), j + len(b[0])
    return table


def split(names, book):
    """Judged and calibration runs of a panel. Without calibration runs of their own, development panels borrow training runs, or
    else every second run. That is enough for a description, never for a verdict."""
    part = {r["run"]: r["part"] for r in book}
    run = lambda n: n.split("-", 1)[1] if n.startswith(("train-", "valid-")) else n
    calibration = [n for n in names if part.get(run(n)) == "calibration"]
    borrowed = not 0 < len(calibration) < len(names)
    if borrowed:
        calibration = [n for n in names if n.startswith("train-")]
        if not 0 < len(calibration) < len(names):
            calibration = sorted(names)[1::2]
    judged = [n for n in names if n not in calibration]
    return judged, calibration, borrowed


def verdicts(found, primary):
    """The primary measures are one family, all others another."""
    first = judge({n: found.get(n, (None, None)) for n in primary})
    return {n: dict(m, primary=True) for n, m in first.items()} | {n: dict(m, primary=False) for n, m in judge({n: x for n, x in found.items() if n not in primary}).items()}


def panel(tool, *names):
    from score import PANELS
    here = Path(__file__)
    book, sets, runs, loose = json.loads(here.with_name("manifest.json").read_text()), [], [[], []], False
    book = book["runs"] + [dict(run=r[0], part=r[3]) for d in book["draws"].values() for r in d["runs"]]
    for name in names:
        root = PANELS / name
        info = json.loads((root / "panel.json").read_text())
        load = lambda ns: [json.loads((root / n / "metrics.json").read_text()) for n in ns]
        judged, calibration, borrowed = split(info["real"], book)
        ours = sorted(p.name for p in root.glob(f"candidate-{tool}-*") if (p / "metrics.json").exists()) or [n for n in info["baselines"] if n.startswith(f"{tool}-")]
        if not (ours and judged and calibration):
            raise SystemExit(f"{name}: {len(ours)} sets of {tool}, {len(judged)} judged and {len(calibration)} calibration runs")
        sets.append([load(x) for x in (ours, judged, calibration)])
        runs, loose = [runs[0] + judged, runs[1] + calibration], loose or borrowed
    primary = json.loads(here.with_name("protocol.json").read_text())["fidelity"]["primary"]["short" if info["preset"] == "sr" else "long"]
    found = verdicts(measures(sets), primary)
    if loose:  # borrowed runs never decide
        found = {n: dict(m, verdict=m["verdict"] if m["verdict"] == "not applicable" else "description") for n, m in found.items()}
    return dict(panels=names, tool=tool, judged=runs[0], calibration=runs[1], borrowed=loose, measures=found)


def show(result):
    f = lambda x: "-" if x is None else f"{x:.2f}"
    lines = [f"# {', '.join(result['panels'])}: {result['tool']}", "", f"Judged runs: {', '.join(result['judged'])}. Calibration runs: {', '.join(result['calibration'])}{' (borrowed, so this is a description)' if result['borrowed'] else ''}.", "",
             "| Measure | Gap to real runs, in gaps between real runs | 90% interval | Verdict |", "|---|---:|---|---|"]
    for name, m in result["measures"].items():
        interval = f"{f(m['low'])} to {f(m['high'])}" if "low" in m else "-"
        lines.append(f"| {'**' + name + '**' if m['primary'] else name} | {f(m.get('ratio'))} | {interval} | {m['verdict']} |")
    return "\n".join(lines)


def trial(rng, judged, calibration, shift, tail=False, genomes=None):
    """Gaps of one measure when simulated reads lie `shift` standard deviations from the average of real runs. `genomes` gives the
    pairs of runs for each genome."""
    draw = (lambda n: rng.standard_t(5, n) / (5 / 3) ** 0.5) if tail else rng.standard_normal
    x, y = draw(judged), draw(calibration)
    gap = np.abs(y[:, None] - x)
    return np.abs(x - shift), gap if genomes is None else np.where(np.equal.outer(*[np.repeat(range(len(genomes)), genomes)] * 2), gap, np.nan)


def power(judged, calibration, shift, family=26, repeats=400, seed=1, tail=False, genomes=None):
    """Share of verdicts for a measure when all measures of a family lie `shift` away."""
    rng, count = np.random.default_rng(seed), dict(equivalent=0, outside=0, inconclusive=0)
    for _ in range(repeats):
        for m in judge({str(i): trial(rng, judged, calibration, shift, tail, genomes) for i in range(family)}).values():
            count[m["verdict"]] += 1
    return {k: v / repeats / family for k, v in count.items()}


if __name__ == "__main__":
    if sys.argv[1:] == ["power"]:
        print("| Runs of each kind | Genomes, runs of each | Average run: found equivalent | On the margin: wrongly equivalent | On the margin: wrongly outside | 3 SD away: found outside |\n|---:|---|---:|---:|---:|---:|")
        for genomes in ([4], [8], [12], [20], [5, 3, 2, 1, 1], [6, 2, 1, 1, 1, 1]):
            n = sum(genomes)
            a, b, c = (power(n, n, x, family=k, repeats=r, genomes=genomes) for x, k, r in ((0, 8, 100), (1.34, 1, 1500), (3, 8, 100)))
            print(f"| {n} | {', '.join(map(str, genomes))} | {a['equivalent']:.0%} | {b['equivalent']:.1%} | {b['outside']:.1%} | {c['outside']:.0%} |", flush=True)
    else:
        print(show(panel(*sys.argv[1:])))
