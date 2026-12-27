"""The development study on whole reads, as pages. Run anatomy.py, portrait.py, character.py and stability.py first.

python benchmark/study.py OLD NEW [CHARACTER]   e.g. mimik final char

Writes results/study/PROFILE.md with figures and every run by itself, and benchmark/STUDY.md with the overview.
"""

import json
import shutil
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from anatomy import BASE, HOME
from portrait import show

HERE = Path(__file__).parent
OUT = Path("results/study")


def read(profile, name):
    f = HOME / profile / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def number(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1), *("| " + " | ".join(r) + " |" for r in rows), ""]


def before_after(profiles, old, new):
    """Every relationship by profile: distance to real runs, 1 = distance of two real runs."""
    ties = {p: (read(p, f"ties-{old}"), read(p, f"ties-{new}")) for p in profiles}
    kinds = list(dict.fromkeys(k for a, b in ties.values() for k in (b or a or {"rows": {}})["rows"]))
    cell = lambda p, k: " → ".join(number(t["rows"][k]["ratio"]) if t and k in t["rows"] else "" for t in ties[p]).strip(" →") or ""
    return table(["Relationship", *profiles], [[k, *(cell(p, k) for p in profiles)] for k in kinds])


def group(sets, start):
    return [v for n, v in sets.items() if n.startswith(start)]


def rare(profile, old, new):
    """Share of extreme reads and of all errors they hold: range of the real runs, then mean of the simulations."""
    a, b, out = read(profile, f"tails-{old}"), read(profile, f"tails-{new}"), []
    for k, e in (b or {"extreme": {}})["extreme"].items():
        real = group(e["sets"], "train-") + group(e["sets"], "new-")
        of = lambda key: f"{min(x[key] for x in real):.2g} to {max(x[key] for x in real):.2g}"
        mean = lambda d, label, key: f"{np.mean([x[key] for x in group(d['extreme'][k]['sets'], label + '-')]):.2g}" if d and k in d["extreme"] else "-"
        out.append([profile, k, number(e["limit"]), str(sum(x["reads"] for x in real)), of("share"), mean(a, old, "share"), mean(b, new, "share"), of("errors"), mean(a, old, "errors"), mean(b, new, "errors")])
    return out


def runs(profile, labels):
    """Spread between runs, and the distance to runs that no model saw."""
    judge, loo, out = read(profile, "judge") or {}, read(profile, "loo"), [profile]
    spread = [read(profile, f"spread-{x}") for x in labels]
    out.append(str(len(next((s for s in spread if s), {"real": []})["real"])))
    out += [number(np.median([r["ratio"] for r in s["rows"].values() if r["ratio"] is not None])) if s else "-" for s in spread]
    for x in labels:
        unseen = [np.mean([v for v in got.values() if v is not None]) for n, got in judge.get(x, {}).items() if n.startswith("new-")]
        out.append(f"{np.mean(unseen):.3f} ({len(unseen)})" if unseen else "-")
    return [*out, *(f"{np.mean([v for r in loo[k] for v in [r['value'] if isinstance(r, dict) else r]]):.3f}" if loo else "too few runs" for k in ("average", "character"))]


def outside(profile, old, new):
    """Properties of a run whose simulated mean no real run reaches."""
    a, b = read(profile, f"spread-{old}"), read(profile, f"spread-{new}")
    for k, r in (b or {"rows": {}})["rows"].items():
        mean, _, low, high = r["real"]
        if not low <= r["ours"][0] <= high:
            yield [profile, k, f"{number(mean)} ({number(low)} to {number(high)})", number(a["rows"][k]["ours"][0]) if a and k in a["rows"] else "-", number(r["ours"][0])]


def origin(profile, name):
    """What the manifest knows about a run: library, donor, study."""
    key = name.split("-", 1)[1]
    found = [r for r in json.loads((HERE / "manifest.json").read_text())["runs"] if key in f"{r.get('run')} {r.get('flowcell')} {r.get('source')}"]
    r = next((r for r in found if r["profile"].startswith(profile)), found[0] if found else {})
    return dict(library=r.get("library") or key, donor=r.get("donor") or key, study=r.get("study") or key)


def tied(a, b):
    """The closest tie of two runs. The same person or strain in another study is no tie."""
    if a["study"] != b["study"]:
        return "study differs"
    return "same library" if a["library"] == b["library"] else "same donor" if a["donor"] == b["donor"] else "same study"


def kinship(profile, new):
    """How far apart two real runs are by what they share: median over properties of their difference in SDs of all runs."""
    x = (read(profile, f"spread-{new}") or {}).get("each", {})
    if len(x) < 2:
        return [profile, str(len(x)), *["-"] * 7]
    real, from_ = list(x), {n: origin(profile, n) for n in x}
    rows = np.array([[x[n][k] for k in x[real[0]]] for n in real], float)
    sd = rows.std(0, ddof=1)
    rows = rows[:, np.isfinite(sd) & (sd > 0)] / sd[np.isfinite(sd) & (sd > 0)]
    apart = {}
    for i, j in combinations(range(len(real)), 2):
        apart.setdefault(tied(from_[real[i]], from_[real[j]]), []).append(np.median(abs(rows[i] - rows[j])))
    many = [str(len({v[k] for v in from_.values()})) for k in ("library", "donor", "study")]
    return [profile, str(len(real)), *many, *(f"{np.mean(apart[k]):.2f} ({len(apart[k])})" if k in apart else "-" for k in ("same library", "same donor", "same study", "study differs"))]


def luck(profile, old, new):
    """Which measures moved by more than another training or simulation would move them."""
    d = read(profile, f"change-{old}-{new}")
    if d is None:
        return [profile, *["-"] * 7]
    count = lambda kind, v: str(sum(r["verdict"] == v for k, r in d["rows"].items() if k.startswith(kind)))
    worse = sorted(((r["after"] - r["before"], k.split(": ", 1)[1], r) for k, r in d["rows"].items() if r["verdict"] == "worse"), reverse=True)[:3]
    return [profile, *(count(kind, v) for kind in ("tie: ", "run: ") for v in ("better", "worse", "luck")), "; ".join(f"{k} {r['before']:.2f} → {r['after']:.2f}" for _, k, r in worse) or "none"]


def page(profile, labels):
    lines = [f"# {profile}", "", "Sets named `train-` are runs that the model learned from, `new-` are runs that it never saw."]
    for what, title in (("ties", "Relationships between properties"), ("tails", "Distributions and extreme reads"), ("spread", "Differences between runs"), ("gaps", "Long insertions and deletions")):
        for x in labels:
            d = read(profile, f"{what}-{x}")
            if d is None:
                continue
            lines += ["", f"## {title}: {x}", ""]
            figure = HOME / profile / f"{what}-{x}.png"
            if figure.exists():
                shutil.copy(figure, OUT / f"{profile}-{figure.name}")
                lines += [f"![{title}]({profile}-{figure.name})", ""]
            lines.append(show(what, d))
    (OUT / f"{profile}.md").write_text("\n".join(lines) + "\n")


def main(old, new, *more):
    labels = [old, new, *more]
    OUT.mkdir(parents=True, exist_ok=True)
    done = [p for p in BASE if read(p, f"ties-{new}")]
    for p in done:
        page(p, labels)
    short, long = [p for p in done if read(p, f"ties-{new}")["rows"].get("insert size and quality")], []
    long = [p for p in done if p not in short]
    lines = ["# Development study: whole reads", "", f"Written by `python benchmark/study.py {' '.join(labels)}` from development and validation runs only. `{old}` is the model before this round and `{new}` the one after it."
             + (f" `{more[0]}` is `mimik dna --vary-run`, whose every simulation is a run of its own." if more else ""), "",
             "Runs are the units. Figures and every run by itself are in `results/study/` after a run of the script.", "", "## Relationships between properties", "",
             f"Distance to real runs, `{old}` → `{new}`. 1 is the distance between two real runs, so values up to about 1 cannot be told from a real run.", ""]
    for some in (short, long):
        lines += before_after(some, old, new) if some else []
    if any(read(p, f"change-{old}-{new}") for p in done):
        lines += ["### Is that more than luck?", "", "A change counts if it is larger than two standard errors of what another training seed and simulation seed change. Relationships are distances to real runs, properties of a run their distance "
                  "from the mean of real runs in SDs.", ""]
        lines += table(["Profile", "Relationships better", "worse", "luck", "Run properties better", "worse", "luck", "Largest losses"], [luck(p, old, new) for p in done])
    lines += ["## Rare and extreme reads", "", "Limits hold 1% of the reads of the training runs. Shares in percent. Real is the range over runs, simulated the mean over seeds.", ""]
    lines += table(["Profile", "Extreme in", "Limit", "Real reads beyond", "Reads, real", old, new, "Errors, real", old, new], [r for p in done for r in rare(p, old, new)])
    lines += [f"## Run properties that `{new}` still misses", "", "Properties whose simulated mean lies outside the range of all real runs.", ""]
    lines += table(["Profile", "Property", "Real, mean (range)", old, new], [r for p in done for r in outside(p, old, new)])
    lines += ["## What the real runs share", "", "Runs of one library differ less than runs of different studies, so a ratio of 1 is a strict aim for some platforms and a loose one for others. "
              "Columns on the right: difference of two runs in SDs of all runs of the profile, median over properties, with the number of pairs.", ""]
    lines += table(["Profile", "Runs", "Libraries", "Donors or strains", "Studies", "Same library", "Same donor", "Same study", "Study differs"], [kinship(p, new) for p in done])
    lines += ["## Differences between runs", "", "Spread: median over properties of simulated / real spread, 1 is right. Unseen: mean distance (CRPS in real SDs, lower is better) to runs that no model saw, with their number. "
              "Left out: the same when each training run in turn is predicted from the others, by their average or by drawn characters.", ""]
    lines += table(["Profile", "Real runs", *(f"Spread {x}" for x in labels), *(f"Unseen {x}" for x in labels), "Left out: average", "Left out: character"], [runs(p, labels) for p in done])
    told = [t for p in done for t in [read(p, "told-" + "-".join(labels))] if t]
    if told:
        lines += ["## Can a classifier tell them from unseen runs?", "", "Area under the curve, 0.5 is best. The first row of each profile shows what other real runs get.", ""]
        lines += [x for t in told for x in [show("told", t), ""]]
    (HERE / "STUDY.md").write_text("\n".join(lines).rstrip() + "\n")
    print(f"{len(done)} profiles, {HERE / 'STUDY.md'} and {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
