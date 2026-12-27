"""The final test from the first download to the table. Finished steps are skipped, so it goes on where it was interrupted.

python benchmark/final.py rehearse   the same steps on training and development data, with models that are already known
python benchmark/final.py final      panels A to D. Refuses before everything is frozen
python benchmark/final.py table      the results of whatever is finished, also in data/final/final/table.md

Panel E, the speed test, needs an idle computer and is started by hand: python benchmark/speed.py PROFILE
"""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from freeze import frozen
from provenance import HERE
from score import PANELS

HOME = PANELS.parent / "final"
DRAWN = ("novaseq-6000", "miseq", "novaseq-x", "hiseq-2500", "nextseq-2000")
# Panels of people whose reads no model learned from, with several runs of one flow cell type. Described only.
PEOPLE = ("hiseq-2500-38", "ont-r10-sup-38", "ont-r10-sup-HG004", "ont-r10-hac-38", "revio-hifi-38", "sequel2-hifi-38", "sequel2-hifi-20kb-38", "sequel2-hifi-20kb-HG004")
ONCE = ("hiseq-2500:HG001", "sequel2-hifi-20kb:HG001")
OWN = ("novaseq-6000", "miseq", "novaseq-x", "hiseq-2500", "ont-r10-sup", "ont-r10-hac", "revio-hifi", "sequel2-hifi", "sequel2-hifi-20kb")
CALLED = ("novaseq-6000", "sequel2-hifi-20kb")
NAMES = dict(mimik="Mimik", varied="Mimik with --vary-run", art="ART", iss="InSilicoSeq", badread="Badread", cycsim="CycSim")


def profile_of(panel):
    return max((p for p in {*DRAWN, *OWN} if panel.startswith(p)), key=len)


def model_of(profile, part):
    return f"data/models/{profile}.mimik" if part == "final" else f"data/models-before-20261227/{profile}.mimik"


def panels(profile, part):
    """Panels of the drawn runs of a platform, one for each genome."""
    return sorted(p.name for p in PANELS.glob(f"{profile}-{part}-*") if "@" not in p.name and (p / "panel.json").exists())


def steps(part):
    """Every stage with its commands. Commands of a stage do not depend on each other. A stage is asked for when the ones before
    it are finished, as only then its panels exist."""
    drawn, people, once, own, called = (DRAWN, PEOPLE, ONCE, OWN, CALLED) if part == "final" else (DRAWN, ("ont-r10-hac-many-train",), (), ("novaseq-x", "miseq", "ont-r10-hac"), ("novaseq-6000",))
    model = lambda p: model_of(p, part)
    yield "build", 2, [*((f"drawn-{p}", ["drawn.py", part, p, model(p)]) for p in drawn), *([("hg001-fetch", ["windows.py", "fetch"])] if once else [])]
    # Panels of people exist already. Building them again changes only what no longer fits, such as competitors that learned from
    # a former training set. Panels of one platform share their competitors, so they follow each other.
    fresh = [[x.replace("-38", "").replace("-HG", ":HG") for x in people if profile_of(x) == p] + [x for x in once if x.startswith(f"{p}:")] for p in OWN if part == "final"]
    yield "people", 2, [(f"build-{x[0].partition(':')[0]}", ["windows.py", *x]) for x in fresh if x]
    named = [*people, *(x.replace(":", "-") for x in once)]
    yield "score", 2, [(f"score-{n}", ["hg002.py", n, model(profile_of(n)), f"{part} test, described only"]) for n in named]
    yield "classifier", 4, [(f"realism-{n}", ["realism.py", n]) for n in [*(x for p in drawn for x in panels(p, part)), *named]]
    yield "own data", 3, [(f"custom-{p}", ["custom.py", p, model(p)]) for p in own]
    yield "calling", 2, [(f"calling-{p}", ["calling.py", p, model(p)]) for p in called]
    yield "behaviour", 1, [("behaviour", ["behaviour.py", *(f"{p}-HG003" for p in called)])]


def step(home, name, command):
    if (home / f"{name}.done").exists():
        return name, 0, 0
    start = time.monotonic()
    with (home / f"{name}.log").open("w") as log:
        code = subprocess.run([sys.executable, "-W", "ignore", str(HERE / command[0]), *command[1:]], stdout=log, stderr=subprocess.STDOUT).returncode
    if code == 0:
        (home / f"{name}.done").touch()
    return name, code, time.monotonic() - start


def main(part):
    home = HOME / part
    home.mkdir(parents=True, exist_ok=True)
    for stage, width, jobs in steps(part):
        if part == "final":
            frozen()
        print(time.strftime("%H:%M"), stage, len(jobs), "steps", flush=True)
        with ThreadPoolExecutor(width) as pool:
            bad = []
            for name, code, took in pool.map(lambda x: step(home, *x), jobs):
                print(time.strftime("%H:%M"), " ", name, "failed" if code else f"{took / 60:.1f} min", flush=True)
                bad += [name] * bool(code)
        if bad:
            raise SystemExit(f"Stopped after {stage}: {', '.join(bad)} failed, see {home}")
    print(time.strftime("%H:%M"), "all steps are finished", flush=True)


def complete(panel):
    """Whether a panel of drawn runs still holds runs of both kinds. Runs may be dropped by the rules, and a genome with one kind
    left has nothing to compare."""
    part = {r[0]: r[3] for d in json.loads((HERE / "manifest.json").read_text())["draws"].values() for r in d["runs"]}
    return {part.get(r) for r in json.loads((PANELS / panel / "panel.json").read_text())["real"]} >= {"calibration", "final"}


def tools_of(names):
    """Tools whose reads are in all of these panels."""
    found = []
    for n in names:
        info = json.loads((PANELS / n / "panel.json").read_text())
        mine = [p.name.removeprefix("candidate-") for p in (PANELS / n).glob("candidate-*") if "@" not in p.name and (p / "metrics.json").exists()]
        found.append({x.rsplit("-", 1)[0] for x in [*info["baselines"], *mine]})
    return [t for t in NAMES if all(t in f for f in found)]


def counted(found):
    """Primary measures of panel C by verdict, or by the side of the margin where nothing can be decided."""
    first = [m for m in found["measures"].values() if m["primary"] and m["verdict"] != "not applicable"]
    if found["borrowed"] or not any("low" in m for m in first):
        known = [m["ratio"] for m in first if m.get("ratio") is not None]
        return f"{sum(x < 1.25 for x in known)} of {len(known)} nearer than the margin"
    n = {k: sum(m["verdict"] == k for m in first) for k in ("equivalent", "outside", "inconclusive")}
    return ", ".join(f"{v} {k}" for k, v in n.items() if v)


def overview(profile, names, kind):
    """One row for each tool on the panels of a platform, from panels A and C."""
    import fidelity
    import realism
    rows, tables = [], [json.loads((PANELS / n / "realism.json").read_text()) for n in names]
    broken = [f"{n}: {x}" for n, t in zip(names, tables) for x in realism.sound(t)]
    for tool in tools_of(names):
        a = realism.closer(tables, tool)
        try:
            c = counted(fidelity.panel(tool, *names))
        except SystemExit:  # one real run has no other to compare with
            c = "-"
        decided = kind == "verdict" and tool != "varied"
        extra = f" ({a['low']:+.3f} to {a['high']:+.3f})" if "extra" in a else ""
        rows.append(f"| {profile} | {NAMES[tool]} | {a['mean']:.3f} | {'-' if a['real'] is None else format(a['real'], '.3f')} | {format(a['extra'], '+.3f') if 'extra' in a else '-'}{extra} | "
                    f"{'controls failed' if broken else a['verdict'] if decided else 'description'} | {c} | {'**verdict**' if decided else 'description'} |")
    return rows, broken


def table(part="final"):
    """What the panels say, tool beside tool. Nothing is left out."""
    head = ["| Platform | Tool | A: found by a classifier | Real runs among each other | Further away than a real run by (90% interval) | A | C: eight primary measures | Counts as |", "|---|---|---:|---:|---|---|---|---|"]
    lines, broken, lost = ["## Drawn runs of other laboratories", "", *head], [], []
    for p in DRAWN:
        if names := [n for n in panels(p, part) if (PANELS / n / "realism.json").exists()]:
            runs = [r[3] for r in json.loads((HERE / "manifest.json").read_text())["draws"][p]["runs"]]
            kept = [n for n in names if part != "final" or complete(n)]
            lost += [n for n in names if n not in kept]
            rows, bad = overview(p, kept or names, "verdict" if kept and min(runs.count("calibration"), runs.count("final")) >= 4 else "description")
            lines, broken = lines + rows, broken + bad
    if lost:
        lines += ["", f"Not used, as only calibration runs or only final runs are left: {', '.join(lost)}."]
    lines += ["", "## Human genomes", "", *head]
    for n in [*PEOPLE, *(x.replace(":", "-") for x in ONCE)]:
        if (PANELS / n / "realism.json").exists() and (HOME / part / f"realism-{n}.done").exists():
            rows, bad = overview(n, [n], "description")
            lines, broken = lines + rows, broken + bad
    lines += ["", "## Training on somebody's own run (panel B)", "", "| Platform | Set | Found by a classifier (95% interval) |", "|---|---|---|"]
    for p in OWN:
        file = PANELS / f"{p}-own" / "custom.json"
        if file.exists() and (HOME / part / f"custom-{p}.done").exists():
            lines += [f"| {p} | {r['tool']} | {r['auc']:.3f} ({r['low']:.3f} to {r['high']:.3f}) |" for r in json.loads(file.read_text()) if r["features"] == "all"]
    for p in CALLED:
        file = HOME / part / "behaviour.log"
        if p == CALLED[0] and (HOME / part / "behaviour.done").exists():
            lines += ["", "## Variant calling (panel D)", "", file.read_text().strip()]
    lines += ["", "Controls hold in every panel." if not broken else "Controls failed: " + "; ".join(broken)]
    text = "\n".join(lines)
    (HOME / part / "table.md").write_text(text + "\n")
    return text


if __name__ == "__main__":
    if sys.argv[1:] in (["rehearse"], ["final"]):
        main(sys.argv[1])
    elif sys.argv[1:2] == ["table"]:
        print(table(*sys.argv[2:3]))
    else:
        raise SystemExit(__doc__)
