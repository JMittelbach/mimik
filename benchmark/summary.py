"""One table over all panels scored with hg002.py. Counts endpoints within real variation and where each tool is closest."""

import json
import sys

from score import PANELS, table


def main(suffixes):
    print("| Panel | Real runs | Tool | Within real variation | Closest to real | Substitutions, inserted, deleted per Mb |\n|---|---:|---|---:|---:|---|")
    for root in sorted(p for p in PANELS.iterdir() if p.name.endswith(tuple(suffixes)) and (p / "mimik.md").exists()):
        info = json.loads((root / "panel.json").read_text())
        load = lambda name: json.loads((root / name / "metrics.json").read_text())
        groups = {}
        for name in info["baselines"]:
            groups.setdefault(name.rsplit("-", 1)[0], []).append(load(name))
        groups["mimik"] = [load(p.name) for p in sorted(root.glob("candidate-mimik-*"))]
        rows = [r for r in table([load(n) for n in info["real"]], groups) if all(t.get("gap") is not None for t in r["tools"].values())]
        rate = lambda get: ", ".join(f"{get(next(r for r in rows if r['endpoint'] == n)):.4g}" for n in ("substitutions /Mb", "inserted bases /Mb", "deleted bases /Mb"))
        print(f"| {root.name} | {len(info['real'])} | real | | | {rate(lambda r: r['real'])} |")
        for tool in groups:
            near = sum(r["tools"][tool]["gap"] <= min(t["gap"] for t in r["tools"].values()) for r in rows)
            inside = sum(bool(r["tools"][tool]["close"]) for r in rows)
            inside = f"{inside}/{len(rows)}" if len(info["real"]) > 1 else "one run"
            print(f"| | | {tool} | {inside} | {near}/{len(rows)} | {rate(lambda r: r['tools'][tool]['value'])} |")
        for name in info.get("failed", []):
            print(f"| | | {name} | failed | | |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["-38", "-lab"])
