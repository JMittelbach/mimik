"""The final test may be opened once, after everything that shapes its result is fixed.

python benchmark/freeze.py         tell whether the methods are frozen and what changed since
python benchmark/freeze.py write   freeze them: protocol, manifest, code, tools and models, all committed
"""

import hashlib
import json
import sys
from pathlib import Path

from provenance import HERE, code, git, sha

FILE = HERE / "freeze.json"
MODELS = HERE.parent / "data/models"
DOCUMENTS = ("PROTOCOL.md", "protocol.json", "manifest.json", "datasets.json", "pools.json", "models.json")


def now():
    """Everything that shapes a result. Of final.json and haploid.json only the sources count, as checksums follow at the first
    download."""
    final = [{k: v for k, v in item.items() if k != "sha256"} for item in json.loads((HERE / "final.json").read_text())]
    microbes = {k: v for k, v in json.loads((HERE / "haploid.json").read_text()).items() if k != "sha256"}
    # What sealed runs hold is written into the draw when they are opened. The draw itself stays.
    drawn = {p: [r if r["part"] == "open" else {k: v for k, v in r.items() if k not in ("seen", "why", "kind")} for r in x["runs"]] for p, x in json.loads((HERE / "gathered.json").read_text()).items()}
    drawn = hashlib.sha256(json.dumps(drawn, sort_keys=True).encode()).hexdigest()
    return dict(documents={n: sha(HERE / n) for n in DOCUMENTS}, final=final, microbes=microbes, drawn=drawn, code=code(sorted(p.name for p in HERE.glob("*.py"))), tools=sha(HERE.parent / "pixi.lock"),
                simulator=sha(HERE.parent / "target/release/mimik"), models={p.name: sha(p) for p in sorted(MODELS.glob("*.mimik"))})


def changes():
    """What differs from the frozen state, or None if nothing was ever frozen."""
    if not FILE.exists():
        return None
    then, today = json.loads(FILE.read_text())["state"], now()
    return [k for k in today if then.get(k) != today[k]]


def frozen():
    """Refuses any step of the final test before the methods are frozen, or once they changed."""
    found = changes()
    if found is None:
        raise SystemExit("The final test is sealed. Its methods are not frozen yet, see benchmark/PROTOCOL.md")
    if found:
        raise SystemExit(f"The final test is sealed. Changed since the methods were frozen: {', '.join(found)}")


def write():
    if FILE.exists():
        raise SystemExit("Already frozen. A second freeze would allow a second look")
    if git("status", "--porcelain"):
        raise SystemExit("Commit everything first, so that the frozen state can be found again")
    FILE.write_text(json.dumps(dict(commit=git("rev-parse", "HEAD"), state=now()), indent=1) + "\n")
    print("Frozen. Commit benchmark/freeze.json")


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        write()
    else:
        found = changes()
        print("Not frozen" if found is None else f"Frozen, but changed: {', '.join(found)}" if found else "Frozen and unchanged")
