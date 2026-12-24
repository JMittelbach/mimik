"""Measure generation and compression separately on equal paired workloads."""

import json
import os
import platform
import shutil
from pathlib import Path
from tempfile import mkdtemp

from metrics import reads
from run import fixtures, measure


def main():
    Path("data").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="scale-", dir="data"))
    print(root, flush=True)
    fixtures(root)
    info = dict(
        os=platform.platform(),
        cpu=next(
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in line
        ),
        ram=Path("/proc/meminfo").read_text().splitlines()[0],
        free_bytes=shutil.disk_usage(root).free,
        cache="uncontrolled, no eviction",
    )
    (root / "host.json").write_text(json.dumps(info))
    for pairs in (2000, 20000):
        for seed in (11, 23):
            for threads in (1, 2):
                for tool in ("art", "wgsim"):
                    folder = root / f"{tool}-{seed}-{pairs}-{threads}"
                    folder.mkdir()
                    names = ["reads1.fq", "reads2.fq"]
                    if tool == "art":
                        cmd = [
                            "art_illumina",
                            "-ss",
                            "HS25",
                            "-i",
                            "../ref.fa",
                            "-p",
                            "-l",
                            "150",
                            "-c",
                            str(pairs),
                            "-m",
                            "350",
                            "-s",
                            "35",
                            "-rs",
                            str(seed),
                            "-na",
                            "-o",
                            "reads",
                        ]
                    else:
                        cmd = [
                            "wgsim",
                            "-r",
                            "0",
                            "-d",
                            "350",
                            "-s",
                            "35",
                            "-N",
                            str(pairs),
                            "-1",
                            "150",
                            "-2",
                            "150",
                            "-S",
                            str(seed),
                            "../ref.fa",
                            *names,
                        ]
                    # Both generators are serial. Limit process affinity and vary pigz workers.
                    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))[:threads]))
                    gen = measure(folder, ["taskset", "-c", cpus, *cmd], "stdout.log", "generate")
                    compression = measure(
                        folder,
                        ["taskset", "-c", cpus, "pigz", "-n", "-k", "-p", str(threads), *names],
                        "pigz.txt",
                        "gzip",
                    )
                    paths = [folder / (n + ".gz") for n in names]
                    metrics = reads(paths)
                    if metrics["reads"] != pairs * 2 or metrics["bases"] != pairs * 300:
                        raise ValueError(f"quantity mismatch in {folder}")
                    elapsed = gen["wall_s"] + compression["wall_s"]
                    result = dict(
                        tool=tool,
                        seed=seed,
                        pairs=pairs,
                        threads=threads,
                        generation=gen,
                        compression=compression,
                        pairs_s=pairs / elapsed,
                        bases_s=metrics["bases"] / elapsed,
                        compressed=sum(p.stat().st_size for p in paths),
                        retained=sum(p.stat().st_size for p in folder.iterdir()),
                    )
                    with (root / "scaling.jsonl").open("a") as out:
                        print(json.dumps(result), file=out)
                    print(folder.name, round(result["pairs_s"]), flush=True)


def compressed_route(folder):
    """Time gzip on the native FASTQ layout. Keep BAM conversion as a separate stage."""
    if not (folder / "generate.tsv").exists():
        return None
    outputs = sorted(p.name for p in folder.iterdir() if p.suffix in (".fq", ".fastq"))
    if "interleaved.fq" in outputs:
        outputs = ["interleaved.fq"]
    if not outputs:
        return None
    files = [folder / p for p in outputs]
    stats = []
    for label in ("generate", "convert"):
        tsv = folder / (label + ".tsv")
        if tsv.exists():
            stats.append(list(map(float, tsv.read_text().split())))
    sizes = 0
    for i, name in enumerate(outputs):
        target = folder / (name + ".gz")
        if not target.exists():
            measure(folder, ["pigz", "-n", "-p", "1", "-c", name], name + ".partial", f"gzip{i}")
            (folder / (name + ".partial")).rename(target)
        sizes += target.stat().st_size
        stats.append(list(map(float, (folder / f"gzip{i}.tsv").read_text().split())))
    metrics = json.loads((folder / "metrics.json").read_text())
    wall = sum(s[0] for s in stats)
    return dict(
        native=outputs,
        raw_bytes=sum(p.stat().st_size for p in files),
        compressed_bytes=sizes,
        generate_s=stats[0][0],
        total_s=wall,
        cpu_s=sum(s[1] + s[2] for s in stats),
        peak_kib=max(s[3] for s in stats),
        bases_s=metrics["bases"] / wall if wall else None,
        reads_s=metrics["reads"] / wall if wall else None,
    )


if __name__ == "__main__":
    main()
