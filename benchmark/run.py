"""Run from the repository root with pixi run smoke."""

import gzip
import hashlib
import json
import os
import platform
import random
import threading
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

from metrics import alignments, reads


def fixtures(root):
    rng = random.Random(42)
    seq = "".join(rng.choices("ACGT", k=50000))
    # Two positive-strand transcripts with canonical GT-AG introns.
    tx = {}
    junctions = set()
    for name, start in (("a", 5000), ("b", 25000)):
        end = start + 500
        seq = seq[:start] + "GT" + seq[start + 2 : end - 2] + "AG" + seq[end:]
        tx[name] = seq[start - 1000 : start] + seq[end : end + 1000]
        junctions.add(("chr", start, end))
    (root / "ref.fa").write_text(">chr\n" + seq + "\n")
    (root / "tx.fa").write_text("".join(f">{k}\n{v}\n" for k, v in tx.items()))
    return {"chr": seq}, junctions


def stress_reference(root):
    rng = random.Random(75)

    def segment(gc):
        return "".join(rng.choices("ACGT", weights=(1 - gc, gc, gc, 1 - gc), k=10000))

    duplicate = segment(0.5)[:2500]
    repeats = "".join(base * n + "GATC" for base in "ACTG" for n in (4, 8, 12, 20))
    seq = (
        segment(0.25)
        + duplicate
        + segment(0.75)
        + repeats
        + "AC" * 80
        + "N" * 100
        + duplicate
        + segment(0.5)
    )
    (root / "ref.fa").write_text(">chr\n" + seq + "\n")
    return {"chr": seq}, set()


def stress_candidates(seed):
    for profile, length in (("MSv3", 250), ("HS25", 125), ("NS50", 75)):
        cmd = [
            "art_illumina",
            "-ss",
            profile,
            "-i",
            "../ref.fa",
            "-l",
            str(length),
            "-c",
            "1000",
            "-nf",
            "0",
            "-na",
            "-rs",
            str(seed),
            "-o",
            "short",
        ]
        if profile == "HS25":
            yield (
                "overlap",
                cmd + ["-p", "-m", "170", "-s", "10"],
                ["short1.fq", "short2.fq"],
                "sr",
                2000,
                False,
            )
        else:
            yield profile, cmd, ["short.fq"], "sr", 1000, False
    yield (
        "long",
        [
            "badread",
            "simulate",
            "--reference",
            "../ref.fa",
            "--quantity",
            "5x",
            "--length",
            "10000,5000",
            "--seed",
            str(seed),
        ],
        ["reads.fq"],
        "map-ont",
        None,
        True,
    )


def candidates(seed):
    yield (
        "badread",
        [
            "badread",
            "simulate",
            "--reference",
            "../ref.fa",
            "--quantity",
            "5x",
            "--length",
            "3000,1000",
            "--seed",
            str(seed),
        ],
        ["long.fq"],
        "map-ont",
        None,
        True,
    )
    yield (
        "art",
        [
            "art_illumina",
            "-ss",
            "HS25",
            "-i",
            "../ref.fa",
            "-p",
            "-l",
            "150",
            "-c",
            "1000",
            "-m",
            "350",
            "-s",
            "35",
            "-rs",
            str(seed),
            "-na",
            "-o",
            "short",
        ],
        ["short1.fq", "short2.fq"],
        "sr",
        2000,
        False,
    )
    yield (
        "polyester",
        [
            "Rscript",
            "-e",
            'polyester::simulate_experiment_countmat(fasta="../tx.fa",'
            f"readmat=matrix(c(400,100),ncol=1),seed={seed})",
        ],
        ["sample_01_1.fasta", "sample_01_2.fasta"],
        "splice:sr",
        1000,
        False,
    )


def footprint(folder):
    """Apparent bytes in a job directory, including visible TMPDIR outputs."""
    size = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                size += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:  # removed during a sample
                continue
    return size


def measure(folder, command, output, label):
    stats = folder / (label + ".tsv")
    logs = folder / (label + ".log")
    if folder / output in (logs, stats):
        raise ValueError("timing log collision")
    before = peak = footprint(folder)
    samples = 0
    with (folder / output).open("wb") as out, logs.open("wb") as log:
        log.write((json.dumps(command) + "\n").encode())
        log.flush()
        env = dict(os.environ, TMPDIR=str(folder.resolve()))
        done = threading.Event()

        def sample():
            nonlocal peak, samples
            while not done.wait(0.1):
                peak = max(peak, footprint(folder))
                samples += 1

        monitor = threading.Thread(target=sample)
        monitor.start()
        start = time.perf_counter()
        try:
            subprocess.run(
                ["/usr/bin/time", "-f", "%e %U %S %M", "-o", stats.name, *command],
                cwd=folder, stdout=out, stderr=log, env=env, check=True,
            )
            elapsed = time.perf_counter() - start
        finally:
            done.set()
            monitor.join()
    after = footprint(folder)
    _, user, system, rss = map(float, stats.read_text().split())
    cost = dict(command=command, wall_s=elapsed, cpu_s=user + system, peak_kib=rss,
                samples=samples, peak_growth_bytes=max(peak,after)-before,
                retained_delta=after-before, transient_above_end_bytes=max(0,peak-max(before,after)))
    with (folder / "resources.jsonl").open("a") as out:
        print(json.dumps(dict(stage=label, **cost)),file=out)
    return cost


def main():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    Path("data").mkdir(exist_ok=True)
    stress = sys.argv[1:] == ["stress"]
    suite = stress_candidates if stress else candidates
    root = Path(mkdtemp(prefix="stress-" if stress else "smoke-", dir="data"))
    print(root, flush=True)
    reference, junctions = stress_reference(root) if stress else fixtures(root)
    manifest = dict(
        split="development",
        source="synthetic",
        seed=75 if stress else 42,
        host=platform.platform(),
        cpu_count=os.cpu_count(),
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*root.glob("*.fa"), Path("pixi.lock")]
        },
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    report = root / "report.md"
    report.write_text(
        "# Synthetic development results\n\n"
        "| Tool | Seed | Reads | Unmapped | Aligned identity | Generation (s) | Peak KiB |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    for seed in (11, 23):
        for name, command, files, preset, expected, stdout_reads in suite(seed):
            folder = root / f"{name}-{seed}"
            folder.mkdir()
            generation = measure(
                folder, command, files[0] if stdout_reads else "stdout.log", "generate"
            )
            summary = reads([folder / f for f in files])
            if expected and summary["reads"] != expected:
                raise ValueError(f"unexpected read count in {folder}")
            compressed = 0
            for filename in files:
                content = (folder / filename).read_bytes()
                compressed += len(gzip.compress(content, compresslevel=6, mtime=0))
            summary["gzip_bytes"] = compressed
            mapping = measure(
                folder,
                ["minimap2", "-t", "1", "-ax", preset, "../ref.fa", *files],
                "mapped.sam",
                "map",
            )
            scores = alignments(folder / "mapped.sam", reference, junctions)
            if scores["counts"]["primary"] != summary["reads"] or not scores["identity"]:
                raise ValueError(f"missing alignments in {folder}")
            row = dict(
                tool=name, seed=seed, generation=generation, mapping=mapping, **summary, **scores
            )
            with (root / "results.jsonl").open("a") as out:
                print(json.dumps(row), file=out)
            with report.open("a") as out:
                print(
                    f"| {name} | {seed} | {summary['reads']} | {scores['counts']['unmapped']} "
                    f"| {scores['identity']:.4%} | {generation['wall_s']} "
                    f"| {generation['peak_kib']:.0f} |",
                    file=out,
                )
            print(folder.name, summary["reads"], scores["identity"], scores["counts"], flush=True)


if __name__ == "__main__":
    main()
