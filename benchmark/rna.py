"""RSEM transfer control fitted to an independent synthetic ART library."""

import json
import os
import random
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import mkdtemp

from acquire import DATA, acquire, digest
from development import evaluate, prepare
from run import measure


def build():
    # Upstream reads the model type inside assert(fscanf(...)).
    # Omitting assertions can silently turn paired FASTQ into single FASTA.
    source = DATA.parent / "rsem-src"
    source.mkdir(parents=True, exist_ok=True)
    archive = source / "source.tar.gz"
    if not archive.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "-o",
                str(archive),
                "https://codeload.github.com/deweylab/RSEM/tar.gz/refs/tags/v1.3.3",
            ],
            check=True,
        )
    if digest(archive) != "90e784dd9df8346caa2a7e3ad2ad07649608a51df1c69bfb6e16f45e611a40dc":
        raise ValueError("unexpected RSEM archive checksum")
    with tarfile.open(archive) as stream:
        stream.extractall(source, filter="data")
    measure(source / "RSEM-1.3.3", ["make", "-j2", "rsem-simulate-reads"], "build.txt", "build")


def main():
    acquire()
    root = Path(mkdtemp(prefix="rna-", dir="data"))
    print(root, flush=True)
    env = Path(os.environ["CONDA_PREFIX"]).parent / "competitors"
    os.environ["PATH"] = str(env / "bin") + os.pathsep + os.environ["PATH"]
    ref, junctions = prepare(root, 1)
    rng = random.Random(391)
    with (root / "train.fa").open("w") as out:
        for i in range(10):
            print(f">train{i}\n{''.join(rng.choices('ACGT', k=2000))}", file=out)
    measure(
        root,
        [
            "art_illumina",
            "-ss",
            "HS20",
            "-i",
            "train.fa",
            "-p",
            "-l",
            "63",
            "-c",
            "1000",
            "-m",
            "250",
            "-s",
            "25",
            "-rs",
            "391",
            "-na",
            "-o",
            "train",
        ],
        "art.txt",
        "art",
    )
    measure(
        root, ["rsem-prepare-reference", "--bowtie2", "train.fa", "train"], "build.txt", "build"
    )
    measure(
        root,
        [
            "rsem-calculate-expression",
            "--bowtie2",
            "--paired-end",
            "-p",
            "2",
            "--seed",
            "391",
            "train1.fq",
            "train2.fq",
            "train",
            "fit",
        ],
        "fit.txt",
        "fit",
    )
    measure(root, ["rsem-prepare-reference", "tx.fa", "test"], "test.txt", "test")
    meta = json.loads((root / "meta.json").read_text())
    ids = sorted(tx for tx in meta if meta[tx][2] >= 500)
    with (root / "expression.tsv").open("w") as out:
        print(
            "transcript_id\tgene_id\tlength\teffective_length\texpected_count\tTPM\tFPKM\tIsoPct",
            file=out,
        )
        for tx in ids:
            print(tx, tx, meta[tx][2], 0, 0, 1e6 / len(ids), 0, 100, sep="\t", file=out)
    for seed in ("11", "23"):
        folder = root / f"rsem-{seed}"
        folder.mkdir()
        measure(
            folder,
            [
                str(Path("data/rsem-src/RSEM-1.3.3/rsem-simulate-reads").resolve()),
                "../test",
                "../fit.stat/fit.model",
                "../expression.tsv",
                "0",
                "4730",
                "out",
                "--seed",
                seed,
            ],
            "generate.txt",
            "generate",
        )
        evaluate(folder, ["out_1.fq", "out_2.fq"], "splice:sr", ref, junctions, wanted=dict(cycles=63, pairs=4730))


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else main()
