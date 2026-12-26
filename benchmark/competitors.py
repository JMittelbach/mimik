"""Additional packaged and separately trained competitors on regional DNA."""

import json
import os
import sys
from pathlib import Path
from tempfile import mkdtemp

import badread
import pysam
from acquire import DATA, acquire
from development import extract, prepare, hg_mask, evaluate
from run import measure


def train(root, preset, item):
    folder = root / "training"
    folder.mkdir()
    seq = json.loads((DATA / "training.json").read_text())["dna"].upper()
    (folder / "train.fa").write_text(">chr\n" + seq + "\n")
    extract(DATA / item["file"], folder, False)
    paths = sorted(p.name for p in folder.glob("*.fq"))
    mapping = measure(
        folder, ["minimap2", "-t", "2", "-ax", preset, "train.fa", *paths], "train.sam", "map"
    )
    kind = "hifi" if preset == "map-hifi" else "nanopore"
    cost = measure(
        folder,
        [
            "cycsim",
            "train",
            "-r",
            kind,
            "-k",
            "7",
            "-t",
            "1",
            "-o",
            "model",
            "train.sam",
            "train.fa",
        ],
        "train.txt",
        "train",
    )
    (folder / "training.json").write_text(
        json.dumps(
            dict(preprocess=mapping, cost=cost, model_bytes=(folder / "model").stat().st_size)
        )
    )


def candidates(preset, seed):
    if preset == "sr":
        yield (
            "modern",
            [
                "art_modern",
                "--lc",
                "pe",
                "--i-file",
                "../ref.fa",
                "--i-seed",
                seed,
                "--i-fcov",
                "3",
                "--read_len",
                "150",
                "--pe_frag_dist_mean",
                "350",
                "--pe_frag_dist_std_dev",
                "35",
                "--parallel",
                "1",
                "--o-fastq",
                "interleaved.fq",
            ],
            ["r1.fq", "r2.fq"],
        )
        yield (
            "iss",
            [
                "iss",
                "generate",
                "--model",
                "hiseq",
                "--genomes",
                "../ref.fa",
                "--seed",
                seed,
                "--cpus",
                "1",
                "--n_reads",
                "10000",
                "--output",
                "iss",
                "--fragment-length",
                "350",
                "--fragment-length-sd",
                "35",
            ],
            ["iss_R1.fastq", "iss_R2.fastq"],
        )
        return
    if preset == "map-ont":
        models = Path(badread.__file__).parent
        yield (
            "rusty",
            [
                "rustyread",
                "-t",
                "1",
                "simulate",
                "--reference",
                "../ref.fa",
                "--seed",
                seed,
                "--length",
                "17000,8000",
                "--quantity",
                "3x",
                "--identity",
                "90,99,5",
                "--error_model",
                str(models / "error_models/nanopore2020.gz"),
                "--qscore_model",
                str(models / "qscore_models/nanopore2020.gz"),
                "--output",
                "reads.fq",
            ],
            ["reads.fq"],
        )
    for name, flags in [("cycsim", []), ("global", ["-g"]), ("no-chimera", ["-c"])]:
        yield (
            name,
            [
                "cycsim",
                "sim",
                "-t",
                "1",
                "-s",
                seed,
                "-d",
                "3",
                *flags,
                "-o",
                "truth.bam",
                "../training/model",
                "../ref.fa",
            ],
            ["reads.fq"],
        )


def matched(seed):
    yield (
        "art148",
        [
            "art_illumina",
            "-ss",
            "HS25",
            "-i",
            "../ref.fa",
            "-p",
            "-l",
            "148",
            "-c",
            "5000",
            "-m",
            "550",
            "-s",
            "35",
            "-rs",
            seed,
            "-na",
            "-o",
            "short",
        ],
        ["short1.fq", "short2.fq"],
    )
    for mode in ("HiSeq2500", "HiSeq2500Filtered"):
        yield (
            mode,
            [
                "art_modern",
                "--lc",
                "pe",
                "--i-file",
                "../ref.fa",
                "--i-seed",
                seed,
                "--i-fcov",
                "2.96",
                "--read_len",
                "148",
                "--pe_frag_dist_mean",
                "550",
                "--pe_frag_dist_std_dev",
                "35",
                "--parallel",
                "1",
                "--o-fastq",
                "interleaved.fq",
                "--builtin_qual_file",
                mode + "_150bp",
            ],
            ["r1.fq", "r2.fq"],
        )


def main():
    items = acquire()
    match = sys.argv[1:] == ["matched"]
    if match:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    root = Path(mkdtemp(prefix="matched-" if match else "extra-", dir="data"))
    print(root, flush=True)
    env = Path(os.environ["CONDA_PREFIX"]).parent / "competitors"
    os.environ["PATH"] += os.pathsep + str(env / "bin")
    for preset in ("sr",) if match else ("map-hifi", "map-ont", "sr"):
        parent = root / preset
        parent.mkdir()
        ref, junctions = prepare(parent, 20)
        mask=hg_mask(ref)
        if preset=="sr":
            measure(parent,["bwa","index","ref.fa"],"bwa.txt","index")
        if preset != "sr":
            item = next(
                i
                for i in items
                if i["group"] == "HG005" and ("ONT" in i["file"]) == (preset == "map-ont")
            )
            train(parent, preset, item)
        for seed in ("11", "23"):
            for name, cmd, files in matched(seed) if match else candidates(preset, seed):
                folder = parent / f"{name}-{seed}"
                folder.mkdir()
                if cmd[0] != "art_illumina":
                    cmd[0] = str(env / "bin" / cmd[0])
                cost = measure(folder, cmd, "stdout.log", "generate")
                if "truth.bam" in cmd:
                    cost["conversion"] = measure(
                        folder, ["samtools", "fastq", "-n", "truth.bam"], "reads.fq", "convert"
                    )
                if "interleaved.fq" in cmd:
                    with (
                        pysam.FastxFile(str(folder / "interleaved.fq")) as stream,
                        (folder / files[0]).open("w") as a,
                        (folder / files[1]).open("w") as b,
                    ):
                        for i, record in enumerate(stream):
                            print(record, file=b if i % 2 else a)
                wanted=dict(pairs=5000,cycles=148 if match else 150) if preset=="sr" else dict(bases=3*sum(map(len,ref.values())))
                row=evaluate(folder,files,preset,ref,junctions,mask,wanted=wanted)
                (folder/"metrics.json").write_text(json.dumps(dict(**row,generation=cost)))


if __name__ == "__main__":
    main()
