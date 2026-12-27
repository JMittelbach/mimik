"""Verify every development artifact. Never resolve a sealed URL."""

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

DATA = Path("data/real")
REGISTRY = Path(__file__).with_name("datasets.json")


def digest(path):
    if path.suffix == ".json":  # UCSC adds a download timestamp
        return hashlib.sha256(json.loads(path.read_text())["dna"].upper().encode()).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(registry):
    if not registry.get("final"):
        raise ValueError("missing sealed partition")
    seen = {}
    files = set()
    for split in ("training", "development", "final"):
        for item in registry[split]:
            if "file" in item:
                name = item["file"]
                if name in files or name != Path(name).name or name in ("", ".."):
                    raise ValueError(f"invalid or duplicate local name {name}")
                files.add(name)
            fields = dict(item)
            # ENA exports identifiers, mate checksums and URLs in several formats.
            aliases = dict(run_accession="run", experiment_accession="experiment",
                           sample_accession="sample", study_accession="study",
                           fastq_md5="source_md5", fastq_ftp="url")
            for key in ("group", "url", "sha256", "sample", "study", "library", "family",
                        "source_md5", "experiment", "run", *aliases):
                for value in fields.get(key, "").split(";") if key in aliases else [fields.get(key)]:
                    if not value or value == "unknown":
                        continue
                    kind = aliases.get(key,key)
                    if kind=="url":
                        value = value.split("://")[-1]
                    if seen.setdefault((kind, value), split) != split:
                        raise ValueError(f"{kind} crosses partitions")


def download(url, path, size=None, limit=512*1024**2):
    cmd = ["curl", "-fsSL", "--retry", "25", "--retry-delay", "1", "--retry-all-errors",
           "--connect-timeout", "15", "--max-filesize", str(size or limit), "-o", str(path)]
    if size:
        cmd.extend(["--range", f"0-{size - 1}"])
    subprocess.run([*cmd,url],check=True,timeout=900)
    if size and path.stat().st_size != size:
        raise ValueError("short HTTP range")


def starts(total, blocks):
    """Midpoints of equal strata, so no block depends on archive order at the start."""
    return [total // blocks * i + total // (2 * blocks) for i in range(blocks)]


def spots(item, out):
    """Read evenly spaced spot blocks from an SRA archive without transferring the archive."""
    tool = Path(os.environ["CONDA_PREFIX"]).parent / "additional/bin/fastq-dump"
    total, blocks, size = (item["spots"][k] for k in ("total", "blocks", "size"))
    with TemporaryDirectory(dir=DATA) as temp:
        def block(start):
            folder = Path(temp) / str(start)
            subprocess.run([str(tool), "-N", str(start), "-X", str(start + size - 1), "-O", str(folder),
                            item["run"]], check=True, timeout=300, stdout=subprocess.DEVNULL)
            text = (folder / (item["run"] + ".fastq")).read_text()
            if text.count("\n") != 4 * size:
                raise ValueError(f"incomplete spot block {start}")
            return text

        with ThreadPoolExecutor(6) as pool:
            out.write_text("".join(pool.map(block, starts(total, blocks))))


def fetch(item, first=False):
    """Downloads an artifact. Only a `first` download may come without a checksum, and it must at least be whole."""
    if "sha256" not in item and not first:
        raise ValueError(f"no checksum for {item['file']}")
    path = DATA / item["file"]
    tmp = path.with_name("partial-" + path.name)
    url = item["url"]
    if "spots" in item:
        spots(item, tmp)
    elif "region" in item:
        index_dir = DATA / "index"
        index_dir.mkdir(exist_ok=True)
        if path.suffix == ".vcf":
            with tmp.open("wb") as out:
                subprocess.run(["tabix","-h",url,*item["region"].split()],cwd=index_dir,
                               stdout=out, check=True, timeout=600)
        else:
            # Several distinct public objects are all named calls.sorted.bam.
            index = index_dir / (item.get("index_name",url.rsplit("/",1)[1])+".bai")
            if not index.exists():
                partial = index.with_name("partial-"+index.name)
                download(url+".bai",partial,limit=128*1024**2)
                if "index_md5" in item:
                    with partial.open("rb") as stream:
                        if hashlib.file_digest(stream,"md5").hexdigest()!=item["index_md5"]:
                            raise ValueError("unexpected BAI checksum")
                partial.replace(index)
            cmd=["samtools","view","-b","--no-PG","-X","-o",str(tmp),url,str(index),*item["region"].split()]
            subprocess.run(cmd, check=True, timeout=900)
    else:
        download(url,tmp,item.get("prefix_bytes"),item.get("source_bytes",512*1024**2))
    if tmp.suffix == ".bam":
        # A dropped connection can leave a valid but shorter file, so every region must hold reads.
        subprocess.run(["samtools", "quickcheck", str(tmp)], check=True)
        subprocess.run(["samtools", "index", str(tmp)], check=True)
        for region in item.get("region", "").split():
            if not int(subprocess.run(["samtools", "view", "-c", str(tmp), region], check=True, capture_output=True, text=True).stdout):
                raise ValueError(f"no reads of {region} in {path}")
        Path(f"{tmp}.bai").unlink()
    if digest(tmp) != item.get("sha256", digest(tmp)):
        raise ValueError(f"source changed for {path}")
    tmp.rename(path)


def acquire(download=False):
    registry = json.loads(REGISTRY.read_text())
    validate(registry)
    DATA.mkdir(parents=True, exist_ok=True)
    for item in registry["training"] + registry["development"]:
        path = DATA / item["file"]
        if not path.exists() and download:
            fetch(item)
        if not path.exists() or digest(path) != item["sha256"]:
            raise ValueError(f"missing or corrupt {path}, move aside and run pixi run acquire")
    return registry["training"] + registry["development"]


if __name__ == "__main__":
    print(f"Verified {len(acquire(True))} training and development files")
