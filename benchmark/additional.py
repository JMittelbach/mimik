"""Instrumented, separately fitted DNA baselines."""
import json
import os
import shutil
import sys
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from acquire import DATA, acquire
from development import extract, prepare, evaluate, hg_mask
from run import measure


def fit_aligned(folder, env):
    """NanoSim 3.2.3 calls lognorm.fit on an empty list in this all-mapped panel."""
    if ("zero-size array" not in (folder/"train.log").read_text()
            or not (folder/"model_reads_alignment_rate").read_text().strip().endswith("\t100%")
            or len((folder/"model_model_profile").read_text().splitlines())!=4):
        raise ValueError("unrecognised NanoSim failure")
    code="""import sys, numpy as np
sys.path.insert(0,sys.argv[1])
import model_base_qualities as q
np.random.seed(42)
data=q.analyze_aligned_base_qualities("model_primary.bam")
if data.pop("unmapped") or not all(data.values()):
    raise ValueError("unexpected quality classes")
q.fit_lognorm(data,"model")
"""
    cost=measure(folder,[str(env/"bin/python"),"-c",code,str(env/"bin")],"quality.txt","quality")
    wall,user,system,peak=map(float,(folder/"train.tsv").read_text().splitlines()[-1].split())
    cost.update(initial_failed_wall_s=wall,wall_s=wall+cost["wall_s"],cpu_s=user+system+cost["cpu_s"],
                peak_kib=max(peak,cost["peak_kib"]),eligible="aligned molecules only")
    return cost


def train(folder,items,nano,env):
    seq=json.loads((DATA/"training.json").read_text())["dna"].upper()
    (folder/"train.fa").write_text(">chr\n"+seq+"\n")
    if nano:
        source=next(i for i in items if i["group"]=="HG005" and "ONT" in i["file"])
        extract(DATA/source["file"],folder,False)
        with (folder/"reads.fq").open("wb") as out:
            for file in sorted(folder.glob("g*.fq")):
                with file.open("rb") as stream:
                    shutil.copyfileobj(stream,out)
        cmd=["read_analysis.py","genome","-i","reads.fq","-rg","train.fa","-o","model","-t","2","--fastq"]
    else:
        # A synthetic transfer control, independent of all development observations.
        measure(folder,"art_illumina -ss HS25 -c 50000 -l 150 -p -m 350 -s 35 -rs 391 -na -i train.fa -o art".split(),"art.txt","simulate")
        measure(folder,"minimap2 -t 2 -ax sr train.fa art1.fq art2.fq".split(),"train.sam","align")
        measure(folder,"samtools sort train.sam".split(),"train.bam","sort")
        adapter=env/"etc/reseq/adapters/TruSeq_single"
        cmd="reseq illuminaPE -j 1 -b train.bam -r train.fa --noBias --noTiles --statsOnly -S model".split()+["--adapterFile",str(adapter)+".fa","--adapterMatrix",str(adapter)+".mat"]
    if nano and (folder/"model_model_profile").exists():
        cost=fit_aligned(folder,env)
    else:
        try:
            cost=measure(folder,cmd,"train.txt","train")
        except subprocess.CalledProcessError:
            if not nano:
                raise
            cost=fit_aligned(folder,env)
    cost["retained_model_and_intermediate_bytes"]=sum(f.stat().st_size for f in folder.glob("model*"))
    cost["model_bytes"]=sum(f.stat().st_size for f in folder.glob("model*") if f.suffix not in (".bam",".gz",".txt"))
    (folder/"training.json").write_text(json.dumps(cost))


def main():
    items=acquire()
    tool=sys.argv[1]
    nano=tool=="nanosim"
    env=Path(os.environ["CONDA_PREFIX"]).parent/"additional"
    root=Path(sys.argv[2]) if len(sys.argv)>2 else Path(mkdtemp(prefix=tool+"-",dir="data"))
    print(root,flush=True)
    os.environ.update(PATH=str(env/"bin")+os.pathsep+os.environ["PATH"],MPLCONFIGDIR=str(root.resolve()/"cache"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    ref,_=prepare(root,20)
    training=root/"training"
    training.mkdir(exist_ok=True)
    if not (training/"training.json").exists():
        train(training,items,nano,env)
    if not nano:
        measure(root,["bwa","index","ref.fa"],"index.txt","index")
    for seed in ("11","23"):
        folder=root/(tool+"-"+seed)
        folder.mkdir(exist_ok=True)
        if nano:
            cmd="simulator.py genome -rg ../ref.fa -c ../training/model -n 100 --fastq -dna_type linear -t 1 --seed".split()+[seed]
            measure(folder,cmd,"sim.txt","generate")
            files=["simulated_aligned_reads.fastq"]
            if any(f.stat().st_size for f in folder.glob("simulated_unaligned*.fastq")):
                raise ValueError("unexpected unaligned NanoSim output")
        else:
            cmd="reseq illuminaPE -j 1 -s ../training/model -R ../ref.fa -1 reads1.fq -2 reads2.fq --numReads 5000 --seed".split()+[seed]
            measure(folder,cmd,"sim.txt","generate")
            files=["reads1.fq","reads2.fq"]
        row=evaluate(folder,files,"map-ont" if nano else "sr",ref,(),hg_mask(ref))
        if nano and row["reads"]!=100:
            raise ValueError("incomplete NanoSim output")


if __name__=="__main__":
    main()
