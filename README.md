# Mimik

Mimik learns from real sequencing reads and writes simulated ones that behave alike, for Illumina, PacBio HiFi and nanopore DNA. It is under development. [Status](benchmark/STATUS.md) says what works, how it compares and what does not work yet. See the [design](mimik-design.md) for scope and the [benchmark](benchmark/README.md) for reproduction.

On Linux x86-64 with Pixi and GNU time installed, run from the project root.

```sh
pixi install --locked
pixi run --locked setup-r
pixi run --locked test
pixi run --locked smoke
```

Build the tool with `pixi run --locked -e build build`. Then train on a BAM and simulate:

```sh
target/release/mimik train --reference ref.fa --bam reads.bam --output my.mimik
target/release/mimik dna --reference genome.fa --model my.mimik --coverage 30x --output sample
```

To imitate one run of your own, train on its reads. On nanopore data this came closer to the run than the model of several flow cells, with about 40 Mb of reads. It needs a region covered 8x or more.

Sort the BAM by coordinate for training. It then needs about 1.2 bytes per reference base and up to 0.6 GB (Illumina) or 3.1 GB (long reads) for the reads it learns from, so about 4 and 7 GB for a human genome. Unsorted BAMs take 8 to 16 bytes more for every base near a read. Mimik stops with a message when the memory does not suffice.

Depth and sampling count the same bases: known ones in stretches that hold the shortest usable read. That is the read length for Illumina, and for long reads the shortest read of the model or 1,000 bases, whichever is less. Mimik says how many sequences and bases it leaves out, and warns from 1% on.

The same seed gives the same files at any number of threads.

## Licence

The code is under the [MIT licence](LICENSE). Sequencing data and models trained on them keep the terms of the data. The Oxford Nanopore benchmark reads are CC BY-NC 4.0: credit them and do not use them commercially.
