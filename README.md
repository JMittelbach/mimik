# Mimik

Mimik learns from real sequencing reads and writes simulated ones that behave alike, for Illumina, PacBio HiFi and nanopore DNA. It is under development. The [final test](benchmark/FINAL.md) says how real its reads are, next to other simulators. [Status](benchmark/STATUS.md) says what works and what does not work yet. See the [design](mimik-design.md) for scope and the [benchmark](benchmark/README.md) for reproduction.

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

To imitate one run of your own, train on its reads. In the final test, 6 to 22 Mb of reads were enough to come clearly closer to the run than the models that come with Mimik on NovaSeq 6000, NovaSeq X and MiSeq. On HiSeq 2500, nanopore and Revio there was little or no difference. On Sequel II, 6 to 9 Mb were too few, and the model that comes with Mimik was closer. Training needs a region covered 8x or more.

## How real are the reads?

[FINAL.md](benchmark/FINAL.md) has every number, good and bad. In short:

- **NovaSeq 6000:** as hard to tell from a real run as another real run is. This is the only platform for which that has been shown.
- **MiSeq:** real runs differ so much that the test could not tell good from bad.
- **NovaSeq X, nanopore, Revio, Sequel II of 20 kb:** closer to real reads than the other simulators, but not yet like a real run, or not known.
- **HiSeq 2500:** the model knows one kind of data, reads of 250 bases with quality values up to 40. Runs with other quality values look clearly different.
- **NextSeq 2000 and Sequel II of 11 kb:** no valid comparison with real runs, as both sealed NextSeq runs were refused and a control failed for Sequel II.
- **Before you judge a variant caller with these reads:** NovaSeq 6000 reads were too easy for bcftools, and Sequel II reads gave twice as many false indels as real ones.

Sort the BAM by coordinate for training. It then needs about 1.2 bytes per reference base and up to 0.6 GB (Illumina) or 3.1 GB (long reads) for the reads it learns from, so about 4 and 7 GB for a human genome. Unsorted BAMs take 8 to 16 bytes more for every base near a read. Mimik stops with a message when the memory does not suffice.

Every training starts from the same random numbers, so the same reads give the same model. `--seed 2` gives another one. For short reads they are equally good. For long reads chance matters: models of three seeds differed by up to 7% in how well they foresaw an unseen run, and the worst one also wrote less realistic reads. The long-read models here are the best of three by that measure, and `mimik models --info` tells the seed. `--budget 2` lets the network learn from twice as many places, which takes twice as long. The summary and `mimik models --info` tell what the network saw.

`--read-length` writes shorter Illumina reads, any length up to the longest that the model learned. A shorter read is the beginning of the longest one.

Depth and sampling count the same bases: known ones in stretches that hold the shortest usable read. That is the read length for Illumina, and for long reads the shortest read of the model or 1,000 bases, whichever is less. Every such stretch gets the depth asked for, also in references of many short pieces. Only the ends of a piece stay a little thinner. Letters other than A, C, G and T count as unknown and end a stretch. Mimik says how many sequences and bases it leaves out, and warns from 1% on. It writes at least one read, and warns when the depth differs from the one asked for by more than 5%.

The same seed gives the same files at any number of threads.

## An average run, or a run of its own

Real sequencing runs differ, and `mimik dna` offers two ways to deal with that:

- **By default every simulation is the average of the runs that the model learned from.** Another seed gives other reads of the same typical run. Use this for a single dataset, for teaching and for comparing tools.
- **`--vary-run` makes every seed a sequencing run of its own.** Its share of good and poor reads, its errors, its fragments or read lengths and how coverage follows GC are drawn together, so a run of poor quality also has more errors, as in the training runs. Use it when you simulate many datasets and their variation matters, such as when you ask how much a result changes from run to run.

The option is not better at everything. With the default, seeds differed by 3 to 49% of what real runs do on seven platforms (on Sequel II of 11 kb chance alone gives as much as between real runs), with the option by 73 to 145%, and it foresaw each of 53 training and test runs better when that run was left out. But inside a single dataset, relationships such as that between read quality and errors were less realistic on seven of eight platforms. And on runs of flow cells that the model had not seen, one to three for each platform, the average was closer for HiSeq 2500, ONT SUP and Sequel II of 11 kb, the option for MiSeq, Revio and Sequel II of 20 kb, and there was no real difference for NovaSeq 6000 and ONT HAC.

In the final test, reads with the option were slightly further from unseen runs of NovaSeq 6000 and MiSeq than those of the average. For a single dataset the average is the better choice.

The option needs a model that knows at least four comparable runs. NextSeq 2000 and NovaSeq X have too few, and so has a model that you train on one run. Mimik then stops and says so. `mimik models --info` tells which models can do it.

Models trained from 27 December 2026 on also write what happens rarely, as often as the training reads showed it: errors of the molecule that both Illumina mates share, reads of two molecules joined by accident, adapters left at the ends of long reads, long insertions of short repeats and long deletions. Long reads cover regions of high GC less often, as they do in the training reads. None of it comes from the genome, so a variant caller should not report it. A read in two parts, joined or folded back, lists both origins in the order in which they were read: `ref=chr1:101-900,chr7:51-450 strand=+,-`. Variants that all reads of the training sample share are left out.

## Models

`mimik models` lists the models at hand, and `mimik models --info novaseq-6000` tells where one comes from: instrument, chemistry, basecaller, read lengths, origin and licence of the reads, and known limits. `--info` also takes the path of a `.mimik` file. What nobody recorded is shown as such. Mimik looks into the folders named in `MIMIK_MODELS`, into `models` beside the program and into `data/models` of this project.

`mimik train` fills in what the read groups of the BAM tell. `python benchmark/label.py` adds the entries of `benchmark/models.json` to the models of this project, and `python benchmark/character.py store PROFILE MODEL` the characteristics of its training runs, which `--vary-run` needs.

## Memory, messages and exit codes

- `--memory 12G` sets the most that `dna` and `train` may use. The default is what the system and its control groups leave free. A simulation needs the reference (one byte per base) and about 2 to 15 MB per thread. With less, fewer threads work. Reads never depend on it. More memory does not make Mimik faster.
- Everything Mimik says goes to standard error, except for `mimik models`. The progress line appears on terminals only. `--quiet` leaves warnings and errors.
- Mimik ends with 0 when all went well, with 2 when the command line is wrong and with 1 for any other failure. No unfinished output stays behind.

## Licence

The code is under the [MIT licence](LICENSE). Sequencing data and models trained on them keep the terms of the data. The Oxford Nanopore benchmark reads are CC BY-NC 4.0: credit them and do not use them commercially.
