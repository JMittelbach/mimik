# Mimik | Design specification

24 December 2026 · MVP · Implementation handoff to Codex

**Build and independently validate the benchmark first.** Complete section 1 before implementing Mimik's simulator or trainer. Run existing simulators and deliberate test cases first. A plan, an empty benchmark runner or a collection of plots alone does not complete this milestone.

> **Owner decision, 24 December 2026.** Development of the tool starts before milestone one is complete. The benchmark first needs only version control, one scoring command for any candidate and clean HiSeq 2500 training data. Work begins with a minimal train-to-FASTQ path for HiSeq 2500 DNA, then PacBio HiFi. The remaining section 1 work is deferred, not dropped. Add evidence for each profile before building it, RNA validation before RNA mode, structural variant and assembly tests once long reads exist, remaining competitors before any superiority claim, and calibrated statistics and the sealed final test before release. Until then results are exploratory, and no profile is validated.

Mimik should generate reads that behave like real sequencing data, including the errors that make downstream analyses difficult. It should be easy to run on consumer hardware. Maximise throughput and minimise peak memory while preserving fidelity. There is no fixed time, RAM or speedup target.

**Decision authority.** The product scope, commands, argument names, defaults and terminal layouts below are agreed. Ask the owner before changing the public interface. Codex owns the statistical research, implementation choices and benchmark design within these requirements. Items labelled *proposed* are engineering decisions to verify. Command examples describe the intended software. No model or performance result is claimed here.

## 1. Milestone one · Complete the benchmark

### 1.1 What the benchmark must establish

For each platform and assay, answer three questions separately.

1. How closely do simulated reads resemble independent real reads?
2. Do downstream tools make similar mistakes on real and simulated data?
3. What time, memory and disk space does it cost to produce comparable usable output?

The goal is to **match or outperform the strongest relevant alternatives on each platform**. Keep separate results for fidelity, speed and memory. Report cases where different tools win. Never use a single average to hide a failure in one chemistry, organism, protocol or sequence context.

### 1.2 Build a deliberately varied dataset collection

Maintain a machine-readable manifest. For every run, record accession or source, reuse rights, checksums, organism, sample and library IDs, study and lab, sequencing platform, chemistry, basecaller or consensus software and version, protocol, preprocessing, depth, reference assembly and annotation release. Mark unknowns explicitly. Record why the dataset was chosen and which comparisons it supports.

| Axis | Required variation and hard cases |
|---|---|
| Reference | Small and large genomes, low and high GC, repeat-rich plants, well-characterised mammalian data, haploid and phased diploid samples, polyploid examples where reliable truth exists |
| Sequence | Long homopolymers by base and length, short tandem repeats, low-complexity regions, duplications, ambiguous mapping, contig ends, circular boundaries, gaps and short contigs |
| Runs | Independent libraries and labs, different yields, quality tails, read lengths and depth, old and recent chemistries, different basecalling modes |
| Long reads | All six intended ONT and PacBio profiles, including short and unusually long molecules, near-perfect reads, indel clusters, clipping and chimeras |
| Illumina | All five instruments, single and paired ends, multiple cycle counts, unequal mate quality, overlapping mates, inserts shorter than a read, duplicates and GC bias |
| Bulk RNA | Different tissues and expression ranges, all three strand settings, rare and abundant isoforms, shared exons, antisense overlap, multi-junction reads, short transcripts and independent abundance controls |

Build a coverage table showing which combinations have real evidence, which have only synthetic stress tests and which remain untested. Do not equate every possible combination with an equally useful experiment. Prioritise interactions likely to break an algorithm, such as long reads in low-complexity regions or short inserts with poor R2 quality. Record missing or unsuitable data as explicit gaps. A profile without appropriate validation remains unvalidated.

### 1.3 Prevent leakage and false conclusions

- Split **training**, **development** and **final testing** before fitting or selecting models. Separate independent samples, libraries and studies wherever possible. Keep re-basecalls of the same molecules, related files and downsampled derivatives in the same partition.
- Include both independent runs of the same sample and transfer to new genomes. If only one run exists, label any within-run evaluation exploratory. A random read split cannot establish generalisation.
- Estimate real-versus-real variability using matched independent runs. Compare simulator-versus-real differences against that baseline. Keep changes in sample, technology or protocol separate from ordinary run variation.
- Use matched assemblies or well-characterised haplotypes. Distinguish genuine variants, reference errors and ambiguous alignments from sequencing errors. Report excluded regions and unmapped, clipped or filtered fractions. Do not silently drop difficult reads.
- For RNA, distinguish known input abundances, actual simulated molecule and fragment counts, and estimates from quantifiers. Avoid validating a quantifier solely against its own estimates. Include independent controls where possible.
- Keep the evaluator independent of the simulator. Use the same analysis pipeline for real and simulated data. Repeat key findings with an alternative mapper or independent truth where mapping choices can change the conclusion.

### 1.4 Establish competitive baselines

Verify the current implementations, versions, supported modes and appropriate alternatives at benchmark time. Starting candidates follow. Expand this list when stronger competitors appear.

| Workload | Candidates to investigate |
|---|---|
| ONT | Badread, Rustyread, PBSIM3, NanoSim, CycSim, LongISLND, lrsim |
| PacBio | PBSIM3, HI.SIM for HiFi, compatible Badread and other relevant long-read modes |
| Illumina DNA | ART, art_modern, InSilicoSeq, ReSeq |
| Bulk RNA | Polyester, RSEM, Flux Simulator, BEERS2 with its required upstream inputs |

Treat different modes as distinct baselines. Verify whether tools supply meaningful qualities, require external consensus, use copied quality strings or produce mandatory extra outputs. Compare packaged profiles separately from models trained on matched data. Apply identical access rules to training data. Record exclusions and failures with reasons.

Match reference, sample, output quantity, end configuration, CPU budget, compression and required processing as closely as possible. Compare both generation alone and the complete route to usable compressed FASTQ. Include external consensus time where needed. Report training and preprocessing separately. Never silently give a competitor a different workload.

### 1.5 Measure what can go wrong

| Measurement | Minimum checks |
|---|---|
| Read distributions | Length quantiles, tails, long-read N50, per-read identity by length, zero-error fraction, read- and base-weighted summaries |
| Error patterns | Substitution spectrum per opportunity, insertion and deletion lengths, local sequence context, spacing, clustered errors and repeated wrong alleles at the same locus |
| Repeats | True versus observed run length, undercalls and overcalls, repeat-unit errors, support by distinct loci. Report both frequency-weighted and equal-weight summaries across repeat lengths |
| Qualities | FASTQ quality distribution, empirical error at each reported quality, read quality versus measured identity, neighbouring quality correlation, mate and cycle effects |
| Library | Depth variation at several scales, GC dependence accounting for available sequence, insert sizes, duplication, strand balance, overlap, adapters, clipping, unmapped reads and chimeras |
| RNA | Fragment coverage along transcripts, end bias, junction support, strandedness, isoform ambiguity, abundance recovery by expression range, gene and transcript counts |
| Downstream | Mapping ambiguity and placement, splice junctions, assembly continuity and misassemblies, variant precision and recall by type, size, repeat class and dosage, expression quantification |
| Resources | Wall time, CPU time, emitted bases per second, reads or pairs per second, peak resident memory, scratch space, compressed bytes, training cost and model size |

Define formulas, masks and denominators before comparing tools. For example, aligned identity can be measured as matches divided by matches plus substitutions plus inserted and deleted bases. Exclude splice skips from deletion counts. Report clipping independently. Separate exact simulated events from the alignments recovered by a mapper.

Include an inSVert challenge. Measure false positives on an unchanged reference, then compare identical haplotypes carrying known SVs across technologies and depths. Include unequal haplotype lengths and triploid dosage. Compare caller rankings and error patterns with an independent real truth set. Document when simulator coordinates refer to the altered haplotype and when a separate mapping to the canonical reference is needed.

### 1.6 Stress every candidate and validate the evaluator

Build tiny, hand-checkable fixtures and deliberately flawed controls before trusting benchmark results.

| Control | Expected signal |
|---|---|
| Perfect reads from unique sequence | No introduced errors, known coordinates and strand |
| Shuffle quality values while preserving their histogram | Error-by-quality agreement deteriorates |
| Move errors out of repeats while keeping total errors fixed | Context and repeat metrics detect the change |
| Concentrate errors at a few sites | Recurrent errors increase despite similar global identity |
| Bias sampling toward GC-rich fragments | Coverage-by-GC detects the distortion |
| Reverse RNA orientation or shift a junction by one base | Strand or junction checks fail |
| Duplicate, drop or swap mates | Pair consistency and quantity checks fail |

Run every viable algorithm and combination against the same development suite. Test individual components alone, in combination and by removing each from the final candidate. Include simple baselines. Record rejected approaches, unstable fits, excessive memory use and timeouts. Repeat stochastic workloads with multiple seeds.

Use a small deterministic suite for routine changes, a broader development suite for comparisons and a sealed final suite for frozen candidates. Run the latter only after selection. Do not tune against final results. If they guide another redesign, obtain fresh independent evidence for the next final claim.

Estimate uncertainty at the level of independent runs, samples, loci or genomic blocks as appropriate. Record support counts. Define practical equivalence margins using real-run variability and downstream effects before testing. A non-significant difference alone does not prove equivalence. Report wins, ties within the declared margin, losses and inconclusive comparisons separately.

Measure one thread and multiple thread counts on consumer hardware, plus larger workloads where available. Record CPU, RAM, OS, storage, versions, thread limits and caching conditions. Repeat measurements and show variability. Track memory as output size and worker count grow.

### 1.7 Definition of done

Milestone one ends only when another developer can reproduce the benchmark from the repository. Deliver all of the following.

- [ ] Versioned dataset manifest, acquisition and verification scripts, split registry, coverage matrix and documented gaps.
- [ ] Reproducible environments, pinned tools, exact commands, seeds, resource measurements and logs.
- [ ] Independent metric implementations with numerical tests and negative controls that fail for the intended reason.
- [ ] A small end-to-end run that works on a laptop and a documented full benchmark procedure.
- [ ] Actual baseline runs across DNA long reads, DNA short reads and bulk RNA, with real-versus-real comparisons, downstream evaluations, raw tables and readable reports.
- [ ] Predeclared evaluation rules, frozen final data and a tested way to add candidate simulators without changing the scoring code.
- [ ] A rerun from a clean environment, with discrepancies and unresolved limitations documented.

Use development data to prove the benchmark works. Keep the final test partition sealed. If a necessary dataset or baseline is unavailable, document the blocker and its effect on conclusions. Do not label unfinished comparisons complete.

## 2. Product scope and scientific constraints

Mimik generates basecalled reads from real empirical profiles. Users choose their experiment, inputs and output quantity. Do not expose manual controls for long-read length distributions, error rates, quality distributions, chimera frequencies or similar learned properties. Illumina cycle count, pairing and RNA orientation are explicit experiment settings.

| Platform | Built-in ID | Intended profile |
|---|---|---|
| ONT | `ont-r10-sup` | R10.4.1 SUP |
| ONT | `ont-r10-hac` | R10.4.1 HAC |
| ONT | `ont-r9` | R9.4.1 |
| PacBio | `revio-hifi` | Revio HiFi |
| PacBio | `sequel2-hifi` | Sequel II HiFi |
| PacBio | `sequel2-hifi-20kb` | Sequel II HiFi, human libraries of 15 to 20 kb |
| PacBio | `sequel2-clr` | Sequel II CLR |
| Illumina | `novaseq-x` | NovaSeq X |
| Illumina | `novaseq-x-q9` | NovaSeq X, newer runs with other quality values |
| Illumina | `novaseq-6000` | NovaSeq 6000 |
| Illumina | `nextseq-2000` | NextSeq 2000 |
| Illumina | `nextseq-2000-q40` | NextSeq 2000, newer runs with qualities up to 40 |
| Illumina | `hiseq-2500` | HiSeq 2500 |
| Illumina | `miseq` | MiSeq |

All 14 profiles ship with the installation and work offline. Support whole-genome DNA on all three platforms. Support bulk short-read RNA-seq and both paired and single ends on Illumina. Validate DNA and RNA behaviour separately even when they share an instrument ID. Document exact chemistry and software versions in metadata. Never silently substitute a different instrument or unvalidated profile.

Defer long-read transcriptomics, single-cell protocols, raw signals, built-in expression profiles and true-alignment BAM output. Leave room for them without implementing unused features now.

## 3. Command-line contract

Four commands. Long option names only. No shortcuts or positional input files. Keep the public interface small. The examples below use approved names. Do not revive `--layout`, `--single-end` or `--strandedness`.

### 3.1 Shared behaviour

| Option | Commands | Behaviour |
|---|---|---|
| `--model` | dna, rna | Required built-in ID or custom .mimik path |
| `--output` | dna, rna, train | Required prefix for simulations or complete .mimik filename for training |
| `--threads` | dna, rna, train | Default to available CPU capacity, respecting process limits. *Proposed* for train |
| `--seed` | dna, rna | Generate and display a random seed when omitted. Explicit seeds reproduce reads across thread counts |
| `--quiet` | dna, rna, train | Suppress informational output and progress. Keep warnings and errors. *Proposed* for train |
| `--overwrite` | dna, rna, train | Explicit permission to replace existing output files |
| `--help` | Top level and every command | Show concise, grouped help |

Accept plain and gzip-compressed FASTA throughout. Check all intended output paths before expensive work. A collision on either mate stops the run unless overwrite was requested. Never overwrite an input. Write temporary files safely, validate completion and avoid leaving partial output marked as successful. Return a nonzero exit code on failure. Explain what happened, why and how to fix it.

### 3.2 DNA

```bash
mimik dna --reference genome.fa --model ont-r10-sup --coverage 30x --output sample

mimik dna --reference hap1.fa hap2.fa hap3.fa \
    --model revio-hifi --coverage 30x --seed 42 --output banana

mimik dna --reference human.fa.gz --circular chrM \
    --model novaseq-6000 --ends paired --read-length 150 \
    --coverage 30x --output human
```

Required options are `--reference`, `--model`, `--coverage` and `--output`. Coverage is the sole quantity control for DNA. A single FASTA can contain many contigs. Multiple FASTAs represent one haplotype each. Keep file identity even when chromosome names repeat across haplotypes.

For target coverage C and H input haplotypes with lengths Gᵢ, target C × sum(Gᵢ) / H genomic bases. Allocate the expected number of bases proportionally to each haplotype's length. Each copy receives approximately C / H depth before local biases. Preserve complete reads and pairs at the cutoff and report achieved depth.

| Haplotype | Length | Target bases at 30× total | Expected depth |
|---|---:|---:|---:|
| A | 500 Mb | 5 Gb | 10× |
| B | 600 Mb | 6 Gb | 10× |
| C | 400 Mb | 4 Gb | 10× |
| Total | 1,500 Mb | 15 Gb | 30× relative to the 500 Mb mean |

*Counting convention:* count read bases that stand on a reference base, right or wrong, across both mates, including sequenced overlap twice. Adapters, inserted bases and ragged ends do not count. Illumina plans the number of pairs from the mean genomic bases of a pair, which short fragments lower. Long reads are planned by the length of their molecules, so deletions leave them slightly below the target (2.98x for 3x). The depth stated after a run is counted from the written reads.

`--circular` is optional and applies to DNA sequence IDs. Omit for all linear. Use `--circular all` for all circular, or `--circular chrM plasmid1` for selected entries. Require no FASTA edits. Allow origin-spanning molecules and record both intervals. Never join separate contigs by guessing their order. Reject unknown IDs. *Proposed:* apply repeated IDs across all matching haplotypes and indicate this in validation.

### 3.3 Bulk RNA

```bash
mimik rna --transcriptome transcripts.fa --expression quant.sf \
    --model novaseq-6000 --reads 10M --output sample

mimik rna --reference genome.fa --annotation genes.gtf \
    --expression abundance.tsv --model novaseq-6000 \
    --reads 10M --strand reverse --output sample
```

Require exactly one input route. Both require `--expression`, `--model`, `--reads` and `--output`. In paired mode, `--reads 10M` means 10 million pairs, or 20 million FASTQ records. In single mode it means 10 million reads. Reject DNA coverage in RNA mode.

| Route | Input | Ground truth |
|---|---|---|
| A | `--transcriptome` FASTA | Transcript ID, transcript interval and orientation |
| B | `--reference` genome FASTA and `--annotation` GTF | Same transcript information plus ordered genomic exon intervals and orientation |

Use one simulation path after obtaining transcript sequences. Route B reconstructs each transcript in biological order, including negative-strand transcripts, and retains the exon mapping. Validate sequence IDs, exon bounds and strand consistency. Test both routes with identical transcripts and the same seeds.

Detect expression tables by header. Read required columns and allow additional columns.

| Source | ID column | Abundance column |
|---|---|---|
| Salmon quant.sf | Name | TPM |
| Kallisto abundance.tsv | target_id | tpm |
| RSEM *.isoforms.results | transcript_id | TPM |
| Custom TSV | transcript_id | tpm |

Keep abundance separate from library and instrument models. Account for fragment opportunities and effective transcript lengths when translating TPM into fragment frequencies. Check that length is accounted for once. Reject invalid or negative values, all-zero inputs and ambiguous duplicate IDs. Report mismatches with examples. Do not silently discard expressed transcripts, strip version suffixes or treat gene counts as transcript TPM.

`--strand` accepts `forward`, `reverse` or `unstranded`. Forward means R1 or the single read follows transcript orientation. Reverse means it follows the opposite orientation. Unstranded permits either. R2 faces the other way in an ordinary inward-facing pair. Built-ins default to reverse. Custom models inherit inferred orientation. An explicit supported selection takes priority.

### 3.4 Illumina settings for both simulation commands

| Option | Default | Validation |
|---|---|---|
| `--ends paired` or `--ends single` | Paired for built-ins, learned setting for custom models | Paired training supports either. Single-end training supports single only |
| `--read-length` | Native model length, learned from the BAM for custom models | Bases per mate. Only accept lengths supported by that profile |

Reject both options for ONT and PacBio. A machine's theoretical cycle limit does not establish support in a particular trained model. Validate shorter runs before declaring them equivalent to truncation. Never invent missing R2 data.

The error should read as follows.

```text
Error: Cannot generate paired-end reads.
The model 'experiment.mimik' was trained on single-end data.
Use --ends single or choose a model trained on paired-end data.
```

### 3.5 Training

```bash
mimik train --reference genome.fa --bam reads.bam \
    --platform ont --output experiment.mimik

mimik train --rna --reference genome.fa --annotation genes.gtf \
    --bam genomic.bam --output tissue.mimik

mimik train --rna --transcriptome transcripts.fa \
    --bam transcriptomic.bam --output tissue.mimik
```

Training takes an aligned BAM and the corresponding reference FASTA. Users choose their aligner. No automatic FASTQ alignment in the MVP. Check reference names and lengths and verify available sequence checksums. Explain when exact assembly identity cannot be verified.

- DNA uses `--reference`. RNA uses `--rna` with genome plus GTF for genomic alignments or the matching transcriptome FASTA for transcriptomic alignments. *Proposed spelling:* reuse `--transcriptome` for the latter.
- `--platform` is optional and accepts `ont`, `pacbio` or `illumina`. Inspect BAM read groups. Request an explicit platform when absent or ambiguous. Distinguish missing metadata from a genuinely mixed file. Do not silently pool incompatible platforms, technologies or assays.
- Infer pairing from BAM flags. Keep orphaned paired reads distinct from actual single-end reads. Reject mixed single-end and paired-end datasets with an explanation.
- Infer RNA orientation from informative alignments during training. Exclude ambiguous overlaps. Show inference counts and uncertainty. Distinguish well-supported unstranded data from insufficient information. *Proposed:* reject inconclusive training with guidance rather than guessing.
- Detect trimmed reads, hard clipping, missing quality values, filtering and incomplete alignments. Document what the data can and cannot teach. A filtered BAM cannot recover the original proportion of missing reads. Guard against learning true biological variants as sequencing errors.
- Save one reusable `.mimik` file. No expression table is required for training. Do not embed the sample's expression levels as the model's expression profile.

### 3.6 Models and inspection

```bash
mimik models
mimik models --info ont-r10-sup
mimik models --info experiment.mimik
```

Built-in and custom profiles share one versioned format. `mimik models` lists the bundled catalogue. `--info` accepts a built-in ID or a file path. Display model version, platform, instrument and chemistry, applicable basecaller or consensus version, training dataset provenance, training read count and Mimik training version. Mark unavailable information as unknown. Include supported applications, pairing, lengths, RNA orientation where applicable, median read length and mean read accuracy.

Preserve compatibility information and identify exact model content for reproducibility. Validate corrupt, incomplete or incompatible files before simulation. Keep provenance useful without copying sensitive read names or private absolute paths into distributable models.

## 4. Output and reproducibility

With `--output sample`, long reads and single-end reads produce `sample.fastq.gz`. Paired reads produce synchronised `sample_R1.fastq.gz` and `sample_R2.fastq.gz`. Simulation writes compressed FASTQ only. No routine sidecar files or BAMs.

**Preserve origin in the FASTQ header.** Track source haplotype, contig or transcript, orientation and original intervals for every read. Retain mate relationships. Allow multiple source segments for junctions, circular wraparound or chimeras. Distinguish adapters and reads without a genomic origin. Do not claim coordinates on a different assembly without a real coordinate mapping.

*Proposed header grammar for review.* Use a stable first token and put annotations after whitespace. The examples use one-based inclusive intervals. Define identifier escaping, mate order, strand conventions and multi-segment order before freezing the format. Record transcript orientation independently from genomic orientation.

```text
@read_0001 hap=2 ref=chr3:10451-25450 strand=+
@read_0002 tx=TX1:51-150 strand=+
@read_0003 tx=TX1:51-150 strand=+ genomic=chr1:150-199,900-949 gstrand=+
```

In the last example the transcript has exons at 100–199 and 900–999. The 100-base template spans 50 bases of each exon. This mapping extends to three or more exons. Coordinates describe the source template. Sequencing indels can change the emitted length.

A downstream tool may discard FASTQ comments. Preserve the original FASTQ for truth lookup by read ID. Source intervals cannot reconstruct the exact edit history. Retain enough internal information for correctness tests and future true-alignment BAM support without forcing users to save it. Transcriptome-only input permits exact transcript alignments during simulation, but supplies no genomic exon map.

Given identical inputs, model content, Mimik version, settings and seed, emit identical uncompressed FASTQ records in identical order regardless of thread count. Avoid embedding wall-clock time in read IDs. Verify deterministic mate ordering and final coverage decisions. Record the resolved seed in normal terminal output. Under `--quiet`, users should supply a seed for reproducibility.

## 5. Terminal design

**Minimal, no logo.** Keep output readable in a standard terminal. Use color sparingly and preserve meaning without it. Use the approved mockups below as visual references. These private links require access to the owner's Library. All implementation details needed to reproduce the layouts are included here.

| Reference | What to keep | Final changes |
|---|---|---|
| [mimik-models-B.png](https://chatgpt.com/library?file_id=libfile_75c126d0c4648191bc9534e9c115d319&account_id=personal) | Grouped list B, one section per platform, colored model IDs, right-aligned measurements | Replace median accuracy with **mean accuracy**. Values in the image are illustrative |
| [mimik-progress.png](https://chatgpt.com/library?file_id=libfile_dc2d0debf7b08191a7834357f0e06630&account_id=personal) | One live line per run. Only the platform name takes the platform color | The three rows illustrate separate runs |
| [mimik-help.png](https://chatgpt.com/library?file_id=libfile_35ae835fab208191999bae386587d233&account_id=personal) | Thin rounded panels, mint commands and flags, muted types, short descriptions | Add `--overwrite` to applicable help panels and show all current options |

Use ONT blue `#68B8FF`, PacBio lavender `#C6ABFF`, Illumina orange `#FFA762` and mint `#84E1CE` for general command names and options. These are sample colors from the approved dark mockups. Respect the user's terminal background. Adapt to reduced color support, narrow screens and plain logs.

### Help and catalogue

Top-level help gives one sentence about Mimik, a four-row command panel and a short pointer to command help. Subcommand help groups required inputs, optional settings and platform-specific settings. Show alternative RNA input combinations clearly. Keep one usable example at the bottom of each command's help. Explain defaults in plain language.

The catalogue begins with the number of bundled models. Use the platform order ONT, PacBio, Illumina and the ID order in section 2. Each platform heading shows DNA or DNA + RNA and a thin rule. Columns read **Model ID**, **Instrument / mode**, **Median length**, **Mean accuracy**. Use measured training values. Distinguish observed accuracy from FASTQ quality scores. Do not hard-code illustrative numbers.

### Simulation and training

1. **Before simulation**, show reference filename or filenames and genome size where meaningful, selected model, target coverage or read count, threads, seed and output filenames. For RNA show the selected input route. Keep the summary short.
2. **During simulation**, update one line in place. Start with `mimicking {platform} reads...`, then an adaptive progress bar, percentage complete, estimated time remaining and current RAM. No throughput, elapsed timer or extra dashboard during the run.
3. **During training**, use `learning from {platform} reads...` with the same three indicators. If work cannot yet be estimated, show an unknown value until a defensible estimate exists. Do not require a separate full BAM scan solely for progress.
4. **After simulation**, show total reads, achieved coverage for DNA, mean read accuracy, N50 for long reads, elapsed time and peak RAM. Count pairs and individual reads unambiguously on one line. Omit irrelevant fields. No file size.
5. **After training**, show a compact summary of the learned model including inferred settings and the saved path.

Keep status and warnings on stderr. Avoid repeated control sequences in redirected logs. Keep help and model listings readable when piped. Honor `--quiet` without hiding errors. Rate-limit updates so rendering does not reduce throughput.

*Proposed metric convention:* calculate arithmetic mean of per-read identities, giving each eligible read equal weight. For training, use comparable aligned bases. For simulated reads, use known template edits with a documented equivalent denominator. Exclude non-template sequence and report how missing values are handled. Label estimates clearly when alignment and generation metrics differ. Never equate mean Phred score with mean accuracy.

## 6. Architecture and research freedom

Use Rust for the main CLI and simulation engine. Optimise for CPU use on consumer hardware. Select libraries pragmatically. Document choices that affect correctness, reproducibility or performance. Prefer a small number of clear interfaces. Avoid building a general plugin system before it is needed.

| Component | Owns | Boundary |
|---|---|---|
| Input | FASTA, annotations, abundance, haplotypes, sequence access and coordinate maps | Supplies oriented sequence and source identity |
| Library preparation | Molecule selection, fragmentation, insert distribution, bias, duplication and protocol-specific effects | Supplies physical fragments and read structure |
| Sequencing | Instrument-specific errors, quality strings and paired observations | Emits reads and internal edit history |
| Output | Record ordering, source annotations, compression and summaries | Receives complete records and never chooses biological properties |
| Training | Learn and validate reusable parameters from BAM plus reference | Produces the same versioned model format used by bundled profiles |

Separate experimental protocol from instrument technology. Keep common scheduling, seed handling, progress and memory accounting shared. A future single-cell library may add cell barcodes, UMIs, capture and biological variation while reusing Illumina sequencing. Future long-read RNA may reuse transcript handling and long-read observations. No requirement to implement either now.

### Choosing the statistical models

Codex has freedom to design and combine algorithms. No model family, context length, distribution, neural network, sampling method or specific competitor implementation is mandatory. Compare simple and more flexible approaches. Share algorithms across technologies when the evidence supports it.

- Test whether length, read accuracy, local sequence, error spacing and reported qualities need joint modelling. Compare conditional behaviour as well as marginal distributions.
- Check long homopolymers, repeated errors across molecules, high-quality tails and rare events. Show the data support behind fitted estimates. Avoid fitting genuine variants or alignment artifacts.
- For Illumina, evaluate per-cycle and mate effects, insert geometry, overlap, adapters and correlated pair quality. Both mates must originate from the same fragment.
- For RNA, separate abundance, fragmentation, library effects and instrument errors. Confirm that changing the expression table does not require retraining the instrument profile.
- Compare alternatives under identical inputs. Keep the simplest approach that achieves equivalent results across the relevant hard cases. Explain when additional complexity buys measurable accuracy or speed.

The earlier [mimik-algorithm-review.md](https://chatgpt.com/library?file_id=libfile_b9724467f99081918cc566f5d01b70ba&account_id=personal) is background for experiments and competitors. This specification supersedes its narrower scope and any suggestion of manual error overrides.

### Engineering checks

Bound in-flight work by memory, including large reads, paired records, compression and queues. Avoid keeping all simulated reads in memory. Profile reference access, sampling, quality emission and writing separately. Test compressed inputs and outputs, disk contention, small and large genomes and scaling across core counts. Validate statistical equivalence after every optimisation.

## 7. Software testing and documentation

Scientific benchmarking and software correctness require separate evidence. Make routine tests fast and deterministic. Keep expensive real-data comparisons reproducible outside routine tests.

| Test area | Minimum examples |
|---|---|
| Unit and numerical | Coverage arithmetic, TPM parsing and weighting, reverse complement, interval boundaries, N50, mean identity, output naming, seed handling |
| Property and edge cases | Equal sequence and quality lengths, legal symbols, intervals within bounds, circular wrap, negative-strand exons, very short contigs, ambiguous bases and empty inputs |
| Training | Missing platform metadata, incompatible read groups, orphan mates, conflicting flags, ambiguous RNA orientation, reference mismatches, clipped reads, corrupt or incompatible model files |
| Integration | Every command, both RNA routes, all native expression formats, gzip versus plain FASTA, single and paired mode, custom training followed by simulation, offline built-in loading |
| Regression | Fixed small inputs and expected records, same seed at different thread counts, stable mate IDs, errors and help snapshots, narrow and non-color terminals |
| Failure recovery | Partial writes, disk full, existing second mate, interrupted training, accidental input/output collisions, invalid flags, invalid model and assay combinations |
| Statistical | Multiple seeds, known synthetic distributions, negative controls, dependence between errors and quality, comparison to validated real-data baselines |

Document edge-case policy wherever the CLI cannot infer user intent. Test that errors name the problem, its cause and a concrete recovery. Include human-readable comments for non-obvious mathematics, file conventions and coordinate transformations.

**Keep the README extremely short.** Reserve the final README for an iterative session with the owner. During development keep only the minimum needed to identify the project, install it, run one example and locate the full documentation. Avoid marketing, repeated option tables, long tutorials, decorative filler and unsupported performance claims.

**Full documentation.** Write for a scientist trying to run and audit an experiment. Cover commands, input preparation, paired-end counting, polyploid depth, RNA orientation, models and their provenance, training assumptions, compatible settings, truth conventions, worked examples, failure modes, statistical methods, benchmark reproduction and known limitations. State what the simulator cannot reproduce. Verify examples against the CLI.

## 8. Handoff and later milestones

1. **Complete and validate the benchmark.** Deliver the evidence in section 1.7 first.
2. **Proposed next step.** Establish a minimal correct end-to-end simulation and training path, then compare candidate models on development data. Choose the starting platform based on benchmark readiness.
3. Expand to the full approved catalogue and both RNA workflows. Demonstrate validated performance per profile. Finish CLI behaviour and offline packaging.
4. Freeze candidates, run final comparisons and publish results including failures, uncertainty and unresolved risks. Review the README with the owner.

Before freezing a public detail still marked *proposed*, present it to the owner in a short discussion, one decision at a time. Work on the independent benchmark can proceed immediately. A release claim requires measured evidence. If a target is missed, say where, by how much and what remains to be tested.
