# Audit of all sequencing runs, December 2026

Every run that taught, chose or judged a model was looked at again by the same facts. This page lists the faults and what follows from
them. `gather.py` applies the rules to every new run, and `gathered.json` keeps the facts of each.

## What was measured

| Fact | Question | Ruled out |
|---|---|---|
| machine | Do the read names and quality values belong to this machine? | if not |
| mapped | How many reads belong to the genome of the sample? | below 80% |
| differ | How often does the sample differ from its genome? | above 300 in a million bases |
| mixed | At how many places does a second strain show? Only bases of quality 30 or more count. | above 1,000 in a million |
| thin | How much of the genome is hardly covered? | above 60% |
| full | How many reads have their full length? | below 30% |
| cut | How many reads did somebody shorten at their poor end? | 10% or more |
| adapter | How many reads run into the adapter? | 50% or more |
| damage | How many confident errors were in the DNA before it was read, as after oxidation? | 50% or more, not in the final test |
| cycles | Did the machine fail at single cycles? | any, not in the final test |
| poor | How many HiFi reads promise less than 99%? | above 50% |

No run is ruled out because its reads hold many errors. That is what a model has to learn.

## Faulty runs among the old ones

| Run | Filed as | Fault | Where it was used |
|---|---|---|---|
| SRR33838381 | MiSeq | oxidised DNA, 65% of the confident errors, and one failed cycle | training until 2026-12-27, replaced |
| SRR7517878 | MiSeq | 73% mapped, 87% hardly covered, differs 400 times in a million | nowhere |
| SRR30616035 | MiSeq | one failed cycle | choice of methods |
| SRR25475145, SRR25474716 | MiSeq | not one read in a thousand belongs to the genome | drawn, left out of the final test |
| SRR1926311 | MiSeq | differs 5,992 times in a million, three failed cycles | final test |
| DRR046812 | MiSeq | 72% of the genome hardly covered | drawn |
| SRR1770413 | MiSeq | 71% mapped | final test |
| SRR12801201 | MiSeq | 56% of the reads run into the adapter | drawn |
| ERR3394482, SRR18244207 | HiSeq 2500 | 0.3% and 1.1% mapped | drawn |
| SRR9031867 | HiSeq 2500 | written by a MiSeq | drawn |
| SRR8404658 | HiSeq 2500 | seven quality values only, a different software | final test, the only sealed run |
| SRR12013804, SRR5280227 | HiSeq 2500 | the same | nowhere |
| SRR35971150 | NextSeq 2000 | differs 3,602 times in a million, and a second strain | choice of methods |
| SRR31620076 | NextSeq 2000 | differs 492 times in a million | choice of methods |
| SRR40349167 | NextSeq 2000 | written by a NextSeq 500 | drawn |
| SRR38946124 | NextSeq 2000 | 95% of the genome hardly covered | nowhere |
| SRR28349201, SRR29428862 | NovaSeq X | written by a NovaSeq 6000 | drawn, or nowhere |
| SRR39558287 | NovaSeq X | differs 1,892 times in a million, and a second strain | final test, the only run |
| SRR33540975 | NovaSeq X | one failed cycle | training |
| SRR35102198, SRR35607078 | NovaSeq 6000 | written by a NovaSeq X | drawn, left out of the final test |
| SRR25317270 | NovaSeq 6000 | written by a NextSeq 500 | drawn, left out |
| SRR18161368 | NovaSeq 6000 | six quality values, a different software | drawn, left out |
| SRR31768887 | NovaSeq 6000 | 41% mapped, 68% hardly covered | final test |
| SRR32205199 | NovaSeq 6000 | 39 quality values, 44% mapped | final test, by mistake, see `FINAL.md` |
| SRR22575049 | NovaSeq 6000 | eight failed cycles | final test |

*Drawn* means picked for the final test and refused there, or not needed.

The rules of the final test did not ask for all of these facts, so seven faulty runs took part. What that means for its results:

* **NovaSeq 6000**: the verdict stays without the three faulty runs. Mimik is found with 0.803, another real run with 0.810, and the
  difference is -0.007 (-0.040 to +0.026).
* **HiSeq 2500**: the result on the sealed run, 1.000 for every tool, says nothing about the model. A run with seven quality values can
  always be told from one with forty.
* **NovaSeq X**: 0.733 was measured on a run that holds two strains. The number is a description of that run only.
* **MiSeq**: the verdict had no value before and was not computed again.

## Weak rather than faulty

* **HiSeq 2500**: the model learned from five flow cells of one library. One laboratory, one sample.
* **NextSeq 2000**: two runs of yeast, and both runs for the choice of methods are faulty.
* **Sequel II**: each model learned from one donor and one library. The 11 kb runs for the choice of methods used chemistry from before the release.
* **ONT R10**: all cells come from Oxford Nanopore itself.
* **Revio**: four cells from two laboratories.
* **NovaSeq X, MiSeq**: five and seven runs of microbes from different laboratories. Fewer than the differences between runs ask for.

The cells of long reads agree with each other in length, errors and promised accuracy, and none is faulty.

## Faults of ours

* A second strain was at first suspected in 18 more runs. It was poor bases that agree by chance. Only confident bases count now.
* Damage of the DNA was overestimated by 10 to 80% for the same reason, so models added errors to good bases that real reads do not have.
* Runs of the NextSeq and NovaSeq X were called cut although the software of the machine removes adapters by itself.
* The last base of a read was treated like any other. It is wrong in up to 30% of MiSeq reads and then mostly repeats the one before.
