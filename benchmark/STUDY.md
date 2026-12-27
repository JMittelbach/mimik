# Development study: whole reads

Written by `python benchmark/study.py mimik final char` from development and validation runs only. `mimik` is the model before this round and `final` the one after it. `char` is the prototype whose every simulation is a run of its own.

Runs are the units. Figures and every run by itself are in `results/study/` after a run of the script.

## Relationships between properties

Distance to real runs, `mimik` → `final`. 1 is the distance between two real runs, so values up to about 1 cannot be told from a real run.

| Relationship | hiseq-2500 | miseq | novaseq-6000 | novaseq-x | nextseq-2000 |
|---|---:|---:|---:|---:|---:|
| read position and errors | 0.744 → 0.948 | 0.661 → 0.703 | 0.669 → 0.745 | 5.45 → 5.13 | 0.59 → 0.848 |
| read position and quality | 0.86 → 0.852 | 0.639 → 0.667 | 0.747 → 0.797 | 3.8 → 3.33 | 1.66 → 1.5 |
| reported quality and errors | 1.2 → 1.56 | 0.838 → 1.3 | 0.662 → 0.678 | 3.34 → 3.43 | 0.656 → 0.748 |
| sequence context and errors | 2.15 → 2.12 | 0.733 → 0.695 | 0.751 → 0.702 | 1.96 → 1.44 | 0.744 → 0.77 |
| homopolymer length and indels | 1.34 → 1.07 | 0.977 → 0.939 | 0.767 → 0.864 | 6.23 → 4.16 | 1.18 → 1.03 |
| GC and coverage | 1.55 → 1.57 | 0.671 → 0.711 | 0.738 → 0.75 | 0.812 → 1.34 | 0.801 → 0.79 |
| read quality and errors | 2.48 → 1.92 | 0.68 → 0.788 | 0.746 → 0.786 | 1.32 → 0.859 | 0.588 → 0.604 |
| errors in the worst 100 bases | 2.21 → 1.66 | 0.715 → 0.7 | 1.1 → 0.945 | 2.07 → 1.97 | 1.15 → 0.997 |
| insert size and quality | 0.902 → 0.892 | 0.632 → 0.641 | 0.895 → 0.933 | 3.9 → 3.43 | 0.758 → 0.729 |
| insert size and adapter | 16 → 14.6 | 0.935 → 0.75 | 0.664 → 0.608 | 8.98 → 5.53 | 0.57 → 0.511 |
| insert size and errors | 0.817 → 0.819 | 0.698 → 0.681 | 0.763 → 0.743 | 6.02 → 5.39 | 1.76 → 1.88 |
| quality of mate 1 and mate 2 | 1.01 → 1.06 | 0.618 → 0.64 | 0.69 → 0.675 | 2.39 → 2.11 | 1.62 → 1.58 |
| errors in overlapping mates (shared, single) | 9.6 → 1.71 | 1.37 → 0.684 | 4.9 → 0.664 | 8.97 → 2.48 | 1.96 → 0.81 |

| Relationship | ont-r10-hac | ont-r10-sup | revio-hifi | sequel2-hifi | sequel2-hifi-20kb |
|---|---:|---:|---:|---:|---:|
| read position and errors | 0.785 → 0.852 | 0.765 → 0.718 | 0.651 → 0.651 | 0.81 → 0.961 | 0.781 → 0.687 |
| read position and quality | 0.865 → 0.897 | 0.731 → 0.746 | 0.694 → 0.718 | 1.02 → 1.33 | 0.858 → 0.676 |
| reported quality and errors | 1 → 0.914 | 1.72 → 1.56 | 0.96 → 1.02 | 1.72 → 1.87 | 1.68 → 1.54 |
| sequence context and errors | 6.17 → 4.88 | 4.35 → 3.37 | 1.97 → 1.37 | 1.12 → 0.97 | 1.13 → 0.952 |
| homopolymer length and indels | 1.36 → 1.08 | 0.899 → 0.967 | 0.885 → 0.961 | 0.963 → 1.18 | 0.803 → 0.758 |
| GC and coverage | 1.14 → 0.922 | 1.55 → 1.69 | 2.65 → 2.13 | 1.05 → 1.07 | 0.804 → 0.779 |
| read quality and errors | 1.01 → 0.976 | 0.953 → 1.07 | 1.57 → 1.62 | 1.02 → 0.883 | 0.91 → 0.724 |
| errors in the worst 100 bases | 2.51 → 1.32 | 2.47 → 1.28 | 2.98 → 2.86 | 1.6 → 1.51 | 1.37 → 0.959 |
| read length and errors | 0.905 → 0.891 | 0.823 → 0.817 | 0.757 → 0.877 | 0.946 → 0.933 | 1.06 → 0.864 |
| read length and quality | 0.825 → 0.842 | 0.733 → 0.744 | 0.715 → 0.754 | 0.93 → 0.903 | 0.77 → 0.74 |

### Is that more than luck?

A change counts if it is larger than two standard errors of what another training seed and simulation seed change. Relationships are distances to real runs, properties of a run their distance from the mean of real runs in SDs.

| Profile | Relationships better | worse | luck | Run properties better | worse | luck | Largest losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| hiseq-2500 | 5 | 2 | 6 | 13 | 6 | 5 | errors late / early 2.05 → 4.96; coverage CV 1 kb 1.15 → 1.73; deleted bases /Mb 0.45 → 0.89 |
| miseq | 2 | 1 | 10 | 14 | 3 | 7 | spread of insert 0.61 → 1.76; reported quality and errors 0.84 → 1.30; quality late - early 0.06 → 0.21 |
| novaseq-6000 | 3 | 2 | 8 | 6 | 5 | 12 | mean quality 0.80 → 0.97; errors in the worst 5% of reads % 0.08 → 0.26; Q30 % 0.74 → 0.89 |
| novaseq-x | 11 | 1 | 1 | 14 | 8 | 2 | quality late - early 291.67 → 329.59; error-free reads % 10.61 → 18.60; errors in the worst 5% of reads % 0.03 → 1.97 |
| nextseq-2000 | 5 | 2 | 6 | 11 | 5 | 8 | quality of both mates, r 1.80 → 8.58; indel in runs of 4 to 6 % 0.10 → 4.79; substitutions /Mb 2.78 → 5.68 |
| ont-r10-hac | 3 | 0 | 7 | 1 | 2 | 19 | reads clipped by a tenth % 0.43 → 0.83; inserted bases /Mb 0.30 → 0.68 |
| ont-r10-sup | 2 | 0 | 8 | 3 | 1 | 18 | indel in runs from 7 on % 0.08 → 1.53 |
| revio-hifi | 1 | 0 | 9 | 5 | 0 | 17 | none |
| sequel2-hifi | 0 | 2 | 8 | 5 | 3 | 14 | quality promised minus kept 0.19 → 1.40; read quality and errors, r 2.60 → 3.65; substitutions /Mb 0.96 → 1.62 |
| sequel2-hifi-20kb | 3 | 0 | 7 | 5 | 0 | 17 | none |

## Rare and extreme reads

Limits hold 1% of the reads of the training runs. Shares in percent. Real is the range over runs, simulated the mean over seeds.

| Profile | Extreme in | Limit | Real reads beyond | Reads, real | mimik | final | Errors, real | mimik | final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hiseq-2500 | mean quality | 22.2 | 3667 | 0.75 to 1.2 | 1.1 | 1.1 | 9.2 to 12 | 9.4 | 10 |
| hiseq-2500 | observed error rate | 0.0753 | 3799 | 0.87 to 1.1 | 0.62 | 0.7 | 13 to 15 | 9.3 | 11 |
| hiseq-2500 | errors in the worst 100 bases | 12 | 3297 | 0.72 to 1 | 0.59 | 0.62 | 12 to 13 | 9 | 9.7 |
| hiseq-2500 | clipped share | 0.301 | 3873 | 0.92 to 1.1 | 1.2 | 1.2 | 2.7 to 3.1 | 3.3 | 3.3 |
| hiseq-2500 | quality promised minus kept | 14.2 | 4213 | 0.85 to 1.3 | 0.61 | 0.88 | 0.97 to 1.9 | 0.81 | 0.9 |
| miseq | mean quality | 20.4 | 2220 | 0.33 to 1.9 | 1 | 1.2 | 3.1 to 9.4 | 5.5 | 6.3 |
| miseq | observed error rate | 0.0755 | 2132 | 0.43 to 1.6 | 0.84 | 0.79 | 4.9 to 11 | 6.6 | 7 |
| miseq | errors in the worst 100 bases | 14 | 1891 | 0.29 to 1.5 | 0.66 | 0.66 | 5 to 8.4 | 5.1 | 5.8 |
| miseq | clipped share | 0.571 | 3679 | 0.063 to 4.6 | 0.1 | 0.96 | 0.087 to 0.39 | 0.068 | 0.28 |
| miseq | quality promised minus kept | 10.2 | 2174 | 0.0077 to 2.7 | 1 | 1.6 | 0.002 to 2.2 | 0.41 | 0.61 |
| novaseq-6000 | mean quality | 27.8 | 1358 | 0.77 to 1.1 | 1.1 | 1.2 | 17 to 25 | 19 | 20 |
| novaseq-6000 | observed error rate | 0.053 | 1247 | 0.61 to 1.3 | 0.7 | 0.8 | 20 to 30 | 20 | 23 |
| novaseq-6000 | errors in the worst 100 bases | 7 | 991 | 0.48 to 1.1 | 0.55 | 0.65 | 17 to 26 | 17 | 20 |
| novaseq-6000 | clipped share | 0.146 | 1267 | 0.38 to 2.2 | 0.64 | 0.65 | 2 to 8.2 | 3.9 | 4.3 |
| novaseq-6000 | quality promised minus kept | 13.4 | 1360 | 0.77 to 1.3 | 1.1 | 1.6 | 1.7 to 4.7 | 3.4 | 3.6 |
| novaseq-x | mean quality | 33 | 1163 | 0.76 to 1.2 | 4.3 | 3.8 | 16 to 27 | 44 | 41 |
| novaseq-x | observed error rate | 0.0133 | 922 | 0.54 to 1.1 | 6.1 | 3.6 | 19 to 31 | 67 | 49 |
| novaseq-x | errors in the worst 100 bases | 2 | 782 | 0.46 to 0.88 | 5.2 | 3.2 | 17 to 28 | 61 | 47 |
| novaseq-x | clipped share | 0 | 959 | 0.67 to 0.99 | 2.1 | 2 | 3.3 to 6.9 | 5.8 | 6.1 |
| novaseq-x | quality promised minus kept | 20 | 217 | 0.13 to 0.24 | 0.42 | 0.23 | 2.2 to 3.6 | 2.2 | 1.1 |
| nextseq-2000 | mean quality | 26.7 | 458 | 0.88 to 1.1 | 0.61 | 0.61 | 13 to 16 | 10 | 13 |
| nextseq-2000 | observed error rate | 0.0465 | 452 | 0.93 to 1.1 | 0.73 | 0.83 | 23 to 25 | 17 | 22 |
| nextseq-2000 | errors in the worst 100 bases | 5 | 394 | 0.8 to 0.93 | 0.59 | 0.69 | 21 to 24 | 15 | 20 |
| nextseq-2000 | clipped share | 0.576 | 435 | 0.76 to 1.1 | 0.4 | 0.41 | 0.18 to 0.27 | 0.14 | 0.13 |
| nextseq-2000 | quality promised minus kept | 11.1 | 453 | 0.85 to 1.1 | 2.6 | 3.1 | 1.6 to 11 | 9.1 | 9.2 |
| ont-r10-hac | mean quality | 10 | 289 | 0.76 to 1.3 | 0.52 | 0.7 | 5.3 to 15 | 4.8 | 7.8 |
| ont-r10-hac | observed error rate | 0.216 | 296 | 0.63 to 1.3 | 0.28 | 0.46 | 5.5 to 15 | 2.7 | 5.8 |
| ont-r10-hac | errors in the worst 100 bases | 59 | 246 | 0.52 to 1.1 | 0.017 | 1.6 | 4.3 to 11 | 0.14 | 18 |
| ont-r10-hac | clipped share | 0.493 | 268 | 0.51 to 1.5 | 0.83 | 0.86 | 0.51 to 4.2 | 0.28 | 0.32 |
| ont-r10-hac | quality promised minus kept | 3.18 | 266 | 0.44 to 1.4 | 1.1 | 1.3 | 0.021 to 0.5 | 0.033 | 0.047 |
| ont-r10-sup | mean quality | 12.9 | 299 | 0.71 to 1.2 | 0.65 | 0.75 | 8.5 to 18 | 9.4 | 12 |
| ont-r10-sup | observed error rate | 0.157 | 302 | 0.77 to 1.3 | 0.43 | 0.69 | 9.9 to 25 | 7.8 | 12 |
| ont-r10-sup | errors in the worst 100 bases | 53 | 273 | 0.62 to 1.3 | 0.05 | 1.2 | 9.5 to 19 | 0.86 | 24 |
| ont-r10-sup | clipped share | 0.496 | 271 | 0.56 to 1.5 | 1.1 | 1.1 | 0.25 to 3.8 | 0.3 | 0.27 |
| ont-r10-sup | quality promised minus kept | 7.43 | 271 | 0.39 to 1.9 | 2 | 1.8 | 0.014 to 0.11 | 0.038 | 0.056 |
| revio-hifi | mean quality | 29.7 | 128 | 0.39 to 1.8 | 0.96 | 1 | 2.3 to 10 | 7.7 | 8 |
| revio-hifi | observed error rate | 0.0102 | 118 | 0.51 to 1.6 | 1.3 | 1.5 | 3.6 to 11 | 11 | 11 |
| revio-hifi | errors in the worst 100 bases | 18 | 132 | 0.77 to 1.3 | 0.12 | 0.17 | 2.9 to 4 | 0.61 | 0.7 |
| revio-hifi | clipped share | 0.0153 | 116 | 0.35 to 1.7 | 0.0062 | 0.73 | 0.24 to 1 | 0 | 0.67 |
| revio-hifi | quality promised minus kept | 4.32 | 128 | 0.57 to 1.6 | 0.16 | 0.29 | 0.36 to 1.1 | 0.046 | 0.1 |
| sequel2-hifi | mean quality | 44.2 | 49 | 0.58 to 1.4 | 2.8 | 1.5 | 2.6 to 6.6 | 14 | 6.9 |
| sequel2-hifi | observed error rate | 0.0107 | 55 | 0.23 to 1.6 | 1.3 | 1.2 | 1.4 to 8.5 | 7.1 | 6.2 |
| sequel2-hifi | errors in the worst 100 bases | 13.6 | 45 | 0.46 to 1.3 | 0.16 | 0.26 | 1.4 to 3.2 | 0.67 | 0.68 |
| sequel2-hifi | clipped share | 0.0139 | 43 | 0.35 to 1.4 | 0.043 | 0.55 | 0.028 to 1.4 | 0.011 | 0.52 |
| sequel2-hifi | quality promised minus kept | 11.4 | 47 | 0.58 to 1.3 | 1.7 | 1.3 | 0.011 to 0.9 | 0.068 | 0.058 |
| sequel2-hifi-20kb | mean quality | 46.2 | 35 | 0.19 to 1.3 | 1.9 | 2 | 0.73 to 4.9 | 9.6 | 7.2 |
| sequel2-hifi-20kb | observed error rate | 0.0129 | 58 | 0.39 to 2.7 | 3.1 | 0.82 | 2.3 to 12 | 17 | 3.8 |
| sequel2-hifi-20kb | errors in the worst 100 bases | 18 | 37 | 0.46 to 1.3 | 0.23 | 0.62 | 0.95 to 3.5 | 0.84 | 1.4 |
| sequel2-hifi-20kb | clipped share | 0.0758 | 42 | 0.31 to 1.9 | 0 | 0.83 | 0.4 to 2.2 | 0 | 0.78 |
| sequel2-hifi-20kb | quality promised minus kept | 5.92 | 36 | 0.2 to 1.8 | 0.61 | 1 | 0.036 to 0.63 | 0.14 | 0.27 |

## Run properties that `final` still misses

Properties whose simulated mean lies outside the range of all real runs.

| Profile | Property | Real, mean (range) | mimik | final |
|---|---:|---:|---:|---:|
| hiseq-2500 | quality promised minus kept | 1.84 (1.62 to 1.99) | 1.61 | 1.56 |
| hiseq-2500 | clipped bases % | 0.996 (0.903 to 1.11) | 1.19 | 1.19 |
| hiseq-2500 | reads clipped by a tenth % | 3.07 (2.68 to 3.5) | 3.66 | 3.65 |
| hiseq-2500 | coverage CV 1 kb | 0.319 (0.311 to 0.325) | 0.314 | 0.311 |
| hiseq-2500 | coverage and GC, r | -0.289 (-0.325 to -0.252) | -0.38 | -0.371 |
| hiseq-2500 | errors late / early | 6.65 (6.25 to 7.09) | 6.08 | 5.27 |
| hiseq-2500 | spread of insert | 146 (140 to 152) | 140 | 140 |
| hiseq-2500 | adapter reads % | 0.0185 (0.0142 to 0.0284) | 0.118 | 0.111 |
| hiseq-2500 | insert and quality, r | -0.325 (-0.358 to -0.297) | -0.259 | -0.263 |
| hiseq-2500 | quality of both mates, r | 0.685 (0.67 to 0.691) | 0.655 | 0.655 |
| hiseq-2500 | errors shared by both mates /Mb | 317 (268 to 366) | 25.9 | 225 |
| miseq | spread of read quality | 3.81 (3.19 to 4.05) | 4.11 | 4.17 |
| miseq | indel in runs from 7 on % | 0.298 (0.0684 to 0.559) | 0.0971 | 0.0646 |
| miseq | spread of insert | 142 (108 to 180) | 160 | 194 |
| novaseq-6000 | mean quality | 35.8 (35.7 to 35.9) | 35.8 | 35.7 |
| novaseq-x | substitutions /Mb | 972 (877 to 1,067) | 2,885 | 2,705 |
| novaseq-x | deleted bases /Mb | 21.2 (17.3 to 25.1) | 8.95 | 13.1 |
| novaseq-x | mean quality | 39.6 (39.5 to 39.7) | 38.7 | 38.8 |
| novaseq-x | Q30 % | 97.8 (97.2 to 98.4) | 93.6 | 94.2 |
| novaseq-x | error-free reads % | 89.1 (88.8 to 89.5) | 83.7 | 79.5 |
| novaseq-x | clipped bases % | 0.121 (0.0947 to 0.147) | 0.452 | 0.423 |
| novaseq-x | reads clipped by a tenth % | 0.359 (0.293 to 0.425) | 1.34 | 1.25 |
| novaseq-x | errors in the worst 5% of reads % | 60.4 (58.9 to 61.9) | 60.3 | 56.2 |
| novaseq-x | spread of read quality | 1.4 (1.23 to 1.57) | 2.67 | 2.53 |
| novaseq-x | coverage and GC, r | 0.0288 (-0.0303 to 0.0879) | 0.0144 | 0.121 |
| novaseq-x | read quality and errors, r | -0.224 (-0.247 to -0.2) | -0.48 | -0.46 |
| novaseq-x | errors late / early | 1.2 (1.11 to 1.28) | 1.64 | 1.66 |
| novaseq-x | quality late - early | -0.0185 (-0.0196 to -0.0173) | -0.499 | -0.561 |
| novaseq-x | indel in runs of 4 to 6 % | 0.0815 (0.0721 to 0.091) | 0.0177 | 0.0369 |
| novaseq-x | indel in runs from 7 on % | 0.7 (0.503 to 0.897) | 0 | 0.0677 |
| novaseq-x | median insert | 312 (279 to 346) | 388 | 360 |
| novaseq-x | spread of insert | 68.8 (52 to 85.5) | 109 | 114 |
| novaseq-x | adapter reads % | 0.224 (0.208 to 0.24) | 1.12 | 0.956 |
| novaseq-x | insert and quality, r | -0.114 (-0.181 to -0.0462) | -0.153 | -0.199 |
| novaseq-x | quality of both mates, r | 0.49 (0.462 to 0.517) | 0.571 | 0.615 |
| novaseq-x | errors shared by both mates /Mb | 371 (368 to 373) | 8.53 | 367 |
| nextseq-2000 | substitutions /Mb | 2,768 (2,721 to 2,814) | 2,587 | 2,398 |
| nextseq-2000 | mean quality | 32.5 (32.4 to 32.6) | 32.7 | 32.7 |
| nextseq-2000 | Q30 % | 89.9 (89.4 to 90.4) | 91.1 | 91 |
| nextseq-2000 | quality promised minus kept | -0.802 (-0.873 to -0.732) | -0.5 | -0.891 |
| nextseq-2000 | clipped bases % | 2.79 (1.74 to 3.84) | 1.68 | 1.7 |
| nextseq-2000 | spread of read quality | 1.49 (1.45 to 1.53) | 1.27 | 1.31 |
| nextseq-2000 | coverage CV 1 kb | 4.54 (1.86 to 7.22) | 0.718 | 0.714 |
| nextseq-2000 | read quality and errors, r | -0.457 (-0.486 to -0.428) | -0.376 | -0.36 |
| nextseq-2000 | errors late / early | 3.12 (2.46 to 3.78) | 2.79 | 1.97 |
| nextseq-2000 | indel in runs of 4 to 6 % | 0.026 (0.0243 to 0.0278) | 0.0258 | 0.0377 |
| nextseq-2000 | quality of both mates, r | 0.561 (0.554 to 0.569) | 0.542 | 0.47 |
| ont-r10-hac | spread of read quality | 6.26 (5.78 to 6.57) | 6.52 | 6.57 |
| ont-r10-hac | read quality and errors, r | -0.66 (-0.724 to -0.581) | -0.807 | -0.806 |
| ont-r10-hac | quality late - early | -0.548 (-0.802 to -0.335) | -0.245 | -0.287 |
| ont-r10-sup | quality promised minus kept | 0.198 (-0.255 to 0.563) | 0.563 | 0.6 |
| ont-r10-sup | clipped bases % | 2.66 (1.73 to 4.08) | 1.31 | 1.66 |
| ont-r10-sup | read quality and errors, r | -0.687 (-0.734 to -0.65) | -0.768 | -0.759 |
| ont-r10-sup | quality late - early | -0.616 (-0.826 to -0.462) | -0.26 | -0.341 |
| ont-r10-sup | indel in runs from 7 on % | 12.2 (11.8 to 12.8) | 12.2 | 12.8 |
| revio-hifi | errors in the worst 5% of reads % | 28.5 (27.6 to 30.1) | 30.9 | 31.3 |
| revio-hifi | coverage and GC, r | -0.32 (-0.377 to -0.272) | -0.0277 | -0.0726 |
| revio-hifi | read quality and errors, r | -0.912 (-0.924 to -0.899) | -0.953 | -0.952 |
| revio-hifi | quality late - early | 0.0868 (0.04 to 0.137) | 0.0219 | 0.0345 |
| sequel2-hifi | substitutions /Mb | 218 (194 to 254) | 245 | 263 |
| sequel2-hifi | coverage CV 1 kb | 0.483 (0.459 to 0.512) | 0.547 | 0.531 |
| sequel2-hifi | read quality and errors, r | -0.929 (-0.938 to -0.922) | -0.945 | -0.952 |
| sequel2-hifi-20kb | substitutions /Mb | 198 (142 to 278) | 267 | 287 |
| sequel2-hifi-20kb | read quality and errors, r | -0.927 (-0.936 to -0.914) | -0.954 | -0.956 |
| sequel2-hifi-20kb | spread of read length | 1,819 (1,181 to 2,090) | 2,185 | 2,188 |
| sequel2-hifi-20kb | read length and errors, r | 0.154 (0.0601 to 0.212) | 0.256 | 0.239 |

## What the real runs share

Runs of one library differ less than runs of different studies, so a ratio of 1 is a strict aim for some platforms and a loose one for others. Columns on the right: difference of two runs in SDs of all runs of the profile, median over properties, with the number of pairs.

| Profile | Runs | Libraries | Donors or strains | Studies | Same library | Same donor | Same study | Study differs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hiseq-2500 | 7 | 1 | 1 | 1 | 1.14 (21) | - | - | - |
| miseq | 6 | 6 | 6 | 6 | - | - | - | 1.16 (15) |
| novaseq-6000 | 5 | 5 | 4 | 2 | - | 0.86 (1) | 0.94 (3) | 1.36 (6) |
| novaseq-x | 2 | 2 | 1 | 1 | - | 1.41 (1) | - | - |
| nextseq-2000 | 2 | 2 | 2 | 2 | - | - | - | 1.41 (1) |
| ont-r10-hac | 8 | 8 | 4 | 1 | - | 0.66 (4) | 1.16 (24) | - |
| ont-r10-sup | 8 | 8 | 4 | 1 | - | 0.83 (4) | 1.17 (24) | - |
| revio-hifi | 5 | 3 | 2 | 2 | 0.46 (2) | 1.32 (2) | - | 1.51 (6) |
| sequel2-hifi | 6 | 1 | 1 | 1 | 1.14 (15) | - | - | - |
| sequel2-hifi-20kb | 7 | 1 | 1 | 1 | 1.06 (21) | - | - | - |

## Differences between runs

Spread: median over properties of simulated / real spread, 1 is right. Unseen: mean distance (CRPS in real SDs, lower is better) to runs that no model saw, with their number. Left out: the same when each training run in turn is predicted from the others, by their average or by drawn characters.

| Profile | Real runs | Spread mimik | Spread final | Spread char | Unseen mimik | Unseen final | Unseen char | Left out: average | Left out: character |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hiseq-2500 | 7 | 0.27 | 0.212 | 0.731 | 2.923 (2) | 2.593 (2) | 2.643 (2) | 0.899 | 0.652 |
| miseq | 6 | 0.0234 | 0.0309 | 0.272 | 0.990 (1) | 0.787 (1) | 1.004 (1) | 0.900 | 0.680 |
| novaseq-6000 | 5 | 0.175 | 0.16 | 0.829 | 0.947 (1) | 0.954 (1) | 0.926 (1) | 0.967 | 0.697 |
| novaseq-x | 2 | 0.156 | 0.16 | 0.818 | 21.890 (2) | 18.682 (2) | 19.336 (2) | too few runs | too few runs |
| nextseq-2000 | 2 | 0.12 | 0.158 | 0.283 | 1.521 (2) | 1.546 (2) | 2.100 (2) | too few runs | too few runs |
| ont-r10-hac | 8 | 0.296 | 0.283 | 0.762 | 0.931 (3) | 0.855 (3) | 0.830 (3) | 0.856 | 0.640 |
| ont-r10-sup | 8 | 0.355 | 0.236 | 1.45 | 0.929 (3) | 0.883 (3) | 0.939 (3) | 0.871 | 0.643 |
| revio-hifi | 5 | 0.372 | 0.489 | 0.742 | 1.228 (1) | 1.171 (1) | 1.072 (1) | 1.020 | 0.675 |
| sequel2-hifi | 6 | 0.618 | 1.22 | 1.01 | 0.869 (2) | 0.645 (2) | 0.735 (2) | 0.941 | 0.667 |
| sequel2-hifi-20kb | 7 | 0.362 | 0.37 | 1.05 | 1.350 (2) | 0.929 (2) | 0.738 (2) | 0.901 | 0.641 |

## Can a classifier tell them from unseen runs?

Area under the curve, 0.5 is best. The first row of each profile shows what other real runs get.

| novaseq-6000, against new-HV5TMDSX7 | sequence | quality | alignment | all |
|---|---:|---:|---:|---:|
| other real runs | 0.661 (0.528 to 1.000) | 0.707 (0.605 to 0.999) | 0.775 (0.674 to 1.000) | 0.799 (0.717 to 1.000) |
| mimik | 0.537 (0.528 to 0.548) | 0.651 (0.649 to 0.653) | 0.658 (0.650 to 0.663) | 0.740 (0.734 to 0.744) |
| final | 0.534 (0.526 to 0.545) | 0.644 (0.630 to 0.653) | 0.654 (0.648 to 0.660) | 0.744 (0.743 to 0.745) |
| char | 0.546 (0.511 to 0.568) | 0.680 (0.668 to 0.695) | 0.664 (0.606 to 0.715) | 0.765 (0.719 to 0.799) |
