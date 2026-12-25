# Checksums of simulated reads for the given platforms, to show that a change left them alone.
for p in "$@"; do target/release/mimik dna --reference data/panel/ont-r10-sup-38/ref.fa --model data/models/$p.mimik --coverage 1 --seed 5 --threads 3 --output data/same --overwrite --quiet && echo "$p $(zcat data/same*.fastq.gz | sha256sum | cut -c1-24)"; rm -f data/same*.fastq.gz; done
