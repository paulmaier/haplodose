# haplodose

[![ci](https://github.com/paulmaier/haplodose/actions/workflows/ci.yml/badge.svg)](https://github.com/paulmaier/haplodose/actions/workflows/ci.yml)

A pregnant woman carries a recessive disease allele on one of her two copies of a gene, and the father is not available for testing. From the cell-free DNA in her blood, did the fetus inherit her copy with the disease allele, and does it carry two copies of the allele?

This project answers both questions on simulated data, with five models, and measures when each one is right, wrong, or should decline to call.

**Public data only, and simulated reads only.** The haplotypes come from a public panel, and every read count is simulated. This is a learning project. It does not reconstruct any company's method, and it is not a clinical tool.

## The problem

A few percent of the cell-free DNA in a pregnant woman's plasma comes from the pregnancy. That share is the *fetal fraction*, written f. The rest is her own. A *haplotype* is one of a person's two copies of a stretch of chromosome.

1. **The mother's side.** Did the fetus inherit her haplotype with the disease allele? At a SNP where she carries two different alleles, the answer moves the read share by only f/2, which is 2.5 points at a fetal fraction of 5%. One SNP cannot settle it, so the evidence is added up over many SNPs along her haplotype. This is relative haplotype dosage (Lo et al. 2010; Lam et al. 2012). It needs her *phase*: which alleles sit together on each of her haplotypes. Phase is estimated, and a *switch error* is a point where the estimate jumps to her other haplotype by mistake.
2. **The father's side.** Did the father pass a disease allele too? If so, the fetus has two copies. Without his sample, the direct evidence is the read share at the disease position. This project adds a second source: his copy is modeled as a patchwork of haplotypes from a reference set of other people.

## What is here

| Part | File | What it does |
|---|---|---|
| Data | `data.py` | Takes 1 Mb around *HBB* from gnomAD's phased HGDP + 1000 Genomes panel (read with bcftools), splits 4,091 people into training, validation, and test sets with relatives kept together, and chooses 281 common SNPs (the *panel*). Thirty Oceanian genomes are held out for a later test. |
| Simulator | `simulate.py` | Builds pregnancies from two people in the same set: a crossover in the mother, a fetal fraction of 2 to 10%, about 60 reads per SNP with sequencing error and site-to-site bias, and switch errors in her phase. |
| Formulas | `likelihood.py` | The fetal fraction, the mother's side with no flips allowed, the mother's side as a hidden Markov model (HMM), the chance of two copies, and a first version of the father's side. |
| Both parents | `joint.py` | One HMM that follows the mother's copy and the father's copy together, and a check on how well the reference set fits each family. |
| Networks | `features.py`, `model.py`, `train.py` | A convolutional and a recurrent network, trained on newly simulated pregnancies every epoch. |
| Evaluation | `evaluate.py`, `shift.py` | The five models on test people, and what happens when the families tested differ from the people the models were built on. |
| Pipeline | `main.nf`, `Dockerfile`, `.github/workflows/ci.yml` | Nextflow runs every step, Docker fixes the software, and GitHub Actions runs the tests and the whole pipeline on made-up data at every push. |

## The five models for the mother's side

Each one gives the probability that the fetus inherited the mother's haplotype with the disease allele.

- **Step 4b** (`haplotype_prob`): a formula. Relative haplotype dosage, assuming her phase has no errors. It is named for the step of the build in which it was written.
- **HMM** (`haplotype_prob_hmm`): the same evidence, but the answer may flip along the chromosome, at a crossover or at a switch error. The switch rate is estimated from the reads of a batch of cases, without labels.
- **Both parents** (`joint_prob`): the HMM, plus a second hidden state for which reference haplotype the father's copy resembles at each SNP. This is the copying model of Li and Stephens (2003), run on read counts.
- **Convolutional network** (`HaploCNN`) and **recurrent network** (`HaploGRU`): about 20,000 weights each. They see the read counts, the mother's genotype and phase, and the allele frequencies. They are told nothing about flips or reference haplotypes.

Everything that needed tuning was tuned on validation people. Each time a model was added after test results had been seen, the comparison moved to newly simulated test cases.

## Results

### 1. A formula that ignores phase errors is confidently wrong, and the networks did not beat the right classical model

7,000 test cases with switch errors (a rate of 0.003 per SNP where she carries two different alleles). A *confident call* is a probability above 0.99 or below 0.01. The last column takes each model's most confident cases, as many as step 4b calls, so that all five are judged on the same number of calls. Intervals are 95%, from resampling mothers.

| Model | Confident calls | Wrong among them | Accuracy at the same number of calls |
|---|---|---|---|
| Step 4b | 56% | 137 | 0.965 (0.958 to 0.971) |
| HMM | 38% | 17 | 0.978 (0.973 to 0.983) |
| Both parents | 38% | 12 | 0.984 (0.980 to 0.988) |
| Convolutional network | 30% | 23 | 0.964 (0.958 to 0.970) |
| Recurrent network | 34% | 16 | 0.972 (0.967 to 0.978) |

With switch errors, step 4b stays sure of itself and is wrong 137 times among its confident calls, against 17 for the HMM. The model of both parents is the most accurate (0.984), ahead of the HMM (0.978), because it knows that the father's alleles at neighboring SNPs travel together. The recurrent network (0.972) came close to the HMM without being told that the answer can flip. The convolutional network (0.964) did no better than step 4b (0.965). It averages over the SNPs, so it cannot treat the SNPs beyond a switch differently, and what it gains over step 4b is mostly calibration: dividing step 4b's log-odds by one fitted number (a *temperature*) takes its loss from 0.433 to 0.344, close to that network's 0.331. The loss is binary cross-entropy, which punishes confident wrong answers. Without switch errors the five models are within 0.4 points of one another (0.991 to 0.994).

In the figure, each curve adds cases from most to least confident, and each marker is where that model's own 0.99 cutoff puts it. Under switch errors, step 4b's marker sits well below the 0.99 it promises.

![Accuracy among calls at every call rate](results/eval/calls.png)

### 2. The largest gain came from modeling the father

The disease allele is played by a common SNP inside *HBB* that is not on the panel, so every model has to reason about a position it has no panel reads for. A *two-copy fetus* inherited the disease allele from both parents. Each entry is the share of two-copy fetuses found when the cutoff is set so that 98% of the other fetuses are correctly left alone (98% specificity). 1,006 to 1,021 two-copy fetuses among 20,000 test cases per column, no switch errors.

| The father's side | Same allele, 60 reads | Same allele, 2,000 low-bias reads | Different alleles, 60 reads |
|---|---|---|---|
| The allele's frequency | 10% | 64% | 62% |
| One reference haplotype in a 100 kb window | 53% | 79% | 77% |
| Both parents | 69% | 84% | 84% |
| Both parents, with the fit check | 68% | 84% | 84% |

*Same allele* means both parents carry the same disease allele at the same position, so the mother's own DNA hides the father's contribution there. *Different alleles* means his sits at another position, where any read that shows it must come from the fetus. *Low-bias* means less site-to-site bias at the disease position (an SD of 0.007 in read share, against 0.029 at panel SNPs).

In the hardest column, following the father's copy along the whole region found 69% of two-copy fetuses, against 10% from the allele's frequency. Which model answers the mother's side barely matters here: with the father's side held fixed, the five models were within 1.7 points of one another in every setting. The fit check, described below, costs under a point when the reference set fits.

### 3. Ancestry matters on the father's side, because it borrows other people's haplotypes

Two set-ups were built: one on all training people, and one on European training people only (allele frequencies, networks, and reference haplotypes). Both were scored on the same test cases, simulated region by region with both parents from one region. Regions are gnomAD's labels: AFR (African), AMR (American), CSA (Central and South Asian), EAS (East Asian), EUR (European), and MID (Middle Eastern). The mother's side is accuracy at the same number of calls, with switch errors. Two-copy fetuses found is for the same allele at 60 reads, with the fit check.

| Parents from | Mother's side, built on everyone | Mother's side, built on Europeans | Two-copy found, built on everyone | Two-copy found, built on Europeans |
|---|---|---|---|---|
| AFR | 0.990 | 0.985 | 64% (58% to 71%) | 11% (7% to 17%) |
| AMR | 0.984 | 0.983 | 71% (63% to 80%) | 43% (32% to 53%) |
| CSA | 0.990 | 0.986 | 53% (49% to 58%) | 34% (29% to 41%) |
| EAS | 0.985 | 0.989 | 42% (32% to 50%) | 28% (19% to 40%) |
| EUR | 0.984 | 0.981 | 66% (60% to 72%) | 63% (58% to 68%) |
| MID | 0.983 | 0.983 | 50% (27% to 73%) | 42% (23% to 66%) |

![Each region under the two set-ups](results/shift/shift.png)

**The mother's side does not depend on who the models were built on.** For all five models, in every region, the two set-ups are within 0.5 points of each other. Her haplotype comes from her own DNA.

**The father's side needs a reference set that resembles the family.** Built on Europeans only, European families lose nothing (66% and 63%). African families lose everything the reference set gave them: 64% falls to 11%, which is what the allele's frequency alone gives. American families fall from 71% to 43%, and Central and South Asian families from 53% to 34%. For East Asian and Middle Eastern families the intervals are too wide to read.

**A reference set that does not fit can do harm.** The next table scores the father's side directly, on every test case, with the European-only reference set: the average squared difference between the chance given to the father and what he did (1 if he passed a disease allele, 0 if not). Lower is better.

| Parents from | The allele's frequency | Both parents | With the fit check | Weight the check gave the reference set |
|---|---|---|---|---|
| AFR | 0.078 | 0.130 | 0.102 | 0.53 |
| AMR | 0.064 | 0.068 | 0.066 | 0.92 |
| CSA | 0.146 | 0.112 | 0.112 | 0.91 |
| EAS | 0.037 | 0.092 | 0.091 | 0.96 |
| EUR | 0.145 | 0.075 | 0.076 | 0.93 |
| MID | 0.061 | 0.055 | 0.056 | 0.90 |

For African families, the model of both parents with a European-only reference set is worse than the allele's frequency alone (0.130 against 0.078). It matches the father's copy to haplotypes that do not resemble it, and trusts the match. With 2,000 low-bias reads at the disease position it found 51% of two-copy fetuses, where the frequency alone found 64%.

**The fit check catches part of that.** It asks how much better the reference haplotypes explain a family's reads than allele frequencies do, compared with a typical family that the reference set fits. Where that gain is small, the father's chance is moved back toward the allele's frequency. It gave African families a weight of 0.53 and removed about half of the harm (0.102, and 59% of two-copy fetuses at 2,000 reads). It was tuned on validation people, under the same European-only set-up.

**It cannot catch every mismatch.** It does not help East Asian families (0.092 before, 0.091 after, against 0.037). The European haplotypes explain their reads about as well as they explain European families' reads, so the fit looks fine, and yet the disease allele sits on different haplotypes there. No check on fit can see that. Only labeled cases from that ancestry can.

## What the simulator leaves out

- **Cell-free DNA biology.** Fragment length (fetal fragments are shorter), GC and capture bias beyond one bias term, and copy-number changes in the mother.
- **A real disease allele.** The disease allele is played by a common SNP inside *HBB* that is not on the panel. A real disease allele is rarer and sits on fewer haplotypes, which should make it easier to recognize from its neighbors and harder to find in a small reference set.
- **Errors in the mother's genotype.** Her genotype is taken as known, and only her phase has errors.
- **Real phasing.** Switch errors are drawn at a fixed rate. Real ones depend on the method and on how well a reference panel covers her ancestry.
- **Truth for the panel itself.** The public haplotypes were phased statistically, so they are estimates too.
- **Depth and design.** 281 SNPs over 1 Mb at about 60 reads each is one choice among many, and it is not any assay's design.

## What I would do next

- Repeat the father's side with a real disease allele (HbS), from a panel that carries it.
- Replace simulated switch errors with real ones: phase held-out people against reference panels with and without their own population, and measure what the gap costs.
- Choose reference haplotypes by the family's ancestry, and check every result by ancestry with labeled cases. The fit check cannot see a reference set that fits the haplotypes but carries the disease allele on different ones.
- Fold the reference-size test into the pipeline. In a side run on validation people, cutting the reference set from 4,872 haplotypes to 49 cut two-copy fetuses found (same allele, 60 reads) from 70% to 32%.

## Run it

```bash
conda env create -f environment.yml
conda activate haplodose
pip install -e .
pytest -q                              # unit tests, on small made-up data
nextflow run . -profile test           # the whole pipeline on made-up data: minutes, no download
nextflow run . -resume                 # the real data: reads 1 Mb of the public panel over the internet; about an hour
```

With Docker, `docker build -t haplodose:dev .` and then `nextflow run . -profile test,docker` run the same steps inside a container. GitHub Actions does exactly that at every push.

The full run takes about an hour on an Apple-silicon laptop, and it reproduces every table in `results/` exactly. Those tables were first made with the same commands, run step by step:

```bash
# first the bcftools and curl commands of FETCH_REGION in main.nf, which write data/hbb.*
python -m haplodose.data --prefix data/hbb
python -m haplodose.train --network cnn --out results/cnn
python -m haplodose.train --network gru --out results/gru
python -m haplodose.train --network cnn --regions EUR --out results/cnn_eur
python -m haplodose.train --network gru --regions EUR --out results/gru_eur
python -m haplodose.evaluate --out results/eval
python -m haplodose.shift --out results/shift
```

No genotype data is stored in this repository. The first pipeline step reads the public panel directly, and the test profile makes up its own haplotypes.

## Data and references

- Koenig Z, et al. (2024). A harmonized public resource of deeply sequenced diverse human genomes. *Genome Research* 34:796. The phased haplotypes (version 2, SHAPEIT5) are in gnomAD's public bucket.
- Lo YMD, et al. (2010). Maternal plasma DNA sequencing reveals the genome-wide genetic and mutational profile of the fetus. *Science Translational Medicine* 2:61ra91.
- Lam KWG, et al. (2012). Noninvasive prenatal diagnosis of monogenic diseases by targeted massively parallel sequencing of maternal plasma: application to β-thalassemia. *Clinical Chemistry* 58:1467.
- Li N, Stephens M (2003). Modeling linkage disequilibrium and identifying recombination hotspots using single-nucleotide polymorphism data. *Genetics* 165:2213.

## License

MIT. See `LICENSE`.
