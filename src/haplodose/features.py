"""Turn simulated cases into the arrays the network reads (step 6).

Each case becomes a (channels, SNPs) array: one row per channel and one
column per panel SNP. A batch is then (cases, channels, SNPs), the shape
nn.Conv1d expects.

The channels hold what the likelihood model is given and nothing more: read
counts, the mother's genotype, her observed haplotype 1, and the ALT
frequencies in the training people. The fetal fraction estimated in step 4a
goes to the network separately, as one number per case. Nothing here uses
the true fetal fraction or the label.

Every input is kept near the size of 1. The raw signals are tiny (a read
share that leans 0.03 away from 1/2), and a network given tiny inputs spends
its first thousands of cases finding out that they matter at all.

Layout follows simulate.py: one row per case and one column per SNP.
"""
import numpy as np

CHANNELS = (
    "mother_het",      # 1 where the mother is heterozygous, else 0
    "hap1_lean",       # her het SNPs: how far the reads lean toward the observed haplotype 1 allele, in SDs
    "lacking_share",   # her hom SNPs: share of reads with the allele she lacks, times 10
    "log_depth",       # log(1 + depth), standardized with the training cases' mean and SD
    "hap1_freq",       # frequency, in the training people, of the observed haplotype 1 allele
    "distance_mb",     # signed distance from the target SNP, in Mb
)
F_SCALE = 10.0         # the fetal fraction (0.02 to 0.10) is multiplied by this before the network sees it


def depth_scale(sim):
    """Mean and SD of log(1 + depth) over a set of cases.

    Take this from the training cases only, and pass the same pair to
    make_features for every set. That way nothing about the validation or
    test cases leaks into the scaling.
    """
    log_depth = np.log1p(sim["depth"])
    return float(log_depth.mean()), float(log_depth.std())


def make_features(sim, q, positions, target, scale):
    """Features for every case: a float32 array of shape (n_cases, 6, S).

    sim: dict from simulate_cases (uses alt, depth, mat_gt, obs_h1).
    q: (S,) ALT frequency of each panel SNP in the training people.
    positions: (S,) panel SNP positions in bp. target: index of the target SNP.
    scale: (mean, SD) from depth_scale on the training cases.

    Channels 2 and 3 are the two signals of step 4. Channel 2 is the
    evidence for which haplotype the fetus got (step 4b). With n reads at a
    SNP where she is heterozygous, the count carrying the haplotype 1 allele
    would be n/2, give or take sqrt(n)/2, if the fetus added nothing. The
    channel is the count's distance from n/2 in those SDs: above 0 when
    reads lean toward the haplotype 1 allele. Channel 3 is the evidence for
    the fetal fraction (step 4a): reads the mother cannot have made.
    """
    alt, depth = sim["alt"].astype(float), sim["depth"].astype(float)
    mat_gt, obs_h1 = sim["mat_gt"], sim["obs_h1"]
    positions = np.asarray(positions)
    n, S = alt.shape
    covered = depth > 0                                                # a SNP can draw 0 reads
    share = np.divide(alt, depth, out=np.zeros_like(alt), where=covered)   # ALT read share
    het = mat_gt == 1
    hap1_share = np.where(obs_h1 == 1, share, 1 - share)               # share of reads with the haplotype 1 allele
    lean = (hap1_share - 0.5) * 2 * np.sqrt(depth)                     # the same, as SDs away from 1/2
    lacking = np.where(mat_gt == 0, share, 1 - share)                  # share of reads with the allele she lacks

    x = np.zeros((n, len(CHANNELS), S), np.float32)
    x[:, 0] = het
    x[:, 1] = np.where(het & covered, lean, 0.0)                       # 0 at her hom SNPs
    x[:, 2] = np.where(~het & covered, 10 * lacking, 0.0)              # 0 at her het SNPs
    x[:, 3] = (np.log1p(depth) - scale[0]) / scale[1]
    x[:, 4] = np.where(obs_h1 == 1, q, 1 - q)                          # q has one value per SNP and lines up with the columns
    x[:, 5] = (positions - positions[target]) / 1e6                    # the same row for every case
    return x
