"""Simulate pregnancies on the SNP panel, with the right answer attached.

For each case: two parents from one set of people, the fetus's inheritance
(with maternal crossovers), the mother's phase as a lab would estimate it
(with switch errors), a fetal fraction, and cell-free DNA read counts.

Layout follows data.py: haps has one row per haplotype (person i in rows 2i
and 2i + 1) and one column per SNP, and indices count from 0. (The R
version keeps the .hap file's layout, SNPs in rows, and counts from 1.)
"""
import numpy as np
import pandas as pd


def simulate_reads(f, mat_gt, fet_gt, rng, depth=60, err=0.002, conc=300):
    """Read depth and ALT read counts at each SNP for one case.

    f is the fetal fraction; mat_gt and fet_gt are ALT copies (0, 1, 2),
    one value per SNP.
    """
    p = (1 - f) * mat_gt / 2 + f * fet_gt / 2      # expected ALT read share
    p = p * (1 - err) + (1 - p) * err              # sequencing error
    p_site = p.astype(float)                       # this site's share, with capture bias
    ok = (p > 0) & (p < 1)                         # NumPy's beta needs both shapes above 0
    p_site[ok] = rng.beta(p[ok] * conc, (1 - p[ok]) * conc)   # (R's rbeta returns 0 or 1 there)
    d = rng.poisson(depth, size=p.shape)           # reads per SNP
    return d, rng.binomial(d, p_site)              # depth, ALT reads


def one_case(mh, fh, pos_mb, target, rng, switch_rate=0.0, crossover_per_mb=0.01):
    """Inheritance, observed phase, and label for one pregnancy.

    mh, fh: (2, S) arrays of 0/1, the mother's and father's haplotypes.
    pos_mb: SNP positions in Mb. target: index of the target SNP.
    Returns mat_gt, fet_gt, obs_h1, y. fet_gt is used only to make reads.
    """
    S = mh.shape[1]
    snps = np.arange(S)
    start = rng.integers(2)                                            # mother's starting haplotype, 0 or 1
    cross = np.concatenate([[False], rng.random(S - 1) < crossover_per_mb * np.diff(pos_mb)])
    src = (start + np.cumsum(cross)) % 2                               # her haplotype passed at each SNP
    fet_gt = mh[src, snps] + fh[rng.integers(2)]                       # true fetal genotype
    het = mh[0] != mh[1]
    sw = het & (rng.random(S) < switch_rate)                           # switch errors at her het sites
    follows = np.cumsum(sw) % 2                                        # true haplotype observed h1 follows
    obs_h1 = mh[follows, snps]
    y = int(src[target] == follows[target])
    return mh[0] + mh[1], fet_gt, obs_h1, y


def simulate_cases(haps, people, n_cases, rng, *, positions, target,
                   f_range=(0.02, 0.10), depth=60, err=0.002, conc=300,
                   switch_rate=0.0, crossover_per_mb=0.01):
    """Simulate n_cases pregnancies from the people in `people`.

    haps: (2N, S) panel haplotypes. people: person indices of one set.
    positions: panel SNP positions in bp. target: panel index of the target.

    Returns a dict of arrays, one row per case:
      mat_gt  (n_cases, S)  mother's genotype, 0/1/2 ALT copies
      obs_h1  (n_cases, S)  allele on her observed haplotype 1
      depth   (n_cases, S)  reads per SNP
      alt     (n_cases, S)  ALT reads per SNP
      f       (n_cases,)    fetal fraction
      y       (n_cases,)    1 if the fetus inherited observed haplotype 1 at the target
    """
    S = haps.shape[1]
    pos_mb = np.asarray(positions) / 1e6
    out = {"mat_gt": np.zeros((n_cases, S), np.int8), "obs_h1": np.zeros((n_cases, S), np.int8),
           "depth": np.zeros((n_cases, S), np.int32), "alt": np.zeros((n_cases, S), np.int32),
           "f": np.zeros(n_cases), "y": np.zeros(n_cases, np.int8)}
    for i in range(n_cases):
        mom, dad = rng.choice(people, size=2, replace=False)           # 1. parents
        mh, fh = haps[[2 * mom, 2 * mom + 1]], haps[[2 * dad, 2 * dad + 1]]
        mat_gt, fet_gt, obs_h1, y = one_case(mh, fh, pos_mb, target, rng,
                                             switch_rate, crossover_per_mb)   # 2. inheritance, phase, label
        f = rng.uniform(*f_range)                                      # 3. fetal fraction
        d, alt = simulate_reads(f, mat_gt, fet_gt, rng, depth, err, conc)     # 4. reads
        out["mat_gt"][i], out["obs_h1"][i] = mat_gt, obs_h1            # 5. store row i
        out["depth"][i], out["alt"][i] = d, alt
        out["f"][i], out["y"][i] = f, y
    return out


def load_panel(prefix):
    """Panel columns, panel positions, the target's index within the panel,
    and person indices of each set, from the files data.py writes."""
    panel = pd.read_csv(f"{prefix}.panel.tsv", sep="\t")
    split = pd.read_csv(f"{prefix}.split.tsv", sep="\t")             # same order as the haplotypes
    sets = {name: np.flatnonzero(split["set"] == name) for name in split["set"].unique()}
    return (panel["column"].to_numpy(), panel["position"].to_numpy(),
            int(np.flatnonzero(panel["target"])[0]), sets)


if __name__ == "__main__":
    from haplodose.data import load_haplotypes

    prefix = "data/hbb"
    rng = np.random.default_rng(42)
    _, _, haps = load_haplotypes(prefix)
    columns, positions, target, sets = load_panel(prefix)
    haps = haps[:, columns]
    sim = simulate_cases(haps, sets["train"], 2000, rng, positions=positions, target=target)
    print("shapes:", {k: v.shape for k, v in sim.items()})
    print(f"share of labels equal to 1: {sim['y'].mean():.3f}; mean fetal fraction {sim['f'].mean():.3f}")
    share = sim["alt"] / sim["depth"]       # share of reads carrying ALT, per case and SNP
    print("mean share of reads carrying ALT, by the mother's genotype at the site: "
          f"het {share[sim['mat_gt'] == 1].mean():.3f}, hom REF {share[sim['mat_gt'] == 0].mean():.4f}, "
          f"hom ALT {share[sim['mat_gt'] == 2].mean():.3f}")
    print(f"sites by the mother's genotype: het {np.mean(sim['mat_gt'] == 1):.2f}, "
          f"hom REF {np.mean(sim['mat_gt'] == 0):.2f}, hom ALT {np.mean(sim['mat_gt'] == 2):.2f}")
