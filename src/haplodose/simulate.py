"""Simulate pregnancies on the SNP panel, with the right answer attached.

For each case: two parents from one set of people, the fetus's inheritance
(with maternal crossovers), the mother's phase as a lab would estimate it
(with switch errors), a fetal fraction, and cell-free DNA read counts.
simulate_cases_dz adds a disease allele: the mother carries one copy, and
the reads at the disease position are simulated as well.

Layout follows data.py: haps has one row per haplotype (person i in rows 2i
and 2i + 1) and one column per SNP, and indices count from 0. (The R
version keeps the .hap file's layout, SNPs in rows, and counts from 1.)
"""
import numpy as np
import pandas as pd

# chr11 position (GRCh38) of the stand-in for a disease allele: a real SNP
# inside HBB that is not on the panel. Its ALT allele plays the disease allele.
STAND_IN = 5_226_496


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


def one_case(mh, fh, pos_mb, target, rng, switch_rate=0.0, crossover_per_mb=0.01,
             return_pat=False, anchor=False):
    """Inheritance, observed phase, and label for one pregnancy.

    mh, fh: (2, S) arrays of 0/1, the mother's and father's haplotypes.
    pos_mb: SNP positions in Mb. target: index of the target SNP.
    Returns mat_gt, fet_gt, obs_h1, y. fet_gt is used only to make reads.
    With return_pat=True it also returns pat: which of his two haplotypes,
    0 or 1, the father passed (1 or 2 in the R version).

    anchor: where the observed haplotype 1 is known to be right. By default
    that is the first SNP, and switch errors pile up from there, so at the
    target it may follow either of her true haplotypes. With anchor=True it
    is the target: observed haplotype 1 follows mh[0] there, and switch
    errors pile up in both directions away from it. That is the case when
    the lab has phased a disease allele at the target with its neighbors.
    (Not in the R version.)
    """
    S = mh.shape[1]
    snps = np.arange(S)
    start = rng.integers(2)                                            # mother's starting haplotype, 0 or 1
    cross = np.concatenate([[False], rng.random(S - 1) < crossover_per_mb * np.diff(pos_mb)])
    src = (start + np.cumsum(cross)) % 2                               # her haplotype passed at each SNP
    pat = int(rng.integers(2))                                         # which of his copies the father passed
    fet_gt = mh[src, snps] + fh[pat]                                   # true fetal genotype
    het = mh[0] != mh[1]
    sw = het & (rng.random(S) < switch_rate)                           # switch errors at her het sites
    flips = np.cumsum(sw)                                              # switch errors so far, left to right
    if anchor:
        flips = flips - flips[target]                                  # count them from the target instead
    follows = flips % 2                                                # true haplotype observed h1 follows
    obs_h1 = mh[follows, snps]
    y = int(src[target] == follows[target])
    out = (mh[0] + mh[1], fet_gt, obs_h1, y)
    return out + (pat,) if return_pat else out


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
      mom, dad  (n_cases,)  person index of each parent (for resampling by mother)
    """
    S = haps.shape[1]
    pos_mb = np.asarray(positions) / 1e6
    out = {"mat_gt": np.zeros((n_cases, S), np.int8), "obs_h1": np.zeros((n_cases, S), np.int8),
           "depth": np.zeros((n_cases, S), np.int32), "alt": np.zeros((n_cases, S), np.int32),
           "f": np.zeros(n_cases), "y": np.zeros(n_cases, np.int8),
           "mom": np.zeros(n_cases, np.int64), "dad": np.zeros(n_cases, np.int64)}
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
        out["mom"][i], out["dad"][i] = mom, dad
    return out


def simulate_cases_dz(haps, dz, people, n_cases, rng, *, positions, target,
                      f_range=(0.02, 0.10), depth=60, err=0.002, conc=300,
                      dz_depth=None, dz_conc=None, crossover_per_mb=0.01, switch_rate=0.0):
    """Simulate n_cases pregnancies in which the mother carries a disease allele.

    haps: (2N, S) panel haplotypes. dz: (2N,) 0/1 for the same haplotypes in
    the same order, 1 = carries the disease allele. people: person indices of
    one set. (The R version is handed that set's haplotypes already cut out;
    here haps and dz stay whole and `people` picks the set, as in
    simulate_cases.)

    The mother is a person with exactly one copy, and the father is anyone
    else in the set. Her copy with the disease allele is made haplotype 1, so
    y = 1 means the fetus got her disease allele. By default her phase is
    taken as known. With switch_rate above 0, her observed haplotype 1 has
    switch errors, but it is still right at the target (one_case's anchor):
    the lab phased the disease allele with its neighbors. (The R version has
    no switch errors here.)

    The disease position is not on the panel. Its reads are simulated for two
    situations in the same families:
      same allele        both parents' disease alleles sit at one position,
                         where the mother has one copy (dz_depth, dz_alt)
      different alleles  hers sits at one position, where the father adds
                         nothing (mom_depth, mom_alt), and his at another,
                         where she has no copy (dad_depth, dad_alt)
    dz_depth, dz_conc: mean depth and bias at the disease position. Left as
    None, they equal the panel's depth and conc.

    Returns the dict from simulate_cases plus, one value per case:
      pat_dz     1 if the father passed a disease allele
      copies     the fetus's copies of the disease allele, 0/1/2 (y + pat_dz)
      dz_depth   reads at the disease position (same allele)
      dz_alt     of those, reads carrying the disease allele
      mom_depth, mom_alt, dad_depth, dad_alt   the same at her position and
                 at his (different alleles)
    """
    dz, people = np.asarray(dz), np.asarray(people)
    dz_depth = depth if dz_depth is None else dz_depth
    dz_conc = conc if dz_conc is None else dz_conc
    S = haps.shape[1]
    pos_mb = np.asarray(positions) / 1e6
    carriers = people[dz[2 * people] + dz[2 * people + 1] == 1]        # one copy: can be the mother
    if len(carriers) == 0:
        raise ValueError("no one in this set has exactly one copy of the disease allele")
    out = {"mat_gt": np.zeros((n_cases, S), np.int8), "obs_h1": np.zeros((n_cases, S), np.int8),
           "depth": np.zeros((n_cases, S), np.int32), "alt": np.zeros((n_cases, S), np.int32),
           "f": np.zeros(n_cases), "y": np.zeros(n_cases, np.int8),
           "pat_dz": np.zeros(n_cases, np.int8), "copies": np.zeros(n_cases, np.int8),
           "mom": np.zeros(n_cases, np.int64), "dad": np.zeros(n_cases, np.int64)}
    for name in ("dz_depth", "dz_alt", "mom_depth", "mom_alt", "dad_depth", "dad_alt"):
        out[name] = np.zeros(n_cases, np.int32)

    def reads_at(f, mat_copies, fet_copies):
        """Depth and reads carrying the disease allele at one position.
        simulate_reads works on arrays, so the one position goes in as an
        array of length 1."""
        d, k = simulate_reads(f, np.array([mat_copies]), np.array([fet_copies]), rng,
                              dz_depth, err, dz_conc)
        return d[0], k[0]

    for i in range(n_cases):
        mom = rng.choice(carriers)                                     # 1. mother: a carrier
        dad = rng.choice(people[people != mom])                        #    father: anyone else
        m_rows = [2 * mom, 2 * mom + 1]
        if dz[m_rows[0]] == 0:
            m_rows = m_rows[::-1]                                      #    her disease copy becomes haplotype 1
        f_rows = [2 * dad, 2 * dad + 1]
        mat_gt, fet_gt, obs_h1, y, pat = one_case(
            haps[m_rows], haps[f_rows], pos_mb, target, rng,
            switch_rate=switch_rate, crossover_per_mb=crossover_per_mb, return_pat=True,
            anchor=True)                                               # 2. inheritance
        f = rng.uniform(*f_range)                                      # 3. fetal fraction
        d, alt = simulate_reads(f, mat_gt, fet_gt, rng, depth, err, conc)     # 4. reads at panel SNPs
        pat_dz = int(dz[f_rows[pat]])                                  # 5. did the father pass a disease allele?
        copies = y + pat_dz                                            #    fetal copies: 0, 1, or 2
        # 6. same allele in both parents: one disease position, where the mother has one copy
        same = reads_at(f, 1, copies)
        # 7. different alleles: her disease position (he adds nothing there), and his (she has no copy there)
        hers = reads_at(f, 1, y)
        his = reads_at(f, 0, pat_dz)
        out["mat_gt"][i], out["obs_h1"][i] = mat_gt, obs_h1            # 8. store row i
        out["depth"][i], out["alt"][i] = d, alt
        out["f"][i], out["y"][i] = f, y
        out["pat_dz"][i], out["copies"][i] = pat_dz, copies
        out["mom"][i], out["dad"][i] = mom, dad
        out["dz_depth"][i], out["dz_alt"][i] = same
        out["mom_depth"][i], out["mom_alt"][i] = hers
        out["dad_depth"][i], out["dad_alt"][i] = his
    return out


def simulate_mixture(haps, people, n_cases, rng, *, positions, target,
                     switch_rates=(0.0, 0.001, 0.003), **kwargs):
    """Cases at several switch rates, mixed together in random order.

    Each case's switch rate is drawn from switch_rates with equal chance, so
    a model trained on the result sees clean and faulty phase alike. Other
    keywords go on to simulate_cases. Returns its dict plus switch_rate, one
    value per case.
    """
    which = rng.integers(len(switch_rates), size=n_cases)             # which rate each case gets
    parts = []
    for r, rate in enumerate(switch_rates):
        n = int((which == r).sum())
        part = simulate_cases(haps, people, n, rng, positions=positions, target=target,
                              switch_rate=rate, **kwargs)
        part["switch_rate"] = np.full(n, float(rate))
        parts.append(part)
    order = rng.permutation(n_cases)                                  # shuffle the rates together
    return {name: np.concatenate([p[name] for p in parts])[order] for name in parts[0]}


def allele_at(haps, positions, position=STAND_IN):
    """0/1 for every haplotype at the SNP at `position`.

    haps and positions are the full arrays from load_haplotypes, before they
    are cut down to the panel: the stand-in is not a panel SNP. (In R:
    haps_full[which(legend$position == 5226496), ].)
    """
    col = np.flatnonzero(np.asarray(positions) == position)
    if len(col) != 1:
        raise ValueError(f"expected one SNP at position {position}, found {len(col)}")
    return haps[:, col[0]]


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
    all_positions, _, all_haps = load_haplotypes(prefix)             # every SNP in the region
    columns, positions, target, sets = load_panel(prefix)
    haps = all_haps[:, columns]                                      # panel SNPs only
    sim = simulate_cases(haps, sets["train"], 2000, rng, positions=positions, target=target)
    print("shapes:", {k: v.shape for k, v in sim.items()})
    print(f"share of labels equal to 1: {sim['y'].mean():.3f}; mean fetal fraction {sim['f'].mean():.3f}")
    share = sim["alt"] / sim["depth"]       # share of reads carrying ALT, per case and SNP
    print("mean share of reads carrying ALT, by the mother's genotype at the site: "
          f"het {share[sim['mat_gt'] == 1].mean():.3f}, hom REF {share[sim['mat_gt'] == 0].mean():.4f}, "
          f"hom ALT {share[sim['mat_gt'] == 2].mean():.3f}")
    print(f"sites by the mother's genotype: het {np.mean(sim['mat_gt'] == 1):.2f}, "
          f"hom REF {np.mean(sim['mat_gt'] == 0):.2f}, hom ALT {np.mean(sim['mat_gt'] == 2):.2f}")

    # Step 4d: cases in which the mother carries the stand-in for a disease allele
    dz = allele_at(all_haps, all_positions)                          # 0/1 on every haplotype
    tr = sets["train"]
    print(f"stand-in allele at chr11:{STAND_IN:,}: frequency in training people "
          f"{dz[np.r_[2 * tr, 2 * tr + 1]].mean():.4f}")
    sim = simulate_cases_dz(haps, dz, sets["val"], 5000, rng, positions=positions, target=target)
    by_copies = [np.mean(sim["copies"] == c) for c in (0, 1, 2)]
    print("fetal copies 0/1/2: " + " / ".join(f"{x:.3f}" for x in by_copies)
          + f"; father passed a disease allele: {sim['pat_dz'].mean():.3f}")
    share = sim["dz_alt"] / sim["dz_depth"]
    print("same allele, share of reads carrying it, by fetal copies 0/1/2: "
          + " / ".join(f"{share[sim['copies'] == c].mean():.3f}" for c in (0, 1, 2)))
    share = sim["dad_alt"] / sim["dad_depth"]
    print("different alleles, share at the father's position, not passed / passed: "
          + " / ".join(f"{share[sim['pat_dz'] == c].mean():.4f}" for c in (0, 1)))
