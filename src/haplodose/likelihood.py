"""The likelihood model: fetal fraction, which maternal haplotype the fetus
got, and the probability that the fetus has two copies of a disease allele.

The model sees only what a lab would have: ALT read counts and depth at each
panel SNP, the mother's genotype, her observed haplotype 1 (the copy that
carries the disease allele at the target), and q, the ALT frequency of each
panel SNP in the training people. It never sees the true fetal fraction or
the label.

Step 4d adds the disease position, which is not on the panel: the reads
there (two_copy_prob), and matching the father's copy to reference
haplotypes that are known to carry or lack the disease allele (father_match).

Step 4e lets the answer for the mother's side flip along the chromosome, at
a crossover or at a switch error in her observed haplotype 1
(haplotype_prob_hmm, a hidden Markov model).

Layout follows simulate.py: one row per case and one column per SNP, so q
(one value per SNP) lines up with the columns on its own. (The R version
has to repeat q into a cases x SNPs matrix first.)
"""
from math import lgamma

import numpy as np

F_GRID = np.arange(0.005, 0.30001, 0.0025)      # fetal fractions tried, 0.5% to 30%
SWITCH_GRID = (0, 0.0003, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03)   # switch rates tried


def _with_error(p, err):
    """Expected read share p after sequencing error."""
    return p * (1 - err) + (1 - p) * err


def _log_binom(k, n, p):
    """Log-likelihood of k reads out of n at share p, without the binomial
    coefficient (it is the same for every hypothesis compared here)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return k * np.log(p) + (n - k) * np.log1p(-p)


def _log_mix(w, u, v):
    """log(w * e^u + (1 - w) * e^v) without underflow."""
    w = np.clip(w, 1e-12, 1 - 1e-12)
    return np.logaddexp(np.log(w) + u, np.log1p(-w) + v)


def estimate_f(alt, depth, mat_gt, q, err=0.002, f_grid=F_GRID):
    """Fetal fraction of each case, by maximum likelihood on a grid.

    Uses the SNPs where the mother is homozygous. Reads carrying the allele
    she lacks come from the father through the fetus (share f/2, if he passed
    that allele) or from sequencing error (share err, if he passed the allele
    she has). Which he passed is unknown, so each SNP is a mixture weighted by
    the lacking allele's frequency.

    alt, depth, mat_gt: (n_cases, S). q: (S,) ALT frequency. Returns (n_cases,).
    """
    hom = mat_gt != 1
    k = np.where(mat_gt == 0, alt, depth - alt)          # reads of the allele she lacks
    w = np.where(mat_gt == 0, q, 1 - q)                  # chance the father passed it
    same = _log_binom(k, depth, err)                     # he passed the allele she has
    total = np.empty((len(f_grid), alt.shape[0]))
    for j, f in enumerate(f_grid):
        other = _log_binom(k, depth, _with_error(f / 2, err))
        total[j] = np.where(hom, _log_mix(w, other, same), 0).sum(axis=1)
    return np.asarray(f_grid)[total.argmax(axis=0)]


def haplotype_prob(alt, depth, mat_gt, obs_h1, q, f, err=0.002):
    """Probability that the fetus inherited the mother's observed haplotype 1.

    Uses the SNPs where the mother is heterozygous. There, a is the allele on
    her observed haplotype 1 and b the allele on her haplotype 2. The expected
    share of reads carrying a is 1/2 + f/2 if the fetus is a/a, 1/2 if a/b,
    and 1/2 - f/2 if b/b. The father's allele is unknown, so each hypothesis
    is a mixture weighted by the frequency of a:

        fetus got haplotype 1:  q_a * L(1/2 + f/2) + (1 - q_a) * L(1/2)
        fetus got haplotype 2:  q_a * L(1/2)       + (1 - q_a) * L(1/2 - f/2)

    The log ratio is summed over SNPs and turned into a probability with a
    50:50 prior. f: one fetal fraction per case (or one for all).
    """
    het = mat_gt == 1
    k = np.where(obs_h1 == 1, alt, depth - alt)          # reads carrying a
    q_a = np.where(obs_h1 == 1, q, 1 - q)                # frequency of a
    f = np.atleast_1d(np.asarray(f, float))[:, None]     # one value per case, down the rows
    hi = _log_binom(k, depth, _with_error(0.5 + f / 2, err))     # fetus a/a
    mid = _log_binom(k, depth, 0.5)                              # fetus a/b or b/a
    lo = _log_binom(k, depth, _with_error(0.5 - f / 2, err))     # fetus b/b
    llr = np.where(het, _log_mix(q_a, hi, mid) - _log_mix(q_a, mid, lo), 0).sum(axis=1)
    return np.exp(-np.logaddexp(0, -llr))                # logistic function, overflow-safe


def call_cases(sim, q, err=0.002):
    """Estimate f, then the haplotype probability, for simulated cases.

    sim: the dict from simulate_cases (its f and y are not used).
    Returns f_hat and prob, each (n_cases,).
    """
    f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q, err)
    prob = haplotype_prob(sim["alt"], sim["depth"], sim["mat_gt"], sim["obs_h1"], q, f_hat, err)
    return f_hat, prob


def make_calls(prob, threshold=0.99):
    """1 (haplotype 1), 0 (haplotype 2), or -1 (no call) for each case."""
    return np.where(prob > threshold, 1, np.where(prob < 1 - threshold, 0, -1))


def summarize_calls(prob, y, threshold=0.99):
    """Accuracy over all cases, call rate, and how the confident calls did."""
    correct = (prob > 0.5) == (y == 1)
    called = make_calls(prob, threshold) >= 0
    return {"accuracy": correct.mean(), "call_rate": called.mean(),
            "accuracy_called": correct[called].mean() if called.any() else np.nan,
            "wrong_confident": int((called & ~correct).sum())}


# Step 4d. Two copies of the disease allele

_lgamma = np.vectorize(lgamma, otypes=[float])      # log of the gamma function, one element at a time


def _log_beta(a, b):
    """Log of the beta function (lbeta in R)."""
    return _lgamma(a) + _lgamma(b) - _lgamma(a + b)


def _log_choose(n, k):
    """Log of the number of ways to choose which k of n reads are ALT
    (lchoose in R)."""
    return _lgamma(n + 1) - _lgamma(k + 1) - _lgamma(n - k + 1)


def log_beta_binom(k, n, p, conc):
    """Log chance of k ALT reads out of n, when the expected ALT share is p
    and the position has its own skew (bias).

    This is the binomial with the beta step of simulate_reads built in.
    simulate_reads draws one skewed share from Beta(p * conc, (1 - p) * conc)
    and then the reads; this averages over every skewed share it could have
    drawn. conc means what it does there: larger is less bias, and a very
    large conc gives the plain binomial. (log of dbb() in the R version.)
    """
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    a, b = p * conc, (1 - p) * conc
    return _log_choose(n, k) + _log_beta(k + a, n - k + b) - _log_beta(a, b)   # the average over skewed shares


def beta_binom(k, n, p, conc):
    """The chance itself (dbb() in the R version)."""
    return np.exp(log_beta_binom(k, n, p, conc))


def two_copy_prob(sim, f_hat, prob, pf1, pf2=None, same_allele=True, err=0.002, dz_conc=300):
    """Probability that the fetus has two copies of the disease allele.

    sim: the dict from simulate_cases_dz.
    f_hat, prob: from call_cases. prob is the chance the fetus got the
        mother's haplotype 1, her copy with the disease allele. (The R
        version takes the two together as `out`.)
    pf1: chance the father passed a disease allele, if the fetus got
        haplotype 1 from the mother. pf2: the same chance, if it got
        haplotype 2; left as None, it equals pf1. Each is one number for all
        cases (the allele's frequency) or one per case (from father_match).
    same_allele: True if both parents carry the same disease allele (one
        disease position). False if the father's disease allele is at a
        different position, where the mother has no copy.
    dz_conc: bias at the disease position. The model is told the value used
        to simulate the reads.

    There are four possibilities per case: the fetus got haplotype 1 or 2
    from the mother, and the father passed a disease allele or not. Each has
    a weight: its chance before looking at the disease position (prob and
    pf), times the chance of the reads seen there if it were true. The answer
    is Bayes' rule: the two-copy weight (haplotype 1, and the father passed
    one) out of the total of all four. Weights are kept as logs, so deep
    coverage cannot underflow. (The R version multiplies them directly.)
    """
    f = np.asarray(f_hat, float)
    prob = np.asarray(prob, float)
    pf1 = np.asarray(pf1, float)
    pf2 = pf1 if pf2 is None else np.asarray(pf2, float)

    def share(mat_copies, fet_copies):
        """Expected read share of the disease allele at one position: the
        formula in simulate_reads, counting copies of the disease allele."""
        return _with_error((1 - f) * mat_copies / 2 + f * fet_copies / 2, err)

    with np.errstate(divide="ignore"):       # log(0) = -inf is right: that possibility is ruled out
        h1, h2 = np.log(prob), np.log1p(-prob)
        yes1, no1 = np.log(pf1), np.log1p(-pf1)
        yes2, no2 = np.log(pf2), np.log1p(-pf2)

    if same_allele:      # one disease position: the mother has 1 copy there, the fetus 0, 1, or 2
        def reads(fet_copies):
            return log_beta_binom(sim["dz_alt"], sim["dz_depth"], share(1, fet_copies), dz_conc)

        w = [h1 + yes1 + reads(2),           # haplotype 1, father passed one: 2 copies, expected share 1/2 + f/2
             h1 + no1 + reads(1),            # haplotype 1, father did not:    1 copy,   expected share 1/2
             h2 + yes2 + reads(1),           # haplotype 2, father passed one: 1 copy,   expected share 1/2
             h2 + no2 + reads(0)]            # haplotype 2, father did not:    0 copies, expected share 1/2 - f/2
        # the two middle possibilities expect the same share, so these reads cannot separate them; only prob can
    else:                # two disease positions: hers (she has 1 copy) and his (she has none)
        def hers(fet_copies):                # the fetus has a copy at her position only if it got haplotype 1
            return log_beta_binom(sim["mom_alt"], sim["mom_depth"], share(1, fet_copies), dz_conc)

        def his(fet_copies):                 # the fetus has a copy at his position only if he passed it
            return log_beta_binom(sim["dad_alt"], sim["dad_depth"], share(0, fet_copies), dz_conc)

        w = [h1 + yes1 + hers(1) + his(1),   # haplotype 1, father passed his: her share 1/2,       his share f/2
             h1 + no1 + hers(1) + his(0),    # haplotype 1, father did not:    her share 1/2,       his share near 0
             h2 + yes2 + hers(0) + his(1),   # haplotype 2, father passed his: her share 1/2 - f/2, his share f/2
             h2 + no2 + hers(0) + his(0)]    # haplotype 2, father did not:    her share 1/2 - f/2, his share near 0
    w = np.array(np.broadcast_arrays(*w))    # (4, n_cases)
    return np.exp(w[0] - np.logaddexp.reduce(w, axis=0))


def sens_at_spec(prob, affected, spec=0.98):
    """Sensitivity at a fixed specificity: the share of two-copy fetuses
    found when only 1 - spec of the other fetuses are flagged.

    prob: probability of two copies, one per case. affected: True where the
    fetus truly has two copies.
    """
    prob, affected = np.asarray(prob, float), np.asarray(affected, bool)
    threshold = np.quantile(prob[~affected], spec)       # cutoff with 98% of the other fetuses at or below it
    return float(np.mean(prob[affected] > threshold))    # share of two-copy fetuses above the cutoff


def father_match(sim, f_hat, ref_haps, ref_dz, snps, prior, k=3, err=0.002, mu=0.01):
    """Chance that the father passed a disease allele, case by case, from
    reference haplotypes. (An extension: two_copy_prob works without it.)

    At panel SNPs near the disease position, the reads hint at which alleles
    the father passed. Each reference haplotype is scored by how well it fits
    that hint, and the answer is the share of the weight on reference
    haplotypes that carry the disease allele.

    sim: the dict from simulate_cases_dz. f_hat: from call_cases.
    ref_haps: (n_ref, S) reference haplotypes on the panel, 0/1, one row per
        haplotype. (The R version has them in columns.)
    ref_dz: (n_ref,) 0/1, 1 = that reference haplotype carries the disease allele.
    snps: indices of the panel SNPs to use. (Counted from 0 here, from 1 in R.)
    prior: the disease allele's frequency.
    k: fallback strength. Adds k imaginary reference haplotypes that fit as
        well as the best real one and carry the disease allele at its
        frequency. k = 0 turns the fallback off.
    mu: chance, per SNP, that the father's copy differs from the reference
        haplotype it resembles.

    Returns (pf1, pf2), one value per case each: the chance if the fetus got
    haplotype 1 from the mother, and if it got haplotype 2. What the reads
    say about the father's alleles depends on which one she passed. These
    are pf1 and pf2 for two_copy_prob.
    """
    n_cases = sim["alt"].shape[0]
    ref = np.asarray(ref_haps)[:, snps].astype(float)        # (n_ref, SNPs used)
    ref_dz = np.asarray(ref_dz, float)
    if ref.shape[0] == 0:                                    # no reference set: all that is left is the frequency
        return np.full(n_cases, float(prior)), np.full(n_cases, float(prior))
    f = np.asarray(f_hat, float)[:, None]                    # one value per case, down the rows
    alt, depth = sim["alt"][:, snps], sim["depth"][:, snps]
    mat_gt, obs_h1 = sim["mat_gt"][:, snps], sim["obs_h1"][:, snps]
    out = []
    for from_mom in (obs_h1, mat_gt - obs_h1):               # the ALT copies (0/1) she passed, if the fetus got haplotype 1, then 2
        def reads(from_dad):                                 # log chance of the reads, if the father passed REF (0) or ALT (1)
            share = (1 - f) * mat_gt / 2 + f * (from_mom + from_dad) / 2
            return _log_binom(alt, depth, _with_error(share, err))

        r0, r1 = reads(0), reads(1)
        l0 = _log_mix(1 - mu, r0, r1)                        # the same, if the reference haplotype he resembles has REF here
        l1 = _log_mix(1 - mu, r1, r0)                        # and if it has ALT here
        fit = (l1 - l0) @ ref.T                              # (n_cases, n_ref): how well each one fits the reads, log scale
        w = np.exp(fit - fit.max(axis=1, keepdims=True))     # weights: the best fit gets 1, poor fits near 0
        out.append((w @ ref_dz + k * prior) / (w.sum(axis=1) + k))   # share of the weight on carriers, with the fallback
    return out[0], out[1]


# Step 4e. An HMM for the mother's side

def _state_likelihoods(alt, depth, mat_gt, obs_h1, q, f, err, conc):
    """Chance of the reads at each SNP in each of the two hidden states.

    State 1: the fetus got, from the mother, the allele on her observed
    haplotype 1 (a). State 2: it got her other allele (b). These are the two
    mixtures of haplotype_prob (step 4b). With a finite conc the reads follow
    the beta-binomial, which lets each SNP have its own skew (bias);
    conc = np.inf gives the binomial of step 4b.

    Returns e1 and e2, each (n_cases, S), divided at every SNP by the larger
    of the two so that neither can shrink to 0, and `base`, (n_cases,), the
    log of what was divided out. Her homozygous SNPs say nothing about the
    state, so both are 1 there.
    """
    het = mat_gt == 1
    k = np.where(obs_h1 == 1, alt, depth - alt)          # reads carrying a
    q_a = np.where(obs_h1 == 1, q, 1 - q)                # frequency of a
    f = np.atleast_1d(np.asarray(f, float))[:, None]     # one value per case, down the rows
    if np.isfinite(conc):
        def reads(p):                                    # with bias: beta-binomial
            return log_beta_binom(k, depth, p, conc)
    else:
        choose = _log_choose(np.asarray(depth, float), np.asarray(k, float))

        def reads(p):                                    # without bias: binomial, as in step 4b
            return _log_binom(k, depth, p) + choose
    hi = reads(_with_error(0.5 + f / 2, err))            # fetus a/a
    mid = reads(0.5)                                     # fetus a/b or b/a
    lo = reads(_with_error(0.5 - f / 2, err))            # fetus b/b
    l1 = np.where(het, _log_mix(q_a, hi, mid), 0.0)      # state 1: the father passed a, or passed b
    l2 = np.where(het, _log_mix(q_a, mid, lo), 0.0)      # state 2
    top = np.maximum(l1, l2)
    return np.exp(l1 - top), np.exp(l2 - top), top.sum(axis=1)


def _flip_chance(mat_gt, positions, switch_rate, crossover_per_mb):
    """(n_cases, S): chance that the state flips between each SNP and the one
    before it. Column 0 is not used.

    A flip is a crossover in the gap before the SNP, or a switch error at the
    SNP (possible only where the mother is heterozygous), but not both: two
    flips cancel.
    """
    pos_mb = np.asarray(positions) / 1e6
    cross = np.concatenate([[0.0], crossover_per_mb * np.diff(pos_mb)])   # one value per SNP
    sw = switch_rate * (mat_gt == 1)                                      # one value per case and SNP
    return sw * (1 - cross) + cross * (1 - sw)


def _forward_backward(e1, e2, base, flip, target):
    """State 1's probability at the target SNP, and the log chance of all of
    each case's reads.

    The forward pass runs left to right: a1 is the chance of state 1 at the
    current SNP given the reads so far, rescaled at every SNP to sum to 1
    with a2. The backward pass runs right to left down to the target: b1 is
    the chance of the reads to the right of the target if the state there is
    1 (rescaled). The two are combined at the target.
    """
    n, S = e1.shape
    p1, p2 = 0.5 * e1[:, 0], 0.5 * e2[:, 0]              # SNP 0: the two states are equally likely before any reads
    z = p1 + p2
    a1, a2, loglik = p1 / z, p2 / z, base + np.log(z)
    at_target = (a1, a2)
    for j in range(1, S):
        fl = flip[:, j]
        p1 = (a1 * (1 - fl) + a2 * fl) * e1[:, j]        # stayed in state 1, or flipped into it; then the reads at SNP j
        p2 = (a2 * (1 - fl) + a1 * fl) * e2[:, j]        # the same for state 2
        z = p1 + p2
        a1, a2, loglik = p1 / z, p2 / z, loglik + np.log(z)
        if j == target:
            at_target = (a1, a2)
    b1, b2 = np.ones(n), np.ones(n)
    for j in range(S - 1, target, -1):                   # SNPs right of the target, from the far end inward
        fl = flip[:, j]
        n1 = (1 - fl) * e1[:, j] * b1 + fl * e2[:, j] * b2       # from state 1 at SNP j - 1: stay in 1, or flip to 2
        n2 = fl * e1[:, j] * b1 + (1 - fl) * e2[:, j] * b2       # from state 2 at SNP j - 1: flip to 1, or stay in 2
        z = n1 + n2
        b1, b2 = n1 / z, n2 / z
    a1, a2 = at_target
    return a1 * b1 / (a1 * b1 + a2 * b2), loglik


def haplotype_prob_hmm(alt, depth, mat_gt, obs_h1, q, f, positions, target, switch_rate,
                       crossover_per_mb=0.01, err=0.002, conc=300):
    """Probability that the fetus got the mother's observed haplotype 1 at
    the target SNP, when the answer is allowed to flip along the chromosome.

    haplotype_prob (step 4b) assumes one answer for the whole region. Here
    each panel SNP has a hidden state (the fetus got the allele on her
    observed haplotype 1 there, or her other allele), and the state can flip
    between neighboring SNPs for two reasons:
      a crossover     the mother passed a recombined chromosome; its chance
                      is crossover_per_mb times the gap in Mb
      a switch error  her observed haplotype 1 jumps to her other copy by
                      mistake; its chance is switch_rate at each SNP where
                      she is heterozygous
    With both set to 0 and conc = np.inf this returns what haplotype_prob
    returns.

    positions: (S,) panel SNP positions in bp. target: index of the target
    SNP. conc: bias at panel SNPs, as in simulate_reads; np.inf for none.
    Returns prob and loglik, each (n_cases,). loglik is the log chance of all
    of a case's reads, which estimate_switch_rate compares across rates.
    (call_cases_hmm() in the R version, which returns them in a list.)
    """
    e1, e2, base = _state_likelihoods(alt, depth, mat_gt, obs_h1, q, f, err, conc)
    flip = _flip_chance(mat_gt, positions, switch_rate, crossover_per_mb)
    return _forward_backward(e1, e2, base, flip, target)


def estimate_switch_rate(alt, depth, mat_gt, obs_h1, q, f, positions, target, grid=SWITCH_GRID,
                         crossover_per_mb=0.01, err=0.002, conc=300):
    """The switch rate under which the reads of all the cases together are
    most likely, out of the rates in `grid`. Uses no labels.

    The rate is one number for a whole batch of cases: a single case has too
    few flips to estimate it. (est_switch_rate() in the R version.)
    """
    e1, e2, base = _state_likelihoods(alt, depth, mat_gt, obs_h1, q, f, err, conc)   # the same at every rate
    total = [_forward_backward(e1, e2, base, _flip_chance(mat_gt, positions, s, crossover_per_mb),
                               target)[1].sum() for s in grid]
    return float(grid[int(np.argmax(total))])


def call_cases_hmm(sim, q, positions, target, switch_rate=None, crossover_per_mb=0.01,
                   err=0.002, conc=300):
    """Estimate f, then the haplotype probability with the HMM.

    sim: the dict from simulate_cases or simulate_cases_dz (its f and y are
    not used). switch_rate: left as None, it is estimated from these cases'
    reads. Returns f_hat and prob, each (n_cases,), and the switch rate used.
    f_hat and prob go into two_copy_prob in place of call_cases' pair.
    """
    f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q, err)
    args = (sim["alt"], sim["depth"], sim["mat_gt"], sim["obs_h1"], q, f_hat, positions, target)
    if switch_rate is None:
        switch_rate = estimate_switch_rate(*args, crossover_per_mb=crossover_per_mb, err=err, conc=conc)
    prob, _ = haplotype_prob_hmm(*args, switch_rate, crossover_per_mb, err, conc)
    return f_hat, prob, switch_rate


if __name__ == "__main__":
    from haplodose.data import load_haplotypes
    from haplodose.simulate import (STAND_IN, allele_at, load_panel, simulate_cases,
                                    simulate_cases_dz)

    prefix = "data/hbb"
    rng = np.random.default_rng(42)
    all_positions, _, all_haps = load_haplotypes(prefix)   # every SNP in the region
    columns, positions, target, sets = load_panel(prefix)
    haps = all_haps[:, columns]                            # panel SNPs only
    tr = sets["train"]
    train_rows = np.r_[2 * tr, 2 * tr + 1]               # both haplotypes of each training person
    q = haps[train_rows].mean(axis=0)                    # ALT frequency from training people only

    def run(n=2000, **kwargs):                           # cases come from validation people
        sim = simulate_cases(haps, sets["val"], n, rng, positions=positions, target=target, **kwargs)
        f_hat, prob = call_cases(sim, q)
        return sim, f_hat, summarize_calls(prob, sim["y"])

    def row(label, s):
        print(f"{label:>18}  accuracy {s['accuracy']:.3f}  call rate {s['call_rate']:.3f}  "
              f"accuracy among calls {s['accuracy_called']:.4f}  confident and wrong {s['wrong_confident']}")

    sim, f_hat, s = run()
    gap = f_hat - sim["f"]
    print(f"fetal fraction (true 2% to 10%): mean error {gap.mean():+.4f}, mean absolute error "
          f"{np.abs(gap).mean():.4f}, within 0.01 of the truth {np.mean(np.abs(gap) < 0.01):.2f}")
    row("f 2% to 10%", s)
    for f in (0.02, 0.05, 0.08):
        row(f"f = {f:.0%}", run(f_range=(f, f))[2])
    print("switch errors (f 2% to 10%):")
    for rate in (0, 0.001, 0.003, 0.01):
        row(f"switch rate {rate}", run(switch_rate=rate)[2])

    # Step 4e: the same four switch rates, step 4b against the HMM (its switch rate estimated from the reads)
    print("step 4b against the HMM:")
    for rate in (0, 0.001, 0.003, 0.01):
        sim = simulate_cases(haps, sets["val"], 2000, rng, positions=positions, target=target, switch_rate=rate)
        _, prob = call_cases(sim, q)
        _, prob_hmm, used = call_cases_hmm(sim, q, positions, target)
        row(f"switch rate {rate}", summarize_calls(prob, sim["y"]))
        row(f"HMM (rate {used})", summarize_calls(prob_hmm, sim["y"]))

    # Step 4d: two copies of a disease allele. The stand-in SNP plays the disease allele.
    dz = allele_at(all_haps, all_positions)              # 0/1 on every haplotype
    prior = dz[train_rows].mean()                        # the father's chance before any reads: its frequency
    near = np.flatnonzero(np.abs(positions - STAND_IN) <= 100_000)   # panel SNPs within 100 kb of it
    print(f"two-copy fetuses found at 98% specificity (stand-in frequency {prior:.4f}; "
          f"matching uses {len(near)} panel SNPs and {len(train_rows)} reference haplotypes):")
    print("   reads  bias SD   same allele: dosage, with matching   different alleles: dosage, with matching")
    for dz_depth, dz_conc in ((60, 300), (2000, 300), (2000, 5000), (5000, 20000)):
        sim = simulate_cases_dz(haps, dz, sets["val"], 5000, rng, positions=positions, target=target,
                                dz_depth=dz_depth, dz_conc=dz_conc)   # panel SNPs keep 60 reads and conc 300
        f_hat, prob = call_cases(sim, q)
        affected = sim["copies"] == 2
        pf1, pf2 = father_match(sim, f_hat, haps[train_rows], dz[train_rows], near, prior)
        found = [sens_at_spec(two_copy_prob(sim, f_hat, prob, a, b, same_allele=same, dz_conc=dz_conc), affected)
                 for same in (True, False) for a, b in ((prior, prior), (pf1, pf2))]
        print(f"  {dz_depth:>6}    {np.sqrt(0.25 / (dz_conc + 1)):.3f}   "
              f"{found[0]:>19.3f}  {found[1]:>13.3f}   {found[2]:>25.3f}  {found[3]:>13.3f}")
