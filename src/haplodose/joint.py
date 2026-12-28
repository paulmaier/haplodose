"""Both parents at once (step 4f).

Steps 4b and 4e answer the mother's side and treat the father's allele at
each SNP as an independent draw by frequency. father_match (step 4d) answers
the father's side inside a fixed window, with one reference haplotype for
the whole window. This module replaces both with one hidden Markov model
that follows the two inherited chromosomes together along the region.

Two things are hidden at every panel SNP:
  the mother's state   1 if the fetus got the allele on her observed
                       haplotype 1 there, 2 if it got her other allele
                       (the states of the step 4e HMM)
  the father's state   which reference haplotype his passed copy resembles
                       there (one of K)

Each can change between neighboring SNPs. The mother's state flips at a
crossover or at a switch error, as in step 4e. The father's state jumps to
another reference haplotype, picked at random, with a chance that grows with
the distance between the SNPs (jump_per_mb): his copy is a mosaic of
reference haplotypes, because of the recombination that separates him from
the people in the reference set. Within a stretch his copy can still differ
from the haplotype it resembles, with chance mu per SNP.

Given both states, the expected ALT read share at a SNP is the simulator's
formula, so the chance of the reads is known. A forward pass and a backward
pass then give, at the target SNP, the probability of every pair of states.
From that come the three numbers two_copy_prob needs: the chance that the
fetus got the mother's haplotype 1, and the chance that the father passed a
disease allele in each of those two cases.

With K reference haplotypes there are 2 * K pairs of states at each SNP.
The arithmetic runs in PyTorch, on the Mac's GPU when there is one.

The father's side is only as good as the reference set. The model always
finds a best-fitting reference haplotype, and gives it full weight however
poor the fit. The last four functions check the fit, family by family:
reference_gain measures how much the reference haplotypes help explain a
family's reads, typical_gain says what that number is for families the
reference set fits, trust turns the comparison into a weight from 0 to 1,
and toward_frequency moves the father's chance back toward the disease
allele's frequency by that weight.
"""
import numpy as np
import torch

from haplodose.likelihood import (_flip_chance, _log_binom, _log_choose, _with_error,
                                  log_beta_binom)

JUMP_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)          # jumps per Mb tried by estimate_jump_rate
# Two settings chosen on validation people. MU: the reads were about equally likely for any value from
# 0.0003 to 0.003, and clearly less likely at 0.01. K_FALLBACK: 0.3 cost about a point with the full
# reference set and gained about three with only 49 reference haplotypes (it is 3 in father_match, where
# far more reference haplotypes share the weight).
MU = 0.003                                               # chance, per SNP, that his copy differs from the haplotype it resembles
K_FALLBACK = 0.3                                         # fallback strength; see joint_prob
# Chosen on validation people as well. With a reference set of European training people only, 0.5 took the
# squared error of the father's chance for African families from 0.104 to 0.071 (the allele's frequency
# alone: 0.047), and cost families the reference set fits about one point of two-copy fetuses found.
FULL_TRUST = 0.5                                         # see trust


def _pick_device(device=None):
    """Where to do the arithmetic, and how many digits to keep: the Mac's
    GPU works in single precision, the CPU in double."""
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)
    return device, (torch.float32 if device.type == "mps" else torch.float64)


def _read_likelihoods(alt, depth, mat_gt, obs_h1, f, err, conc):
    """Chance of the reads at each SNP for each mother's state and father's allele.

    Returns e, shape (n_cases, 2, 2, S): e[:, m, a] is for mother's state m
    (0 = the fetus got the allele on her observed haplotype 1, 1 = her other
    allele) and father's allele a (0 = REF, 1 = ALT). Each SNP's four values
    are divided by the largest of them, so none can shrink to 0, and `base`,
    (n_cases,), is the log of what was divided out.
    """
    f = np.atleast_1d(np.asarray(f, float))[:, None]             # one value per case, down the rows
    if np.isfinite(conc):
        def reads(p):                                            # with bias: beta-binomial
            return log_beta_binom(alt, depth, p, conc)
    else:
        choose = _log_choose(np.asarray(depth, float), np.asarray(alt, float))

        def reads(p):                                            # without bias: binomial
            return _log_binom(alt, depth, p) + choose
    logs = np.empty((alt.shape[0], 2, 2, alt.shape[1]))
    for m, from_mom in enumerate((obs_h1, mat_gt - obs_h1)):     # the ALT copies (0/1) she passed, in each state
        for a in (0, 1):                                         # the ALT copies he passed
            share = (1 - f) * mat_gt / 2 + f * (from_mom + a) / 2    # the formula in simulate_reads
            logs[:, m, a] = reads(_with_error(share, err))
    top = logs.max(axis=(1, 2))                                  # (n_cases, S)
    return np.exp(logs - top[:, None, None, :]), top.sum(axis=1)


def _forward_backward(e, flip, ref, jump, target, mu, backward=True):
    """The two passes for one batch of cases.

    e: (n, 2, 2, S) from _read_likelihoods. flip: (n, S) chance that the
    mother's state flips between each SNP and the one before it. ref: (K, S)
    reference haplotypes, 0/1. jump: (S,) chance that the father's state
    jumps between each SNP and the one before it. All tensors.

    Returns gamma, (n, 2, K): the probability of each pair of states at the
    target SNP given all the reads (None if backward=False), and loglik,
    (n,): the log chance of each case's reads, without `base`.
    """
    n, K = e.shape[0], ref.shape[0]
    S = ref.shape[1]
    # his copy carries the reference haplotype's allele with chance 1 - mu, and the other allele with chance mu
    g0 = (1 - mu) * e[:, :, 0] + mu * e[:, :, 1]                 # (n, 2, S): the haplotype he resembles has REF here
    g1 = (1 - mu) * e[:, :, 1] + mu * e[:, :, 0]                 # (n, 2, S): it has ALT here
    step = g1 - g0

    def emit(j):                                                 # (n, 2, K): chance of the reads at SNP j in every pair of states
        return g0[:, :, j, None] + step[:, :, j, None] * ref[None, None, :, j]

    a = emit(0) * (0.5 / K)                                      # SNP 0: every pair of states equally likely before any reads
    z = a.sum(dim=(1, 2), keepdim=True)
    a, loglik = a / z, torch.log(z[:, 0, 0])
    at_target = a
    for j in range(1, S):
        a = (1 - jump[j]) * a + jump[j] * a.sum(dim=2, keepdim=True) / K     # father: stay, or jump to any reference haplotype
        t = flip[:, j, None, None]
        a = emit(j) * ((1 - t) * a + t * a.flip(1))              # mother: stay or flip; then the reads at SNP j
        z = a.sum(dim=(1, 2), keepdim=True)
        a, loglik = a / z, loglik + torch.log(z[:, 0, 0])        # rescale so the pairs sum to 1
        if j == target:
            at_target = a
    if not backward:
        return None, loglik
    b = torch.ones_like(at_target)
    for j in range(S - 1, target, -1):                           # SNPs right of the target, from the far end inward
        b = emit(j) * b
        b = (1 - jump[j]) * b + jump[j] * b.mean(dim=2, keepdim=True)        # father, seen from the left: stay or jump
        t = flip[:, j, None, None]
        b = (1 - t) * b + t * b.flip(1)                          # mother: stay or flip
        b = b / b.sum(dim=(1, 2), keepdim=True)
    gamma = at_target * b
    return gamma / gamma.sum(dim=(1, 2), keepdim=True), loglik


def _run(sim, f_hat, ref_haps, positions, target, switch_rate, jump_per_mb, crossover_per_mb, mu,
         err, conc, chunk, device, summarize):
    """Run the model over the cases in chunks. summarize(gamma) turns each
    chunk's (n, 2, K) result into what the caller wants to keep; with
    summarize=None only the forward pass runs. Returns the list of kept
    results and loglik, (n_cases,)."""
    device, dtype = _pick_device(device)
    ref = torch.as_tensor(np.asarray(ref_haps), dtype=dtype, device=device)          # (K, S)
    gap_mb = np.diff(np.asarray(positions, float)) / 1e6
    jump = torch.as_tensor(np.concatenate([[0.0], -np.expm1(-jump_per_mb * gap_mb)]),
                           dtype=dtype, device=device)           # 1 - exp(-rate * distance), one value per SNP
    flip_all = _flip_chance(sim["mat_gt"], positions, switch_rate, crossover_per_mb)
    f_hat = np.asarray(f_hat, float)
    kept, logliks = [], []
    for start in range(0, len(f_hat), chunk):
        rows = slice(start, start + chunk)
        e, base = _read_likelihoods(sim["alt"][rows], sim["depth"][rows], sim["mat_gt"][rows],
                                    sim["obs_h1"][rows], f_hat[rows], err, conc)
        gamma, loglik = _forward_backward(torch.as_tensor(e, dtype=dtype, device=device),
                                          torch.as_tensor(flip_all[rows], dtype=dtype, device=device),
                                          ref, jump, target, mu, backward=summarize is not None)
        logliks.append(base + loglik.cpu().double().numpy())
        if summarize is not None:
            kept.append(summarize(gamma))
    return kept, np.concatenate(logliks)


def joint_weights(sim, f_hat, ref_haps, ref_dz, positions, target, switch_rate, jump_per_mb,
                  crossover_per_mb=0.01, mu=MU, err=0.002, conc=300, chunk=1000, device=None):
    """Run the model and return what joint_prob is built from.

    Returns prob, the chance that the fetus got the mother's observed
    haplotype 1; weight, (n_cases, 2); carriers, (n_cases, 2); and loglik.
    For each mother's state, every reference haplotype gets a weight: its
    probability of being the one the father's copy resembles at the target,
    divided by the largest such probability, so the best-fitting haplotype
    has weight 1. `weight` is the total, and `carriers` the part of it on
    haplotypes that carry the disease allele. Column 0 is for the fetus
    having her haplotype 1, column 1 for her haplotype 2.
    """
    device, dtype = _pick_device(device)
    dz = torch.as_tensor(np.asarray(ref_dz), dtype=dtype, device=device)

    def summarize(gamma):
        prob = gamma[:, 0].sum(dim=1)
        w = gamma / gamma.max(dim=2, keepdim=True).values            # (n, 2, K): the best fit in each state gets 1
        return torch.cat([prob[:, None], w.sum(dim=2), w @ dz], dim=1).cpu().double().numpy()

    kept, loglik = _run(sim, f_hat, ref_haps, positions, target, switch_rate, jump_per_mb,
                        crossover_per_mb, mu, err, conc, chunk, device, summarize)
    out = np.concatenate(kept)
    return np.clip(out[:, 0], 0.0, 1.0), out[:, 1:3], out[:, 3:5], loglik   # single precision can land a hair outside 0 to 1


def joint_prob(sim, f_hat, ref_haps, ref_dz, positions, target, prior, switch_rate, jump_per_mb,
               crossover_per_mb=0.01, mu=MU, k=K_FALLBACK, err=0.002, conc=300, chunk=1000, device=None):
    """The mother's side and the father's side from one model.

    sim: the dict from simulate_cases_dz (or simulate_cases). f_hat: from
    estimate_f. ref_haps: (K, S) reference haplotypes on the panel, 0/1.
    ref_dz: (K,) 1 where a reference haplotype carries the disease allele.
    positions: (S,) panel positions in bp. target: index of the target SNP,
    the panel SNP next to the disease position; the father's state there
    stands in for his state at the disease position itself.
    prior: the disease allele's frequency.
    switch_rate: of the mother's observed haplotype 1 (estimate_switch_rate).
    jump_per_mb: how often, per Mb, the father's copy changes the reference
        haplotype it resembles (estimate_jump_rate).
    mu: chance, per SNP, that his copy differs from that haplotype.
    k: fallback strength, as in father_match. Adds the weight of k imaginary
        reference haplotypes that fit as well as the best real one and carry
        the disease allele at its frequency. k = 0 turns it off.
    conc: bias at panel SNPs, as in simulate_reads; np.inf for none.

    Returns four arrays, one value per case:
      prob    chance the fetus got the mother's observed haplotype 1
      pf1     chance the father passed a disease allele, if it did
      pf2     the same chance, if the fetus got her haplotype 2
      loglik  log chance of the case's reads (for estimate_jump_rate)
    prob, pf1, and pf2 go straight into two_copy_prob.
    """
    prob, weight, carriers, loglik = joint_weights(sim, f_hat, ref_haps, ref_dz, positions, target, switch_rate,
                                                   jump_per_mb, crossover_per_mb, mu, err, conc, chunk, device)
    pf = np.clip((carriers + k * prior) / (weight + k), 0.0, 1.0)    # share of the weight on carriers, with the fallback
    return prob, pf[:, 0], pf[:, 1], loglik


def estimate_jump_rate(sim, f_hat, ref_haps, positions, target, switch_rate, grid=JUMP_GRID,
                       crossover_per_mb=0.01, mu=MU, err=0.002, conc=300, chunk=1000, device=None):
    """The jump rate, out of the rates in `grid`, under which the reads of
    all the cases together are most likely. Uses no labels, and one number
    for the whole batch, like estimate_switch_rate."""
    total = [_run(sim, f_hat, ref_haps, positions, target, switch_rate, rate, crossover_per_mb, mu,
                  err, conc, chunk, device, None)[1].sum() for rate in grid]
    return float(grid[int(np.argmax(total))])


def reference_gain(sim, f_hat, ref_haps, positions, target, switch_rate, jump_per_mb, loglik=None,
                   crossover_per_mb=0.01, mu=MU, err=0.002, conc=300, chunk=1000, device=None):
    """How much the reference haplotypes help explain each case's reads.

    The log chance of a case's reads under the model, minus their log chance
    when the father's allele at every SNP is a separate draw by its frequency
    in the reference set (what steps 4b and 4e assume). A father whose copy
    looks like reference haplotypes gives a large gain. One whose copy looks
    like none of them gives a gain near 0, or below it.

    The second run uses the same code with a reference set of one imaginary
    haplotype, which carries ALT at each SNP with the chance q (the ALT
    frequency there). Its value (q - mu) / (1 - 2 * mu) is set so that, after
    the mu step in _forward_backward, the father's chance of ALT is exactly q.

    loglik: from joint_prob with the same settings, to save running the model
    again. Returns one value per case.
    """
    if loglik is None:
        loglik = _run(sim, f_hat, ref_haps, positions, target, switch_rate, jump_per_mb, crossover_per_mb, mu,
                      err, conc, chunk, device, None)[1]
    q = np.asarray(ref_haps, float).mean(axis=0)
    average = ((q - mu) / (1 - 2 * mu))[None, :]                      # (1, S): the imaginary haplotype
    by_frequency = _run(sim, f_hat, average, positions, target, switch_rate, jump_per_mb, crossover_per_mb, mu,
                        err, conc, chunk, device, None)[1]
    return loglik - by_frequency


def typical_gain(f_hat, gain):
    """The gain to expect at each fetal fraction, from cases that the
    reference set fits (validation people from its own populations).

    The gain grows with the fetal fraction, because more of the reads then
    come from the father's copy. Fits a smooth curve (a quadratic) of gain
    against f_hat, and returns its three numbers for trust().
    """
    return np.polyfit(np.asarray(f_hat, float), np.asarray(gain, float), 2)


def trust(gain, f_hat, curve, full=FULL_TRUST):
    """How much weight the reference set's answer gets for each case, 0 to 1.

    gain: from reference_gain. curve: from typical_gain. A case whose gain is
    at least `full` times the typical gain at its fetal fraction gets 1. Below
    that the weight falls in proportion, down to 0 for a case whose reads the
    reference haplotypes explain no better than allele frequencies do.
    """
    expected = np.maximum(np.polyval(curve, np.asarray(f_hat, float)), 1.0)    # at least 1, so the ratio stays sensible
    return np.clip(np.asarray(gain, float) / (full * expected), 0.0, 1.0)


def toward_frequency(pf, prior, weight):
    """The father's chance of having passed a disease allele, after the fit
    check: `pf` from joint_prob at weight 1, the allele's frequency `prior`
    at weight 0, and in between in proportion."""
    return prior + np.asarray(weight) * (np.asarray(pf) - prior)
