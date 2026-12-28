"""Tests for joint.py, the model of both parents, on small made-up data (no real genotypes).
Everything runs on the CPU in double precision, so exact checks are exact."""
from itertools import product

import numpy as np
import pytest
import torch

from haplodose.joint import _forward_backward, _read_likelihoods, estimate_jump_rate, joint_prob
from haplodose.likelihood import estimate_f, haplotype_prob, haplotype_prob_hmm
from haplodose.simulate import simulate_cases, simulate_reads

CPU = "cpu"


def made_up(n_people=150, n_snps=60, seed=0):
    rng = np.random.default_rng(seed)
    haps = (rng.random((2 * n_people, n_snps)) < rng.uniform(0.15, 0.85, n_snps)).astype(np.int8)
    return haps, np.arange(n_snps) * 15_000


def reads_of(sim):
    return sim["alt"], sim["depth"], sim["mat_gt"], sim["obs_h1"]


def test_read_likelihoods_by_hand():
    # one case, one SNP: mother het with ALT on her observed haplotype 1, 20 of 50 reads ALT, f = 0.2
    from math import comb
    alt, depth = np.array([[20]]), np.array([[50]])
    e, base = _read_likelihoods(alt, depth, np.array([[1]]), np.array([[1]]), [0.2], err=0.0, conc=np.inf)
    share = {(0, 0): 0.5, (0, 1): 0.6, (1, 0): 0.4, (1, 1): 0.5}      # (mother's state, father's allele): expected ALT share
    chance = {key: comb(50, 20) * p ** 20 * (1 - p) ** 30 for key, p in share.items()}
    top = max(chance.values())
    for (m, a), value in chance.items():
        assert np.isclose(e[0, m, a, 0], value / top)
    assert np.isclose(base[0], np.log(top))


def test_forward_backward_matches_adding_up_every_path():
    """3 reference haplotypes and 4 SNPs: 6 pairs of states per SNP, 1,296 paths. Add them all up by hand."""
    rng = np.random.default_rng(1)
    n, K, S, target, mu = 3, 3, 4, 1, 0.05
    e = rng.uniform(0.1, 1.0, (n, 2, 2, S))
    flip = rng.uniform(0.0, 0.4, (n, S))
    jump = rng.uniform(0.0, 0.6, S)
    ref = rng.integers(0, 2, (K, S))
    gamma, loglik = _forward_backward(torch.tensor(e), torch.tensor(flip), torch.tensor(ref, dtype=torch.float64),
                                      torch.tensor(jump), target, mu)
    for i in range(n):
        total, at_target = 0.0, np.zeros((2, K))
        for m_path in product(range(2), repeat=S):
            for k_path in product(range(K), repeat=S):
                w = 0.5 / K
                for j in range(S):
                    if j > 0:
                        w *= flip[i, j] if m_path[j] != m_path[j - 1] else 1 - flip[i, j]
                        w *= (1 - jump[j]) * (k_path[j] == k_path[j - 1]) + jump[j] / K
                    r = ref[k_path[j], j]
                    w *= (1 - mu) * e[i, m_path[j], r, j] + mu * e[i, m_path[j], 1 - r, j]
                total += w
                at_target[m_path[target], k_path[target]] += w
        assert np.allclose(gamma[i].numpy(), at_target / total)
        assert np.isclose(loglik[i].item(), np.log(total))


def test_a_father_who_jumps_at_every_snp_is_the_step_4e_hmm():
    """If his copy picks a new reference haplotype at every SNP, his alleles are independent draws by
    their frequency in the reference set, which is exactly what steps 4b and 4e assume."""
    haps, positions = made_up()
    sim = simulate_cases(haps, np.arange(100), 80, np.random.default_rng(2), positions=positions, target=30,
                         switch_rate=0.01)
    ref = haps[200:]                                            # 100 reference haplotypes from other people
    q = ref.mean(axis=0)
    f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q)
    common = dict(prior=0.1, mu=0.0, device=CPU)
    prob, _, _, _ = joint_prob(sim, f_hat, ref, np.zeros(len(ref)), positions, 30, switch_rate=0.01,
                               jump_per_mb=np.inf, **common)
    hmm, _ = haplotype_prob_hmm(*reads_of(sim), q, f_hat, positions, 30, switch_rate=0.01)
    assert np.allclose(prob, hmm, atol=1e-9)
    # and with no flips and no bias it is step 4b
    prob, _, _, _ = joint_prob(sim, f_hat, ref, np.zeros(len(ref)), positions, 30, switch_rate=0.0,
                               jump_per_mb=np.inf, crossover_per_mb=0.0, conc=np.inf, **common)
    assert np.allclose(prob, haplotype_prob(*reads_of(sim), q, f_hat), atol=1e-9)


def mosaic_cases(n, seed, jump_per_mb=5.0, f=0.10, depth=400):
    """Cases whose fathers pass a copy pieced together from reference haplotypes, so the truth is known:
    which reference haplotype the copy follows at the target, and so whether it carries the disease allele."""
    rng = np.random.default_rng(seed)
    haps, positions = made_up(seed=3)
    ref, target = haps[100:], 30
    ref_dz = (np.random.default_rng(4).random(len(ref)) < 0.3).astype(np.int8)
    gap_mb = np.diff(positions) / 1e6
    sim = {name: np.zeros((n, len(positions)), int) for name in ("alt", "depth", "mat_gt", "obs_h1")}
    truth = np.zeros(n, int)
    y = np.zeros(n, int)
    for i in range(n):
        mom = rng.integers(50)
        mh = haps[[2 * mom, 2 * mom + 1]]
        which = rng.integers(len(ref))
        path = [which]
        for g in gap_mb:                                        # his copy jumps to another reference haplotype now and then
            if rng.random() < 1 - np.exp(-jump_per_mb * g):
                which = rng.integers(len(ref))
            path.append(which)
        dad = ref[path, np.arange(len(positions))]
        y[i] = rng.integers(2)
        from_mom = mh[1 - y[i]]                                 # y = 1: she passed her haplotype 1 (row 0)
        d, alt = simulate_reads(f, mh[0] + mh[1], from_mom + dad, rng, depth=depth, conc=5000)
        sim["alt"][i], sim["depth"][i], sim["mat_gt"][i], sim["obs_h1"][i] = alt, d, mh[0] + mh[1], mh[0]
        truth[i] = ref_dz[path[target]]
    return sim, ref, ref_dz, positions, target, truth, y


def test_finds_both_parents_when_the_reads_are_strong():
    # few jumps (1 per Mb), so the stretch of his copy around the target is long enough to recognize
    sim, ref, ref_dz, positions, target, truth, y = mosaic_cases(120, seed=5, jump_per_mb=1.0, f=0.15, depth=1000)
    f_hat = np.full(120, 0.15)
    prob, pf1, pf2, loglik = joint_prob(sim, f_hat, ref, ref_dz, positions, target, prior=0.3, switch_rate=0.0,
                                        jump_per_mb=1.0, k=0, conc=5000, device=CPU)
    assert np.mean((prob > 0.5) == (y == 1)) > 0.97            # the mother's side
    pf = np.where(y == 1, pf1, pf2)                             # his chance, under the right answer for her
    assert np.mean((pf > 0.5) == (truth == 1)) > 0.9           # the father's side
    assert pf[truth == 1].mean() > 0.8 and pf[truth == 0].mean() < 0.2
    assert np.all((pf1 >= 0) & (pf1 <= 1)) and np.isfinite(loglik).all()


def test_fallback_pulls_toward_the_frequency():
    sim, ref, ref_dz, positions, target, _, _ = mosaic_cases(40, seed=6)
    args = (sim, np.full(40, 0.10), ref, ref_dz, positions, target)
    _, pf_none, _, _ = joint_prob(*args, prior=0.3, switch_rate=0.0, jump_per_mb=5.0, k=0, device=CPU)
    _, pf_some, _, _ = joint_prob(*args, prior=0.3, switch_rate=0.0, jump_per_mb=5.0, k=3, device=CPU)
    _, pf_huge, _, _ = joint_prob(*args, prior=0.3, switch_rate=0.0, jump_per_mb=5.0, k=1e9, device=CPU)
    assert np.allclose(pf_huge, 0.3, atol=1e-6)
    assert np.all(np.abs(pf_some - 0.3) <= np.abs(pf_none - 0.3) + 1e-12)


def test_chunks_do_not_change_the_answer():
    sim, ref, ref_dz, positions, target, _, _ = mosaic_cases(30, seed=7)
    args = (sim, np.full(30, 0.10), ref, ref_dz, positions, target)
    one = joint_prob(*args, prior=0.3, switch_rate=0.001, jump_per_mb=5.0, chunk=1000, device=CPU)
    many = joint_prob(*args, prior=0.3, switch_rate=0.001, jump_per_mb=5.0, chunk=7, device=CPU)
    assert all(np.allclose(a, b) for a, b in zip(one, many))


def test_jump_rate_estimate_tracks_the_truth():
    est = []
    for rate in (1.0, 30.0):
        sim, ref, _, positions, target, _, _ = mosaic_cases(150, seed=8, jump_per_mb=rate)
        est.append(estimate_jump_rate(sim, np.full(150, 0.10), ref, positions, target, switch_rate=0.0,
                                      conc=5000, device=CPU))
    assert est[0] <= 3.0 and est[1] >= 10.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs the Mac's GPU")
def test_gpu_gives_the_same_answer_and_stays_between_0_and_1():
    sim, ref, ref_dz, positions, target, _, _ = mosaic_cases(200, seed=9, f=0.15, depth=1000)
    args = (sim, np.full(200, 0.15), ref, ref_dz, positions, target)
    cpu = joint_prob(*args, prior=0.3, switch_rate=0.001, jump_per_mb=3.0, conc=5000, device="cpu")
    gpu = joint_prob(*args, prior=0.3, switch_rate=0.001, jump_per_mb=3.0, conc=5000, device="mps")
    for a, b in zip(cpu[:3], gpu[:3]):
        assert np.allclose(a, b, atol=1e-4) and b.min() >= 0 and b.max() <= 1
    assert np.allclose(cpu[3], gpu[3], rtol=1e-4)


# ---- the fit check: does the reference set fit this family?

def cases_with_fathers(haps, positions, n, rng, fathers):
    """Cases in which every father's copy is one of the haplotypes in `fathers`, whole."""
    people = np.arange(40)
    sim = simulate_cases(haps, people, n, rng, positions=positions, target=30, f_range=(0.06, 0.10))
    for i in range(n):                                               # draw the reads again with a chosen father's copy
        mat_gt = sim["mat_gt"][i]
        from_mom = np.where(sim["y"][i] == 1, sim["obs_h1"][i], mat_gt - sim["obs_h1"][i])
        fet_gt = from_mom + fathers[rng.integers(len(fathers))]
        sim["depth"][i], sim["alt"][i] = simulate_reads(sim["f"][i], mat_gt, fet_gt, rng, 200)
    return sim


def test_reference_gain_is_measured_against_allele_frequencies():
    """The run with one imaginary average haplotype is the model in which the father jumps to a new
    reference haplotype at every SNP and copies it exactly: his allele is then a draw by frequency."""
    from haplodose.joint import _run, reference_gain
    haps, positions = made_up()
    sim = simulate_cases(haps, np.arange(40), 20, np.random.default_rng(3), positions=positions, target=30)
    f_hat = estimate_f(*reads_of(sim)[:3], haps.mean(axis=0))
    ref = haps[100:]
    args = (sim, f_hat, ref, positions, 30, 0.001)
    with_ref = _run(*args, 5.0, 0.01, 0.003, 0.002, 300, 1000, CPU, None)[1]
    every_snp = _run(*args, 1e12, 0.01, 0.0, 0.002, 300, 1000, CPU, None)[1]
    gain = reference_gain(*args, 5.0, device=CPU)
    assert np.allclose(gain, with_ref - every_snp, atol=1e-8)
    assert np.allclose(reference_gain(*args, 5.0, loglik=with_ref, device=CPU), gain)


def test_gain_and_trust_tell_fathers_the_reference_fits_from_fathers_it_does_not():
    from haplodose.joint import reference_gain, toward_frequency, trust, typical_gain
    haps, positions = made_up(seed=4)
    ref = haps[100:200]
    rng = np.random.default_rng(5)
    inside = cases_with_fathers(haps, positions, 150, rng, ref)                         # his copy is in the reference set
    strangers = (rng.random((50, haps.shape[1])) < 0.5).astype(np.int8)           # his copy is unlike all of it
    outside = cases_with_fathers(haps, positions, 150, rng, strangers)
    q = ref.mean(axis=0)
    f_in, f_out = (estimate_f(*reads_of(s)[:3], q) for s in (inside, outside))
    g_in = reference_gain(inside, f_in, ref, positions, 30, 0.0, 3.0, device=CPU)
    g_out = reference_gain(outside, f_out, ref, positions, 30, 0.0, 3.0, device=CPU)
    assert np.median(g_in) > 8 and np.median(g_out) < 0.25 * np.median(g_in)
    curve = typical_gain(f_in, g_in)
    assert trust(g_in, f_in, curve).mean() > 0.9 and trust(g_out, f_out, curve).mean() < 0.3
    assert np.all((trust(g_out, f_out, curve) >= 0) & (trust(g_out, f_out, curve) <= 1))
    # weight 1 keeps the model's answer, weight 0 gives the allele's frequency, and half is halfway
    assert np.allclose(toward_frequency(np.array([0.9, 0.9, 0.9]), 0.1, np.array([1.0, 0.0, 0.5])), [0.9, 0.1, 0.5])
