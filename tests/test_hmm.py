"""Tests for the step 4e HMM in likelihood.py, on small made-up data (no real genotypes)."""
from itertools import product

import numpy as np

from haplodose.likelihood import (_flip_chance, _forward_backward, _state_likelihoods,
                                  call_cases, call_cases_hmm, estimate_f, estimate_switch_rate,
                                  haplotype_prob, haplotype_prob_hmm, summarize_calls)
from haplodose.simulate import simulate_cases

N_PEOPLE, N_SNPS, TARGET = 300, 200, 100
POSITIONS = np.arange(N_SNPS) * 5_000           # 200 SNPs over 1 Mb


def made_up_cases(n, seed, **kwargs):
    rng = np.random.default_rng(0)
    alt_freq = rng.uniform(0.1, 0.9, N_SNPS)    # each SNP has its own ALT frequency
    haps = (rng.random((2 * N_PEOPLE, N_SNPS)) < alt_freq).astype(np.int8)
    sim = simulate_cases(haps, np.arange(N_PEOPLE), n, np.random.default_rng(seed),
                         positions=POSITIONS, target=TARGET, **kwargs)
    return sim, haps.mean(axis=0)


def reads_of(sim):
    return sim["alt"], sim["depth"], sim["mat_gt"], sim["obs_h1"]


def test_no_flips_and_no_bias_is_step_4b():
    sim, q = made_up_cases(300, seed=1, switch_rate=0.01)
    f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q)
    plain = haplotype_prob(*reads_of(sim), q, f_hat)
    hmm, loglik = haplotype_prob_hmm(*reads_of(sim), q, f_hat, POSITIONS, TARGET, switch_rate=0,
                                     crossover_per_mb=0, conc=np.inf)
    assert np.allclose(hmm, plain, atol=1e-9)
    assert np.isfinite(loglik).all()


def test_forward_backward_matches_adding_up_every_path():
    """Five SNPs have 32 possible state paths: add them all up by hand."""
    rng = np.random.default_rng(3)
    n, S, target = 6, 5, 2
    e1, e2 = rng.uniform(0.1, 1, (n, S)), rng.uniform(0.1, 1, (n, S))
    flip = rng.uniform(0.0, 0.4, (n, S))
    prob, loglik = _forward_backward(e1, e2, np.zeros(n), flip, target)
    for i in range(n):
        total = in_state_1 = 0.0
        for path in product((1, 2), repeat=S):
            w = 0.5
            for j, state in enumerate(path):
                if j > 0:
                    w *= flip[i, j] if state != path[j - 1] else 1 - flip[i, j]
                w *= e1[i, j] if state == 1 else e2[i, j]
            total += w
            in_state_1 += w * (path[target] == 1)
        assert np.isclose(prob[i], in_state_1 / total)
        assert np.isclose(loglik[i], np.log(total))


def test_target_at_either_end():
    sim, q = made_up_cases(50, seed=2, switch_rate=0.01)
    for target in (0, N_SNPS - 1):
        prob, _ = haplotype_prob_hmm(*reads_of(sim), q, 0.06, POSITIONS, target, switch_rate=0.01)
        assert np.all((prob >= 0) & (prob <= 1))


def test_flip_chance():
    mat_gt = np.array([[1, 1, 0, 1]])
    positions = np.array([0, 1_000_000, 2_000_000, 2_000_000])        # gaps of 1 Mb, 1 Mb, 0
    flip = _flip_chance(mat_gt, positions, switch_rate=0.1, crossover_per_mb=0.2)
    assert np.isclose(flip[0, 1], 0.1 * 0.8 + 0.2 * 0.9)    # het, 1 Mb gap: one or the other, not both
    assert np.isclose(flip[0, 2], 0.2)                      # hom: no switch error possible
    assert np.isclose(flip[0, 3], 0.1)                      # het, no gap: no crossover possible


def test_hom_snps_do_not_inform_the_state():
    sim, q = made_up_cases(20, seed=4)
    e1, e2, _ = _state_likelihoods(*reads_of(sim), q, 0.05, err=0.002, conc=300)
    hom = sim["mat_gt"] != 1
    assert np.all(e1[hom] == 1) and np.all(e2[hom] == 1)
    assert np.all(np.maximum(e1, e2) == 1)                  # rescaled by the larger of the two


def test_hmm_removes_confident_wrong_calls_under_switch_errors():
    sim, q = made_up_cases(1500, seed=5, switch_rate=0.01)
    f_hat, plain = call_cases(sim, q)
    hmm, _ = haplotype_prob_hmm(*reads_of(sim), q, f_hat, POSITIONS, TARGET, switch_rate=0.01)
    s_plain, s_hmm = summarize_calls(plain, sim["y"]), summarize_calls(hmm, sim["y"])
    assert s_plain["wrong_confident"] >= 20                 # step 4b is fooled
    assert s_hmm["wrong_confident"] <= s_plain["wrong_confident"] / 4
    assert s_hmm["accuracy"] >= s_plain["accuracy"] - 0.01


def test_switch_rate_estimate_tracks_the_truth():
    est = []
    for i, rate in enumerate((0.0, 0.003, 0.02)):
        sim, q = made_up_cases(1500, seed=20 + i, switch_rate=rate)
        f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q)
        est.append(estimate_switch_rate(*reads_of(sim), q, f_hat, POSITIONS, TARGET))
    assert est[0] <= 0.001
    assert 0.001 <= est[1] <= 0.007
    assert 0.01 <= est[2] <= 0.03
    assert est[0] < est[1] < est[2]


def test_call_cases_hmm_estimates_the_rate_when_not_given():
    sim, q = made_up_cases(400, seed=6, switch_rate=0.02)
    f_hat, prob, used = call_cases_hmm(sim, q, POSITIONS, TARGET)
    assert f_hat.shape == prob.shape == (400,) and used > 0
    _, _, fixed = call_cases_hmm(sim, q, POSITIONS, TARGET, switch_rate=0.005)
    assert fixed == 0.005
