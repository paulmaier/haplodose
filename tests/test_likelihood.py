"""Tests for likelihood.py on small made-up data (no real genotypes)."""
from math import comb

import numpy as np

from haplodose.likelihood import (call_cases, estimate_f, haplotype_prob, make_calls,
                                  summarize_calls)
from haplodose.simulate import simulate_cases

N_PEOPLE, N_SNPS, TARGET = 300, 200, 100
POSITIONS = np.arange(N_SNPS) * 5_000           # 200 SNPs over 1 Mb


def made_up_haps(seed=0):
    rng = np.random.default_rng(seed)
    alt_freq = rng.uniform(0.1, 0.9, N_SNPS)    # each SNP has its own ALT frequency
    return (rng.random((2 * N_PEOPLE, N_SNPS)) < alt_freq).astype(np.int8)


def made_up_cases(n, seed, **kwargs):
    haps = made_up_haps()
    sim = simulate_cases(haps, np.arange(N_PEOPLE), n, np.random.default_rng(seed),
                         positions=POSITIONS, target=TARGET, **kwargs)
    return sim, haps.mean(axis=0)


def test_fetal_fraction_tracks_the_truth():
    sim, q = made_up_cases(600, seed=1)
    f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q)
    gap = f_hat - sim["f"]
    assert abs(gap.mean()) < 0.006                      # no real bias
    assert np.abs(gap).mean() < 0.015
    assert np.corrcoef(f_hat, sim["f"])[0, 1] > 0.8


def test_accuracy_rises_with_fetal_fraction():
    acc = []
    for i, f in enumerate((0.02, 0.05, 0.10)):
        sim, q = made_up_cases(500, seed=10 + i, f_range=(f, f))
        _, prob = call_cases(sim, q)
        acc.append(summarize_calls(prob, sim["y"])["accuracy"])
    assert acc[0] < acc[1] < acc[2]
    assert acc[0] > 0.6 and acc[2] > 0.97


def test_swapping_the_haplotype_labels_flips_the_probability():
    # calling her other copy "haplotype 1" must give exactly 1 - probability
    sim, q = made_up_cases(200, seed=2)
    args = (sim["alt"], sim["depth"], sim["mat_gt"])
    prob = haplotype_prob(*args, sim["obs_h1"], q, sim["f"])
    swapped = np.where(sim["mat_gt"] == 1, 1 - sim["obs_h1"], sim["obs_h1"])
    assert np.allclose(haplotype_prob(*args, swapped, q, sim["f"]), 1 - prob)


def test_no_heterozygous_snps_means_no_information():
    rng = np.random.default_rng(3)
    mat_gt = rng.choice([0, 2], size=(5, 40))
    depth = rng.poisson(60, size=(5, 40))
    alt = np.where(mat_gt == 2, depth, 0)
    prob = haplotype_prob(alt, depth, mat_gt, mat_gt // 2, np.full(40, 0.3), 0.05)
    assert np.allclose(prob, 0.5)
    assert np.all(make_calls(prob) == -1)


def test_matches_the_formula_written_out():
    # two heterozygous SNPs, computed with full binomial probabilities
    f, err, q = 0.08, 0.002, np.array([0.3, 0.7])
    depth, alt = np.array([[50, 64]]), np.array([[29, 27]])
    obs_h1 = np.array([[1, 0]])                         # a is ALT at the first SNP, REF at the second

    def pmf(k, n, p):
        p = p * (1 - err) + (1 - p) * err
        return comb(n, k) * p**k * (1 - p) ** (n - k)

    h1 = h2 = 1.0
    for k_a, n, q_a in ((29, 50, 0.3), (64 - 27, 64, 1 - 0.7)):
        h1 *= q_a * pmf(k_a, n, 0.5 + f / 2) + (1 - q_a) * pmf(k_a, n, 0.5)
        h2 *= q_a * pmf(k_a, n, 0.5) + (1 - q_a) * pmf(k_a, n, 0.5 - f / 2)
    prob = haplotype_prob(alt, depth, np.ones((1, 2), int), obs_h1, q, f, err)
    assert np.isclose(prob[0], h1 / (h1 + h2))


def test_very_deep_coverage_stays_finite():
    # a million reads per SNP would underflow without log-space arithmetic
    depth = np.full((2, 30), 1_000_000)
    alt = np.array([np.full(30, 525_000), np.full(30, 475_000)])
    prob = haplotype_prob(alt, depth, np.ones((2, 30), int), np.ones((2, 30), int),
                          np.full(30, 0.5), 0.05)
    assert np.all(np.isfinite(prob))
    assert prob[0] > 0.99 and prob[1] < 0.01


def test_calls_and_summary():
    prob = np.array([0.999, 0.995, 0.6, 0.4, 0.005, 0.001])
    y = np.array([1, 0, 1, 1, 0, 1])
    assert list(make_calls(prob)) == [1, 1, -1, -1, 0, 0]
    s = summarize_calls(prob, y)
    assert np.isclose(s["accuracy"], 3 / 6)
    assert np.isclose(s["call_rate"], 4 / 6)
    assert np.isclose(s["accuracy_called"], 2 / 4)
    assert s["wrong_confident"] == 2


def test_switch_errors_make_confident_calls_wrong():
    clean, q = made_up_cases(800, seed=4, f_range=(0.08, 0.08))
    noisy, _ = made_up_cases(800, seed=5, f_range=(0.08, 0.08), switch_rate=0.02)
    s_clean = summarize_calls(call_cases(clean, q)[1], clean["y"])
    s_noisy = summarize_calls(call_cases(noisy, q)[1], noisy["y"])
    assert s_clean["accuracy_called"] > 0.99
    assert s_noisy["accuracy_called"] < s_clean["accuracy_called"] - 0.03
    assert s_noisy["wrong_confident"] > 3 * max(s_clean["wrong_confident"], 1)
