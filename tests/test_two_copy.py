"""Tests for step 4d on small made-up data (no real genotypes): cases with a
disease allele (simulate.py) and the probability of two copies (likelihood.py)."""
from math import comb, exp, factorial, lgamma

import numpy as np
import pytest

from haplodose.likelihood import (beta_binom, call_cases, father_match, log_beta_binom,
                                  sens_at_spec, two_copy_prob)
from haplodose.simulate import allele_at, one_case, simulate_cases_dz

N_PEOPLE, N_SNPS, TARGET = 200, 60, 30
POSITIONS = np.arange(N_SNPS) * 15_000          # 60 SNPs over about 0.9 Mb
EVERYONE = np.arange(N_PEOPLE)


def made_up(seed=0, dz_freq=0.2):
    """Random haplotypes, and a made-up disease allele on a fifth of them."""
    rng = np.random.default_rng(seed)
    haps = (rng.random((2 * N_PEOPLE, N_SNPS)) < 0.4).astype(np.int8)
    dz = (rng.random(2 * N_PEOPLE) < dz_freq).astype(np.int8)
    return haps, dz


def with_error(p, err=0.002):
    return p * (1 - err) + (1 - p) * err


# simulate.py

def test_one_case_reports_the_fathers_copy_without_changing_the_draws():
    haps, _ = made_up()
    mh, fh = haps[[0, 1]], haps[[2, 3]]
    old = one_case(mh, fh, POSITIONS / 1e6, TARGET, np.random.default_rng(1), switch_rate=0.01)
    new = one_case(mh, fh, POSITIONS / 1e6, TARGET, np.random.default_rng(1), switch_rate=0.01,
                   return_pat=True)
    assert len(old) == 4 and len(new) == 5
    assert all(np.array_equal(a, b) for a, b in zip(old, new))
    # mother all REF; father's haplotype 0 all REF and haplotype 1 all ALT: the fetus shows which one he passed
    mh = np.zeros((2, N_SNPS), np.int8)
    fh = np.array([np.zeros(N_SNPS), np.ones(N_SNPS)], np.int8)
    rng = np.random.default_rng(2)
    seen = set()
    for _ in range(30):
        _, fet_gt, _, _, pat = one_case(mh, fh, POSITIONS / 1e6, TARGET, rng, return_pat=True)
        assert np.all(fet_gt == pat)
        seen.add(pat)
    assert seen == {0, 1}


def test_dz_shapes_and_copies():
    haps, dz = made_up()
    sim = simulate_cases_dz(haps, dz, EVERYONE, 1500, np.random.default_rng(1),
                            positions=POSITIONS, target=TARGET)
    for k in ("mat_gt", "obs_h1", "depth", "alt"):
        assert sim[k].shape == (1500, N_SNPS)
    for k in ("f", "y", "pat_dz", "copies", "dz_depth", "dz_alt",
              "mom_depth", "mom_alt", "dad_depth", "dad_alt"):
        assert sim[k].shape == (1500,)
    assert set(np.unique(sim["copies"])) == {0, 1, 2}
    assert np.array_equal(sim["copies"], sim["y"] + sim["pat_dz"])
    for who in ("dz", "mom", "dad"):
        assert np.all(sim[f"{who}_alt"] <= sim[f"{who}_depth"])
    assert np.all((sim["f"] >= 0.02) & (sim["f"] <= 0.10))
    assert abs(sim["y"].mean() - 0.5) < 0.04                 # she passes her disease copy half the time
    assert abs(sim["pat_dz"].mean() - dz.mean()) < 0.04      # he passes one at about its frequency
    assert abs(sim["dz_depth"].mean() - 60) < 1              # depth at the disease position defaults to the panel's


def test_mother_is_a_carrier_and_her_disease_copy_is_haplotype_1():
    # Ten people. Only persons 3 and 7 are in the set. Person 3 has one copy, on her second
    # haplotype (all ALT; her first is all REF). Person 7 has two copies, so cannot be the mother.
    # Everyone else has one copy and all-REF haplotypes: picking any of them would show in obs_h1.
    haps = np.zeros((20, N_SNPS), np.int8)
    haps[7] = 1                                  # person 3 is rows 6 and 7
    dz = np.tile([1, 0], 10).astype(np.int8)
    dz[[6, 7]] = 0, 1
    dz[[14, 15]] = 1, 1                          # person 7 is rows 14 and 15
    sim = simulate_cases_dz(haps, dz, np.array([3, 7]), 40, np.random.default_rng(3),
                            positions=POSITIONS, target=TARGET)
    assert np.all(sim["mat_gt"] == 1)
    assert np.all(sim["obs_h1"] == 1)            # haplotype 1 is her all-ALT copy, the one with the disease allele
    assert np.all(sim["pat_dz"] == 1)            # the father is person 7, who can only pass a disease allele
    assert np.array_equal(sim["copies"], sim["y"] + 1)
    assert set(np.unique(sim["y"])) == {0, 1}


def test_read_shares_at_the_disease_position():
    # f = 0.08, deep reads, almost no bias: shares sit at 1/2 - f/2, 1/2, 1/2 + f/2 (plus sequencing error)
    haps, dz = made_up()
    f = 0.08
    sim = simulate_cases_dz(haps, dz, EVERYONE, 1500, np.random.default_rng(4), positions=POSITIONS,
                            target=TARGET, f_range=(f, f), dz_depth=2000, dz_conc=1e6)
    assert abs(sim["dz_depth"].mean() - 2000) < 5
    same = sim["dz_alt"] / sim["dz_depth"]
    for copies in (0, 1, 2):                     # same allele: the mother has one copy, the fetus 0, 1, or 2
        expected = with_error(0.5 * (1 - f) + f * copies / 2)
        assert abs(same[sim["copies"] == copies].mean() - expected) < 0.004
    hers = sim["mom_alt"] / sim["mom_depth"]
    his = sim["dad_alt"] / sim["dad_depth"]
    for got in (0, 1):                           # different alleles: her position follows y, his follows pat_dz
        assert abs(hers[sim["y"] == got].mean() - with_error(0.5 * (1 - f) + f * got / 2)) < 0.004
        assert abs(his[sim["pat_dz"] == got].mean() - with_error(f * got / 2)) < 0.002


def test_copies_agree_with_a_panel_snp_that_carries_the_disease_allele():
    # Put the disease allele on the panel as the target SNP. Reads there come from the simulated
    # genotypes, not from `copies`, so they check that `copies` describes the same fetus.
    haps, dz = made_up()
    haps[:, TARGET] = dz
    f = 0.08
    sim = simulate_cases_dz(haps, dz, EVERYONE, 1500, np.random.default_rng(5), positions=POSITIONS,
                            target=TARGET, f_range=(f, f), depth=500, conc=1e6)
    assert np.all(sim["mat_gt"][:, TARGET] == 1) and np.all(sim["obs_h1"][:, TARGET] == 1)
    share = sim["alt"][:, TARGET] / sim["depth"][:, TARGET]
    for copies in (0, 1, 2):
        expected = with_error(0.5 * (1 - f) + f * copies / 2)
        assert abs(share[sim["copies"] == copies].mean() - expected) < 0.006


def test_dz_same_seed_same_cases():
    haps, dz = made_up()
    a = simulate_cases_dz(haps, dz, EVERYONE, 50, np.random.default_rng(6), positions=POSITIONS, target=TARGET)
    b = simulate_cases_dz(haps, dz, EVERYONE, 50, np.random.default_rng(6), positions=POSITIONS, target=TARGET)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_allele_at_finds_the_snp_by_position():
    haps = np.array([[0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1]], np.int8)
    positions = np.array([100, 200, 300])
    assert list(allele_at(haps, positions, 200)) == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        allele_at(haps, positions, 250)


def test_a_set_without_carriers_is_an_error():
    haps, dz = made_up()
    with pytest.raises(ValueError):
        simulate_cases_dz(haps, np.zeros_like(dz), EVERYONE, 5, np.random.default_rng(8),
                          positions=POSITIONS, target=TARGET)


# likelihood.py: the beta-binomial

def test_beta_binomial_is_a_distribution_with_the_right_spread():
    n, p, conc = 40, 0.3, 50
    k = np.arange(n + 1)
    pmf = beta_binom(k, n, p, conc)
    assert np.isclose(pmf.sum(), 1)
    mean = (k * pmf).sum()
    assert np.isclose(mean, n * p)
    # bias widens the binomial's variance by (conc + n) / (conc + 1)
    assert np.isclose(((k - mean) ** 2 * pmf).sum(), n * p * (1 - p) * (conc + n) / (conc + 1))


def test_beta_binomial_matches_the_formula_written_out():
    # n = 10, k = 3, p = 0.4, conc = 5: beta shapes 2 and 3, so every term is a factorial
    def beta(a, b):
        return factorial(a - 1) * factorial(b - 1) / factorial(a + b - 1)

    assert np.isclose(beta_binom(3, 10, 0.4, 5), comb(10, 3) * beta(3 + 2, 7 + 3) / beta(2, 3))


def test_without_bias_it_is_the_binomial():
    n, p = 60, 0.47
    k = np.array([15, 25, 28, 30, 40])
    binom = np.array([comb(n, int(x)) * p**x * (1 - p) ** (n - x) for x in k])
    assert np.allclose(beta_binom(k, n, p, 1e8), binom, rtol=1e-3)
    assert np.all(beta_binom(k, n, p, 300) != binom)          # with bias it is not
    assert np.allclose(np.log(beta_binom(k, n, p, 300)), log_beta_binom(k, n, p, 300))


# likelihood.py: two copies

def reads(**kwargs):
    """A stand-in for the simulator's dict, holding only reads at the disease position."""
    return {k: np.atleast_1d(np.asarray(v)) for k, v in kwargs.items()}


def test_same_allele_more_reads_more_likely_two_copies():
    k = np.arange(900, 1101, 10)                               # 45% to 55% of 2,000 reads
    sim = reads(dz_alt=k, dz_depth=np.full(len(k), 2000))
    p = two_copy_prob(sim, np.full(len(k), 0.06), 0.5, 0.1, dz_conc=5000)
    assert np.all((p >= 0) & (p <= 1))
    assert np.all(np.diff(p) > 0)
    assert p[0] < 1e-6 and p[-1] > 0.95


def test_same_allele_matches_the_formula_written_out():
    f, ph1, pf1, pf2, err, conc = 0.1, 0.7, 0.2, 0.05, 0.002, 40
    n, k = 30, 19

    def log_beta(x, y):
        return lgamma(x) + lgamma(y) - lgamma(x + y)

    def pmf(share):                                            # beta-binomial, written out separately
        a, b = with_error(share, err) * conc, (1 - with_error(share, err)) * conc
        return comb(n, k) * exp(log_beta(k + a, n - k + b) - log_beta(a, b))

    two = ph1 * pf1 * pmf(0.5 + f / 2)
    rest = ph1 * (1 - pf1) * pmf(0.5) + (1 - ph1) * pf2 * pmf(0.5) + (1 - ph1) * (1 - pf2) * pmf(0.5 - f / 2)
    got = two_copy_prob(reads(dz_alt=k, dz_depth=n), np.array([f]), np.array([ph1]), pf1, pf2,
                        err=err, dz_conc=conc)
    assert np.isclose(got[0], two / (two + rest))


def test_pf2_defaults_to_pf1_and_takes_one_value_per_case():
    sim = reads(dz_alt=[1010, 1050, 990], dz_depth=[2000, 2000, 2000])
    f_hat, prob = np.array([0.05, 0.06, 0.07]), np.array([0.9, 0.5, 0.2])
    a = two_copy_prob(sim, f_hat, prob, 0.1)
    assert np.allclose(a, two_copy_prob(sim, f_hat, prob, 0.1, 0.1))
    assert np.allclose(a, two_copy_prob(sim, f_hat, prob, np.full(3, 0.1), np.full(3, 0.1)))
    assert not np.allclose(a, two_copy_prob(sim, f_hat, prob, 0.1, 0.4))


def test_different_alleles_follow_the_fathers_position():
    f_hat = np.array([0.06])
    # his position: no reads carry his allele in 2,000, so he did not pass it, whatever the rest says
    none = reads(mom_alt=1000, mom_depth=2000, dad_alt=0, dad_depth=2000)
    assert two_copy_prob(none, f_hat, 0.99, 0.5, same_allele=False, dz_conc=5000)[0] < 1e-6
    # his position at f/2 (60 of 2,000) and hers at 1/2: both passed their disease alleles
    both = reads(mom_alt=1000, mom_depth=2000, dad_alt=60, dad_depth=2000)
    assert two_copy_prob(both, f_hat, 0.99, 0.1, same_allele=False, dz_conc=5000)[0] > 0.99
    # he passed his, but her position sits at 1/2 - f/2: the fetus got her other haplotype
    his_only = reads(mom_alt=940, mom_depth=2000, dad_alt=60, dad_depth=2000)
    assert two_copy_prob(his_only, f_hat, 0.5, 0.1, same_allele=False, dz_conc=5000)[0] < 0.2


def test_certain_inputs_give_certain_answers():
    sim = reads(dz_alt=[1000] * 3, dz_depth=[2000] * 3, mom_alt=[1000] * 3, mom_depth=[2000] * 3,
                dad_alt=[60] * 3, dad_depth=[2000] * 3)
    f_hat = np.full(3, 0.06)
    for same in (True, False):
        p = two_copy_prob(sim, f_hat, np.array([1.0, 0.0, 1.0]), np.array([1.0, 0.5, 0.0]), same_allele=same)
        assert np.allclose(p, [1, 0, 0])         # sure of both; got haplotype 2; father cannot have passed one


def test_very_deep_reads_stay_finite():
    sim = reads(dz_alt=[530_000, 500_000], dz_depth=[1_000_000, 1_000_000])
    p = two_copy_prob(sim, np.full(2, 0.06), 0.5, 0.1, dz_conc=20_000)
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    assert p[0] > p[1]


def test_sensitivity_at_a_fixed_specificity():
    others = np.arange(100) / 100                              # 0.00 to 0.99: the 98% cutoff is 0.9702
    two_copies = np.array([0.5, 0.96, 0.975, 0.99, 1.0])
    prob = np.r_[others, two_copies]
    affected = np.r_[np.zeros(100, bool), np.ones(5, bool)]
    assert np.isclose(sens_at_spec(prob, affected), 3 / 5)
    assert np.isclose(sens_at_spec(prob, affected, spec=0.5), 1.0)       # cutoff 0.495


def test_two_copy_fetuses_are_found_on_simulated_cases():
    haps, dz = made_up()
    sim = simulate_cases_dz(haps, dz, EVERYONE, 1500, np.random.default_rng(7), positions=POSITIONS,
                            target=TARGET, dz_depth=2000, dz_conc=5000)
    f_hat, prob = call_cases(sim, haps.mean(axis=0))
    affected = sim["copies"] == 2
    same = two_copy_prob(sim, f_hat, prob, dz.mean(), dz_conc=5000)
    diff = two_copy_prob(sim, f_hat, prob, dz.mean(), same_allele=False, dz_conc=5000)
    for p in (same, diff):
        assert np.all((p >= 0) & (p <= 1))
        assert p[affected].mean() > 5 * p[~affected].mean()
    # different alleles are the easier situation: his allele shows up against a background near zero
    assert sens_at_spec(diff, affected) > 0.85
    assert 0.4 < sens_at_spec(same, affected) < sens_at_spec(diff, affected)


# likelihood.py: matching the father's copy to reference haplotypes

def template_people(seed=5):
    """Every haplotype is a copy of one of 8 templates; templates 0 and 1 carry the disease allele."""
    rng = np.random.default_rng(seed)
    templates = (rng.random((8, N_SNPS)) < 0.5).astype(np.int8)
    which = rng.integers(8, size=2 * N_PEOPLE)
    return templates[which], (which < 2).astype(np.int8)


def test_matching_tells_carrier_haplotypes_from_the_rest():
    haps, dz = template_people()
    ref, others = np.arange(100), np.arange(100, 200)          # reference people, and the people cases come from
    sim = simulate_cases_dz(haps, dz, others, 400, np.random.default_rng(6), positions=POSITIONS,
                            target=TARGET, f_range=(0.1, 0.1), depth=200, conc=1e6, crossover_per_mb=0.0)
    ref_rows = np.r_[2 * ref, 2 * ref + 1]
    pf1, pf2 = father_match(sim, sim["f"], haps[ref_rows], dz[ref_rows], np.arange(N_SNPS), prior=0.25)
    assert pf1.shape == pf2.shape == (400,)
    assert np.all((pf1 >= 0) & (pf1 <= 1)) and np.all((pf2 >= 0) & (pf2 <= 1))
    pf = np.where(sim["y"] == 1, pf1, pf2)                     # the answer under the haplotype the fetus truly got
    assert pf[sim["pat_dz"] == 1].mean() > 0.85
    assert pf[sim["pat_dz"] == 0].mean() < 0.1


def test_matching_falls_back_to_the_frequency():
    haps, dz = template_people()
    sim = simulate_cases_dz(haps, dz, EVERYONE, 30, np.random.default_rng(7), positions=POSITIONS, target=TARGET)
    snps, prior = np.arange(20, 40), 0.25
    args = (sim, sim["f"])
    # a huge fallback swamps the reference haplotypes
    for pf in father_match(*args, haps, dz, snps, prior, k=1e12):
        assert np.allclose(pf, prior, atol=1e-6)
    # no reference haplotypes at all
    for pf in father_match(*args, haps[:0], dz[:0], snps, prior):
        assert np.allclose(pf, prior)
    # only carriers, or only non-carriers, in the reference set
    carriers, rest = haps[dz == 1], haps[dz == 0]
    for pf in father_match(*args, carriers, np.ones(len(carriers)), snps, prior, k=0):
        assert np.allclose(pf, 1)
    for pf in father_match(*args, rest, np.zeros(len(rest)), snps, prior, k=0):
        assert np.allclose(pf, 0)
    # with the fallback on, the answer sits between the frequency and what the reference set says
    for pf in father_match(*args, carriers, np.ones(len(carriers)), snps, prior):
        assert np.all((pf > prior) & (pf < 1))
