"""Tests for evaluate.py on small made-up numbers (no real genotypes)."""
import numpy as np

from haplodose.evaluate import (accuracy_at_call_rate, apply_temperature, brier, calls_curve, ece,
                                fit_temperature, interval, mother_weights, reliability,
                                simulate_test, summarize)
from haplodose.simulate import one_case, simulate_cases_dz
from haplodose.train import log_loss


def honest_cases(n, seed):
    """Probabilities that are right as often as they say."""
    rng = np.random.default_rng(seed)
    prob = rng.uniform(0, 1, n)
    return prob, (rng.random(n) < prob).astype(int)


def test_brier():
    assert np.isclose(brier([1, 0, 0.5], [1, 0, 1]), 0.25 / 3)


def test_reliability_and_ece_on_honest_and_overconfident_models():
    prob, y = honest_cases(40_000, 1)
    predicted, observed, count = reliability(prob, y)
    assert count.sum() == 40_000 and np.allclose(predicted, observed, atol=0.03)
    assert ece(prob, y) < 0.015
    too_sure = apply_temperature(prob, 0.3)                 # the same order, pushed toward 0 and 1
    assert ece(too_sure, y) > 0.08


def test_reliability_handles_empty_slices_and_one():
    predicted, observed, count = reliability(np.array([0.05, 1.0]), np.array([0, 1]))
    assert count[0] == 1 and count[-1] == 1 and count[1:-1].sum() == 0
    assert np.isnan(predicted[3]) and observed[-1] == 1
    assert np.isclose(ece(np.array([0.05, 1.0]), np.array([0, 1])), 0.025)


def test_temperature_keeps_order_and_is_recovered():
    prob, y = honest_cases(20_000, 2)
    assert np.allclose(apply_temperature(prob, 1.0), prob)
    too_sure = apply_temperature(prob, 0.5)                 # log-odds doubled
    assert np.all(np.argsort(too_sure) == np.argsort(prob))
    t = fit_temperature(too_sure, y)
    assert 1.8 < t < 2.2                                    # dividing by 2 undoes it
    assert log_loss(apply_temperature(too_sure, t), y) < log_loss(too_sure, y)
    assert 0.9 < fit_temperature(prob, y) < 1.1             # an honest model needs none


def test_accuracy_at_call_rate_by_hand():
    prob = np.array([0.99, 0.02, 0.90, 0.60, 0.45])        # sureness order: 0, 1, 2, 3, 4
    y = np.array([1, 0, 0, 1, 1])                           # right, right, wrong, right, wrong
    assert accuracy_at_call_rate(prob, y, 0.4) == 1.0
    assert np.isclose(accuracy_at_call_rate(prob, y, 0.6), 2 / 3)
    assert np.isclose(accuracy_at_call_rate(prob, y, 1.0), 3 / 5)
    # weights: the wrong third case counted three times
    assert np.isclose(accuracy_at_call_rate(prob, y, 1.0, weights=[1, 1, 3, 1, 1]), 3 / 7)
    called, accuracy = calls_curve(prob, y)
    assert np.allclose(called, [0.2, 0.4, 0.6, 0.8, 1.0]) and np.allclose(accuracy, [1, 1, 2 / 3, 3 / 4, 3 / 5])


def test_summarize():
    s = summarize(np.array([0.999, 0.001, 0.995, 0.7]), np.array([1, 0, 0, 1]))
    assert s["n"] == 4 and s["accuracy"] == 0.75 and s["call_rate"] == 0.75
    assert np.isclose(s["accuracy_called"], 2 / 3) and s["wrong_confident"] == 1


def test_mother_weights_resample_whole_mothers():
    mom = np.array([7, 7, 7, 9, 9, 4])
    w = mother_weights(mom, 500, np.random.default_rng(0))
    assert w.shape == (500, 6)
    assert np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 1] == w[:, 2]) and np.all(w[:, 3] == w[:, 4])
    assert np.all(np.stack([w[:, 0], w[:, 3], w[:, 5]]).sum(axis=0) == 3)   # 3 mothers drawn each time
    assert abs(w[:, 5].mean() - 1) < 0.15


def test_interval_is_wider_by_mother_than_by_case():
    rng = np.random.default_rng(1)
    mom = np.repeat(np.arange(40), 25)                      # 40 mothers, 25 cases each
    lean = rng.normal(0, 1, 40)[mom]                        # each mother's cases share a lean
    value = lean + rng.normal(0, 1, 1000)
    by_mother = mother_weights(mom, 800, rng)
    by_case = mother_weights(np.arange(1000), 800, rng)
    width = lambda w: np.diff(interval((w * value).sum(axis=1) / w.sum(axis=1)))[0]
    assert width(by_mother) > 2 * width(by_case)


def made_up_haps(n_people=120, n_snps=80, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((2 * n_people, n_snps)) < rng.uniform(0.2, 0.8, n_snps)).astype(np.int8)


def test_test_set_has_every_fetal_fraction_and_switch_rate():
    haps = made_up_haps()
    sim = simulate_test(haps, np.arange(120), np.random.default_rng(3), np.arange(80) * 10_000, 40,
                        n_each=5, f_values=(0.03, 0.08), switch_rates=(0.0, 0.01))
    assert len(sim["y"]) == 20 and sim["alt"].shape == (20, 80)
    assert sorted(set(zip(sim["f_set"], sim["switch_rate"]))) == [(0.03, 0.0), (0.03, 0.01), (0.08, 0.0), (0.08, 0.01)]
    assert np.allclose(sim["f"], sim["f_set"])
    assert np.all(sim["mom"] != sim["dad"]) and sim["mom"].max() < 120


def test_anchor_keeps_observed_haplotype_1_right_at_the_target():
    haps = made_up_haps(seed=4)
    mh, fh, pos_mb = haps[[0, 1]], haps[[2, 3]], np.arange(80) * 0.01
    for seed in range(30):
        _, _, obs_h1, y = one_case(mh, fh, pos_mb, 40, np.random.default_rng(seed), switch_rate=0.2, anchor=True)
        assert obs_h1[40] == mh[0, 40]                      # it follows her first haplotype at the target
    # with no switch errors, anchoring changes nothing
    plain = one_case(mh, fh, pos_mb, 40, np.random.default_rng(9))
    anchored = one_case(mh, fh, pos_mb, 40, np.random.default_rng(9), anchor=True)
    assert all(np.array_equal(a, b) for a, b in zip(plain, anchored))


def test_disease_cases_with_switch_errors_still_count_copies_right():
    haps = made_up_haps(seed=5)
    dz = (np.random.default_rng(6).random(240) < 0.3).astype(np.int8)
    kwargs = dict(positions=np.arange(80) * 10_000, target=40, f_range=(0.10, 0.10), dz_depth=4000, dz_conc=20_000)
    sim = simulate_cases_dz(haps, dz, np.arange(120), 600, np.random.default_rng(7), switch_rate=0.05, **kwargs)
    assert np.all(sim["copies"] == sim["y"] + sim["pat_dz"])
    share = sim["mom_alt"] / sim["mom_depth"]               # reads at her disease position, deep and nearly unbiased
    assert share[sim["y"] == 1].mean() > 0.49 and share[sim["y"] == 0].mean() < 0.46
    assert np.all(sim["mom"] != sim["dad"])
    # the default is still perfect phase, with the same cases as before the option existed
    a = simulate_cases_dz(haps, dz, np.arange(120), 20, np.random.default_rng(8), **kwargs)
    b = simulate_cases_dz(haps, dz, np.arange(120), 20, np.random.default_rng(8), switch_rate=0.0, **kwargs)
    assert all(np.array_equal(a[k], b[k]) for k in a)
