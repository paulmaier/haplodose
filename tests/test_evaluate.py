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


def test_every_model_is_scored_on_the_same_cases(tmp_path):
    """Two saved networks, one of each kind, plus the two formula models."""
    import json

    import torch

    from haplodose.evaluate import load_network, model_probs
    from haplodose.features import depth_scale
    from haplodose.model import build_network
    from haplodose.simulate import simulate_cases

    haps = made_up_haps()
    positions, target = np.arange(80) * 10_000, 40
    sim = simulate_cases(haps, np.arange(120), 30, np.random.default_rng(1), positions=positions, target=target)
    scale = list(depth_scale(sim))
    settings = {"cnn": {"n_channels": 6, "width": 8, "dilations": [1, 2], "readout": "mean"},
                "gru": {"network": "gru", "n_channels": 6, "hidden": 8}}
    networks = []
    for kind, config in settings.items():
        config.update(target=target, depth_scale=scale, seed=1)
        folder = tmp_path / kind
        folder.mkdir()
        torch.manual_seed(0)
        torch.save(build_network(config).state_dict(), folder / "model.pt")
        (folder / "config.json").write_text(json.dumps(config))
        networks.append(load_network(folder, torch.device("cpu")))
    assert [name for name, _, _ in networks] == ["Convolutional network", "Recurrent network"]
    probs, f_hat, father = model_probs(sim, haps.mean(axis=0), positions, target, networks, torch.device("cpu"), 0.002)
    assert list(probs) == ["Step 4b", "HMM", "Convolutional network", "Recurrent network"]
    assert all(p.shape == (30,) and np.all((p >= 0) & (p <= 1)) for p in probs.values())
    assert f_hat.shape == (30,) and father is None
    # with a reference set, the model of both parents joins in and brings the father's side
    reference = {"ref_haps": haps[200:], "ref_dz": np.zeros(40), "prior": 0.1, "jump_per_mb": 3.0}
    probs, _, father = model_probs(sim, haps.mean(axis=0), positions, target, networks, torch.device("cpu"), 0.002,
                                   reference)
    assert list(probs) == ["Step 4b", "HMM", "Both parents", "Convolutional network", "Recurrent network"]
    assert np.all((probs["Both parents"] >= 0) & (probs["Both parents"] <= 1))
    assert set(father) == {"both", "gain"} and len(father["both"]) == 2 and father["both"][0].shape == (30,)
    # and with the typical gain of families the reference set fits, the fit check is applied
    from haplodose.joint import typical_gain
    reference["typical_gain"] = typical_gain(f_hat, father["gain"])
    _, _, father = model_probs(sim, haps.mean(axis=0), positions, target, networks, torch.device("cpu"), 0.002,
                               reference)
    assert set(father) == {"both", "gain", "trust", "checked"}
    assert np.all((father["trust"] >= 0) & (father["trust"] <= 1))
    for raw, checked in zip(father["both"], father["checked"]):       # each chance sits between the model's and the frequency
        assert np.all(np.abs(checked - 0.1) <= np.abs(raw - 0.1) + 1e-12)


def test_figures_are_drawn_for_five_models(tmp_path):
    from haplodose.evaluate import plot_calls, plot_reliability
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    rate = np.repeat([0.0, 0.003], 1000)
    names = ("Step 4b", "HMM", "Both parents", "Convolutional network", "Recurrent network")
    probs = {name: np.clip(0.5 + (y - 0.5) * rng.uniform(0.2, 1.0, 2000) + rng.normal(0, 0.2, 2000), 0, 1) for name in names}
    plot_reliability(probs, y, rate, tmp_path / "reliability.png")
    plot_calls(probs, y, rate, tmp_path / "calls.png")
    assert (tmp_path / "reliability.png").stat().st_size > 10_000 and (tmp_path / "calls.png").stat().st_size > 10_000
