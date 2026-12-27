"""Tests for train.py on small made-up data (no real genotypes), on the CPU."""
import numpy as np
import torch

from haplodose.features import depth_scale
from haplodose.model import HaploCNN
from haplodose.simulate import simulate_mixture
from haplodose.train import fit, log_loss, overfit_one_batch, predict, prepare, run_epoch

N_PEOPLE, N_SNPS, TARGET = 200, 120, 60
POSITIONS = np.arange(N_SNPS) * 8_000
CPU = torch.device("cpu")


def made_up(n, seed, people=np.arange(N_PEOPLE), **kwargs):
    rng = np.random.default_rng(0)
    alt_freq = rng.uniform(0.1, 0.9, N_SNPS)
    haps = (rng.random((2 * N_PEOPLE, N_SNPS)) < alt_freq).astype(np.int8)
    q = haps.mean(axis=0)
    sim = simulate_mixture(haps, people, n, np.random.default_rng(seed), positions=POSITIONS,
                           target=TARGET, **kwargs)
    return sim, q


def tensors(n, seed, **kwargs):
    sim, q = made_up(n, seed, **kwargs)
    return prepare(sim, q, POSITIONS, TARGET, depth_scale(sim))


def test_mixture_has_every_switch_rate_and_keeps_rows_together():
    sim, _ = made_up(900, seed=1)
    assert set(np.unique(sim["switch_rate"])) == {0.0, 0.001, 0.003}
    assert all(len(v) == 900 for v in sim.values())
    assert np.all(sim["alt"] <= sim["depth"])               # rows were shuffled as whole cases


def test_prepare_shapes_and_types():
    data = tensors(50, seed=2)
    assert data["x"].shape == (50, 6, N_SNPS) and data["x"].dtype == torch.float32
    assert data["fhat"].shape == data["y"].shape == (50,)
    assert set(data["y"].unique().tolist()) <= {0.0, 1.0}


def test_log_loss():
    assert np.isclose(log_loss([0.5, 0.5], [0, 1]), np.log(2))
    assert log_loss([0.9, 0.1], [1, 0]) < log_loss([0.6, 0.4], [1, 0])
    assert np.isfinite(log_loss([0.0, 1.0], [1, 0]))        # clipped, so a confident miss is large but finite


def test_can_memorize_one_batch():
    torch.manual_seed(0)
    data = tensors(32, seed=3)
    loss = overfit_one_batch(HaploCNN(6), data, CPU, steps=300)
    assert loss < 0.05


def test_training_beats_guessing_and_measuring_changes_nothing():
    torch.manual_seed(0)
    model = HaploCNN(6, width=16)
    val = tensors(600, seed=5, f_range=(0.08, 0.10))
    seeds = iter(range(100, 200))
    history = fit(model, lambda: tensors(1500, seed=next(seeds), f_range=(0.08, 0.10)), val, CPU,
                  max_epochs=6, patience=6, lr=3e-3, verbose=False)
    assert min(h["val_loss"] for h in history) < 0.60       # guessing gives log(2) = 0.693
    before = {k: v.clone() for k, v in model.state_dict().items()}
    loss, acc = run_epoch(model, val, CPU)                  # no optimizer: weights must not move
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert acc > 0.65
    # fit leaves the best weights in the model
    assert np.isclose(loss, min(h["val_loss"] for h in history), atol=1e-5)
    prob = predict(model, val, CPU)
    assert prob.shape == (600,) and np.isclose(log_loss(prob, val["y"].numpy()), loss, atol=1e-4)


def test_early_stopping_stops():
    torch.manual_seed(0)
    model = HaploCNN(6, width=8)
    val = tensors(200, seed=6)
    fixed = tensors(64, seed=7)                              # the same few cases every epoch: it will overfit
    history = fit(model, lambda: fixed, val, CPU, max_epochs=200, patience=3, lr=1e-2, verbose=False)
    assert len(history) < 200
    best = min(range(len(history)), key=lambda i: history[i]["val_loss"])
    assert len(history) - 1 - best == 3                     # stopped 3 epochs after the best one


def test_shuffled_labels_teach_nothing():
    torch.manual_seed(0)
    model = HaploCNN(6, width=16)
    val = tensors(1000, seed=8, f_range=(0.08, 0.10))
    seeds = iter(range(300, 400))

    def shuffled():
        data = tensors(1500, seed=next(seeds), f_range=(0.08, 0.10))
        data["y"] = data["y"][torch.randperm(len(data["y"]))]
        return data

    fit(model, shuffled, val, CPU, max_epochs=4, patience=4, lr=3e-3, verbose=False)
    _, acc = run_epoch(model, val, CPU)
    assert 0.42 < acc < 0.58


def test_learning_curve_is_drawn(tmp_path):
    from haplodose.train import plot_history
    history = [{"epoch": e, "train_loss": 0.7 / e, "val_loss": 0.3 + 0.02 * abs(e - 3)} for e in range(1, 7)]
    path = tmp_path / "curve.png"
    plot_history(history, path, {"Step 4b": 0.35, "HMM": 0.28})
    assert path.stat().st_size > 5_000
    plot_history(history[:2], path)                         # a short run with no other models still draws
    assert path.exists()
