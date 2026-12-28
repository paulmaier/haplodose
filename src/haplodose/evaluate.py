"""Compare the models on test people (step 8).

Run it from the repo root, after train.py:

    python -m haplodose.evaluate --networks results/cnn results/gru --out results/eval

Every model answers the same question, whether the fetus got the mother's
observed haplotype 1 at the target: step 4b (no flips allowed), the step 4e
HMM, the step 4f model of both parents, and each trained network. The model
of both parents also answers the father's side, which goes into the
two-copy table, without and with the check on how well the reference set
fits each family (joint.py).

Everything that needed tuning was tuned on validation people: the networks'
weights, the HMM's switch rate, the father's jump rate, the typical gain that
the fit check compares each family with, and one temperature per model. The test
cases come from test people and are simulated from --seed. Each time a model
was added after test results had been seen, the comparison moved to new test
cases: seed 8 for the first three models, seed 9 when the recurrent network
joined, seed 10 with the model of both parents, and seed 12 (now the default)
with the fit check. (Seed 11 went to shift.py.)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from haplodose.features import F_SCALE, make_features
from haplodose.joint import (estimate_jump_rate, joint_prob, reference_gain, toward_frequency, trust,
                             typical_gain)
from haplodose.likelihood import (estimate_f, estimate_switch_rate, father_match, haplotype_prob,
                                  haplotype_prob_hmm, sens_at_spec, two_copy_prob)
from haplodose.model import NETWORK_NAMES, build_network
from haplodose.simulate import (STAND_IN, allele_at, simulate_cases, simulate_cases_dz,
                                simulate_mixture)
from haplodose.train import log_loss, pick_device, predict

CLASSICAL = ("Step 4b", "HMM", "Both parents")           # the models that are formulas; networks follow them
# One color per model, whichever models are shown. Step 4b, the baseline, is gray, and the model of both
# parents is near-black. The three hues and the two neutrals stay apart in every pair, also with red-green
# color blindness (checked), which no fourth hue of the palette did. Networks are dashed as well, and each
# model has its own marker.
COLORS = {"Step 4b": "#666666", "HMM": "#f47230", "Both parents": "#191919",
          "Convolutional network": "#00b894", "Recurrent network": "#257de0"}
DASH = {"Convolutional network": (0, (5, 2)), "Recurrent network": (0, (5, 2))}
MARKER = {"Step 4b": "o", "HMM": "s", "Both parents": "v", "Convolutional network": "^", "Recurrent network": "D"}
F_VALUES = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
SWITCH_RATES = (0.0, 0.003)


# Scores

def brier(prob, y):
    """Mean squared gap between the probability and the 0/1 outcome."""
    return float(np.mean((np.asarray(prob, float) - np.asarray(y, float)) ** 2))


def reliability(prob, y, bins=10):
    """Are the probabilities honest? Cases are grouped into `bins` equal
    slices of predicted probability. Returns, per slice, the mean predicted
    probability, the observed share with y = 1, and the number of cases
    (NaN where a slice is empty). For a calibrated model the first two match.
    """
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    which = np.minimum((prob * bins).astype(int), bins - 1)          # slice of each case; 1.0 goes in the last
    count = np.bincount(which, minlength=bins).astype(float)
    with np.errstate(invalid="ignore"):
        predicted = np.bincount(which, weights=prob, minlength=bins) / count
        observed = np.bincount(which, weights=y, minlength=bins) / count
    return predicted, observed, count


def ece(prob, y, bins=10):
    """Expected calibration error: the gap between predicted and observed in
    each slice of reliability(), averaged with each slice's share of cases."""
    predicted, observed, count = reliability(prob, y, bins)
    used = count > 0
    return float(np.sum(count[used] / count.sum() * np.abs(predicted[used] - observed[used])))


def _logit(prob):
    prob = np.clip(np.asarray(prob, float), 1e-12, 1 - 1e-12)
    return np.log(prob) - np.log1p(-prob)


def apply_temperature(prob, temperature):
    """Divide the log-odds by one number. Above 1 it pulls probabilities
    toward 1/2 (less sure); below 1 it pushes them out. The order of the
    cases, and so the accuracy, does not change."""
    return 1 / (1 + np.exp(-_logit(prob) / temperature))


def fit_temperature(prob, y, grid=np.exp(np.linspace(np.log(0.2), np.log(20), 300))):
    """The temperature that gives the lowest log loss on these cases. Fit it
    on validation cases, then apply it unchanged to test cases."""
    losses = [log_loss(apply_temperature(prob, t), y) for t in grid]
    return float(grid[int(np.argmin(losses))])


def _sure_first(prob):
    """Case order from the most confident call to the least."""
    return np.argsort(-np.abs(np.asarray(prob, float) - 0.5), kind="stable")


def accuracy_at_call_rate(prob, y, rate, weights=None, order=None):
    """Accuracy among the `rate` share of cases the model is most sure of.

    Comparing models at one call rate is the fair test: a model can look
    accurate at its own threshold by declining the hard cases. weights (one
    per case) are for the bootstrap; order saves re-sorting there.
    """
    prob, y = np.asarray(prob, float), np.asarray(y)
    order = _sure_first(prob) if order is None else order
    w = np.ones(len(prob)) if weights is None else np.asarray(weights, float)[order]
    correct = ((prob > 0.5) == (y == 1))[order]
    cum = np.cumsum(w)
    if cum[-1] == 0 or rate <= 0:
        return np.nan
    k = min(int(np.searchsorted(cum, rate * cum[-1])) + 1, len(cum))    # cases needed to reach the rate
    return float(np.sum(w[:k] * correct[:k]) / cum[k - 1])


def calls_curve(prob, y):
    """Accuracy among calls at every call rate, most confident cases first.
    Returns call rate and accuracy, one point per case."""
    order = _sure_first(prob)
    correct = ((np.asarray(prob) > 0.5) == (np.asarray(y) == 1))[order]
    n = np.arange(1, len(correct) + 1)
    return n / len(correct), np.cumsum(correct) / n


def summarize(prob, y, threshold=0.99):
    """The scores reported for one model on one set of cases."""
    prob, y = np.asarray(prob, float), np.asarray(y)
    correct = (prob > 0.5) == (y == 1)
    called = (prob > threshold) | (prob < 1 - threshold)
    return {"n": int(len(y)), "accuracy": float(correct.mean()), "loss": log_loss(prob, y),
            "brier": brier(prob, y), "ece": ece(prob, y), "call_rate": float(called.mean()),
            "accuracy_called": float(correct[called].mean()) if called.any() else float("nan"),
            "wrong_confident": int((called & ~correct).sum())}


def mother_weights(mom, n_boot, rng):
    """Bootstrap by mother: (n_boot, n_cases) weights.

    Cases that share a mother are not independent, so mothers are resampled,
    with replacement, and each one brings all of her cases. A case's weight
    is how many times its mother was drawn.
    """
    _, index = np.unique(mom, return_inverse=True)                      # each case's mother, numbered from 0
    n_mothers = index.max() + 1
    draws = rng.multinomial(n_mothers, np.full(n_mothers, 1 / n_mothers), size=n_boot)
    return draws[:, index]


def interval(values, level=0.95):
    """The middle `level` of the bootstrap values: (low, high)."""
    tail = (1 - level) / 2
    low, high = np.nanquantile(np.asarray(values, float), [tail, 1 - tail])
    return float(low), float(high)


# The three models on one set of cases

def load_network(folder, device):
    """A trained network from the folder train.py wrote: its name for
    tables and figures, the network itself, and its settings."""
    config = json.loads((Path(folder) / "config.json").read_text())
    model = build_network(config)
    model.load_state_dict(torch.load(Path(folder) / "model.pt", map_location="cpu"))
    return NETWORK_NAMES[config.get("network", "cnn")], model.to(device), config


def model_probs(sim, q, positions, target, networks, device, switch_rate, reference=None):
    """Each model's probability that the fetus got observed haplotype 1.

    networks: a list of (name, network, settings) from load_network.
    switch_rate is the HMM's, estimated beforehand on validation cases.
    reference: what the model of both parents needs, as a dict: ref_haps
    (K, S), ref_dz (K,), prior, and jump_per_mb. Left out, that model is
    skipped. With typical_gain in it as well (from joint.typical_gain, on
    validation cases), the fit check is applied.

    Returns {model name: (n_cases,) probabilities}, the formulas first;
    f_hat; and the father's side from the model of both parents, or None
    without a reference. The father's side is a dict:
      both     (pf1, pf2), his chance of having passed a disease allele if
               the fetus got the mother's haplotype 1, and if it got her
               haplotype 2
      gain     how much the reference haplotypes help explain each case's
               reads (joint.reference_gain)
      trust    with typical_gain: the weight, 0 to 1, that the reference
               set's answer gets for each case
      checked  with typical_gain: (pf1, pf2) moved toward the allele's
               frequency by that weight
    """
    reads = (sim["alt"], sim["depth"], sim["mat_gt"], sim["obs_h1"])
    f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q)      # step 4a, shared by every model
    probs = {"Step 4b": haplotype_prob(*reads, q, f_hat),
             "HMM": haplotype_prob_hmm(*reads, q, f_hat, positions, target, switch_rate)[0]}
    father = None
    if reference is not None:
        both, pf1, pf2, loglik = joint_prob(sim, f_hat, reference["ref_haps"], reference["ref_dz"], positions, target,
                                            reference["prior"], switch_rate, reference["jump_per_mb"])
        probs["Both parents"] = both
        father = {"both": (pf1, pf2),
                  "gain": reference_gain(sim, f_hat, reference["ref_haps"], positions, target, switch_rate,
                                         reference["jump_per_mb"], loglik)}
        if "typical_gain" in reference:                                 # the fit check
            father["trust"] = trust(father["gain"], f_hat, reference["typical_gain"])
            father["checked"] = tuple(toward_frequency(pf, reference["prior"], father["trust"]) for pf in (pf1, pf2))
    for name, model, config in networks:
        x = make_features(sim, q, positions, target, tuple(config["depth_scale"]))   # each network's own scaling
        data = {"x": torch.from_numpy(x), "fhat": torch.from_numpy((F_SCALE * f_hat).astype(np.float32)),
                "y": torch.zeros(len(f_hat))}
        probs[name] = predict(model, data, device).astype(float)
    return probs, f_hat, father


def simulate_test(haps, people, rng, positions, target, n_each=1000,
                  f_values=F_VALUES, switch_rates=SWITCH_RATES):
    """The test cases: n_each at every fetal fraction and switch rate.
    Returns the dict from simulate_cases plus f_set and switch_rate, one
    value per case."""
    parts = []
    for rate in switch_rates:
        for f in f_values:
            part = simulate_cases(haps, people, n_each, rng, positions=positions, target=target,
                                  f_range=(f, f), switch_rate=rate)
            part["f_set"], part["switch_rate"] = np.full(n_each, f), np.full(n_each, float(rate))
            parts.append(part)
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


# Figures

def _style(ax):
    quiet, grid = "#666666", "#e6e6e6"
    ax.grid(color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=quiet, length=0)


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(0.06, 0.93),
               ncol=len(labels), labelcolor="#666666", fontsize=9, handlelength=1.6, columnspacing=1.6)


def plot_reliability(probs, y, switch_rate, path, min_cases=25):
    """Predicted probability against the observed share, one panel per
    switch rate. A calibrated model sits on the diagonal."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, quiet = "#191919", "#666666"
    rates = np.unique(switch_rate)
    fig, axes = plt.subplots(1, len(rates), figsize=(4.3 * len(rates), 4.9), dpi=150, sharey=True, squeeze=False)
    for ax, rate in zip(axes[0], rates):
        rows = switch_rate == rate
        ax.plot([0, 1], [0, 1], color=quiet, linewidth=1, linestyle=(0, (4, 3)), zorder=1,
                label="Calibrated (the diagonal)")
        for name in probs:
            predicted, observed, count = reliability(probs[name][rows], y[rows])
            keep = count >= min_cases                                   # too few cases to place a point
            ax.plot(predicted[keep], observed[keep], color=COLORS[name], linewidth=2, linestyle=DASH.get(name, "-"),
                    marker=MARKER[name], markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.set_title(f"Switch rate {rate:g}", loc="left", color=ink, fontsize=10)
        ax.set_xlabel("Predicted probability of haplotype 1", color=quiet)
        ax.set_xlim(-0.02, 1.02), ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        _style(ax)
    axes[0][0].set_ylabel("Observed share that got haplotype 1", color=quiet)
    fig.suptitle("Are the probabilities honest? Test cases", x=0.065, ha="left", color=ink, fontsize=12)
    _legend(fig, axes[0][0])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def plot_calls(probs, y, switch_rate, path, threshold=0.99):
    """Accuracy among calls against the share of cases called, most
    confident first, one panel per switch rate. The dot is where each
    model's own 0.99 threshold puts it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, quiet = "#191919", "#666666"
    rates = np.unique(switch_rate)
    fig, axes = plt.subplots(1, len(rates), figsize=(4.3 * len(rates), 4.6), dpi=150, sharey=True, squeeze=False)
    floor = 1.0
    for ax, rate in zip(axes[0], rates):
        rows = switch_rate == rate
        for name in probs:
            p = probs[name][rows]
            called, accuracy = calls_curve(p, y[rows])
            show = called >= 0.05                                       # the first few cases are all noise
            ax.plot(called[show], accuracy[show], color=COLORS[name], linewidth=2, linestyle=DASH.get(name, "-"),
                    label=name)
            s = summarize(p, y[rows], threshold)
            if s["call_rate"] >= 0.05:
                ax.plot([s["call_rate"]], [s["accuracy_called"]], MARKER[name], color=COLORS[name], markersize=8,
                        markeredgecolor="white", markeredgewidth=2, zorder=3)
            floor = min(floor, accuracy[show].min())
        ax.axhline(threshold, color=quiet, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.set_title(f"Switch rate {rate:g}", loc="left", color=ink, fontsize=10)
        ax.set_xlabel("Share of cases called (most confident first)", color=quiet)
        ax.set_xlim(0, 1.02)
        _style(ax)
    axes[0][0].set_ylim(floor - 0.01, 1.004)
    axes[0][0].set_ylabel("Accuracy among calls", color=quiet)
    axes[0][0].annotate("0.99 promised", (0.02, threshold), xytext=(0, -4), textcoords="offset points",
                        va="top", color=quiet, fontsize=9)
    fig.suptitle("Accuracy among calls at every call rate. Markers: each model's own 0.99 threshold",
                 x=0.065, ha="left", color=ink, fontsize=12)
    _legend(fig, axes[0][0])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


# The run

def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare step 4b, the HMM, the model of both parents, and the trained networks on test people.")
    parser.add_argument("--prefix", default="data/hbb", help="files written by data.py")
    parser.add_argument("--networks", nargs="+", default=["results/cnn", "results/gru"],
                        help="folders written by train.py, one per trained network")
    parser.add_argument("--out", default="results/eval")
    parser.add_argument("--cases", type=int, default=1000, help="test cases per fetal fraction and switch rate")
    parser.add_argument("--dz-cases", type=int, default=20_000, help="cases per setting for the two-copy test")
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap resamples of mothers")
    parser.add_argument("--seed", type=int, default=12, help="test cases; 8 to 11 were used for earlier runs")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from haplodose.data import load_haplotypes
    from haplodose.simulate import load_panel

    device = pick_device(args.device)
    rng = np.random.default_rng(args.seed)
    all_positions, _, all_haps = load_haplotypes(args.prefix)
    columns, positions, target, sets = load_panel(args.prefix)
    haps = all_haps[:, columns]
    tr = sets["train"]
    train_rows = np.r_[2 * tr, 2 * tr + 1]
    q = haps[train_rows].mean(axis=0)                        # ALT frequency from training people only
    networks = [load_network(folder, device) for folder in args.networks]
    models = CLASSICAL + tuple(name for name, _, _ in networks)      # the order used in every table and figure
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Tuning, on validation people only: the HMM's switch rate and one temperature per model
    val = simulate_mixture(haps, sets["val"], 5000, np.random.default_rng(networks[0][2]["seed"] + 1000),
                           positions=positions, target=target)       # the cases train.py validated on
    f_val = estimate_f(val["alt"], val["depth"], val["mat_gt"], q)
    hmm_rate = estimate_switch_rate(val["alt"], val["depth"], val["mat_gt"], val["obs_h1"], q, f_val,
                                    positions, target)
    dz = allele_at(all_haps, all_positions)                  # the stand-in for a disease allele, 0/1 per haplotype
    prior = float(dz[train_rows].mean())
    some = {name: val[name][:2000] for name in ("alt", "depth", "mat_gt", "obs_h1")}    # enough to place the jump rate
    jump_rate = estimate_jump_rate(some, f_val[:2000], haps[train_rows], positions, target, hmm_rate)
    reference = {"ref_haps": haps[train_rows], "ref_dz": dz[train_rows], "prior": prior, "jump_per_mb": jump_rate}
    val_probs, _, val_father = model_probs(val, q, positions, target, networks, device, hmm_rate, reference)
    reference["typical_gain"] = typical_gain(f_val, val_father["gain"])   # for the fit check: what a family the reference set fits looks like
    temperature = {name: fit_temperature(val_probs[name], val["y"]) for name in models}
    print(f"tuned on validation cases: HMM switch rate {hmm_rate}; father's jump rate {jump_rate:g} per Mb; "
          "temperatures " + ", ".join(f"{name} {temperature[name]:.2f}" for name in models))

    # 2. Test people: 1,000 cases at each fetal fraction and switch rate
    test = simulate_test(haps, sets["test"], rng, positions, target, args.cases)
    probs, _, _ = model_probs(test, q, positions, target, networks, device, hmm_rate, reference)
    scaled = {name: apply_temperature(probs[name], temperature[name]) for name in models}
    y, rate_of, f_of = test["y"], test["switch_rate"], test["f_set"]
    weights = mother_weights(test["mom"], args.boot, rng)
    print(f"{len(y):,} test cases from {len(np.unique(test['mom']))} mothers")

    overall, by_f = [], []
    for rate in SWITCH_RATES:
        rows = rate_of == rate
        target_rate = summarize(probs["Step 4b"][rows], y[rows])["call_rate"]      # step 4b's own call rate
        for name in models:
            p, p_scaled = probs[name][rows], scaled[name][rows]
            s = summarize(p, y[rows])
            order = _sure_first(p)
            matched = [accuracy_at_call_rate(p, y[rows], target_rate, w[rows], order) for w in weights]
            gap = []                                                    # loss above the HMM's, on the same resampled mothers
            if name != "HMM":
                per_case = lambda pr: -(y[rows] * np.log(np.clip(pr, 1e-7, 1)) + (1 - y[rows]) * np.log(np.clip(1 - pr, 1e-7, 1)))
                diff = per_case(scaled[name][rows]) - per_case(scaled["HMM"][rows])
                gap = (weights[:, rows] * diff).sum(axis=1) / weights[:, rows].sum(axis=1)
            low, high = interval(matched)
            overall.append({"switch_rate": rate, "model": name, **s,
                            "matched_call_rate": target_rate,
                            "accuracy_matched": accuracy_at_call_rate(p, y[rows], target_rate),
                            "accuracy_matched_low": low, "accuracy_matched_high": high,
                            "temperature": temperature[name], "loss_scaled": log_loss(p_scaled, y[rows]),
                            "ece_scaled": ece(p_scaled, y[rows]),
                            "call_rate_scaled": summarize(p_scaled, y[rows])["call_rate"],
                            "wrong_confident_scaled": summarize(p_scaled, y[rows])["wrong_confident"],
                            "loss_scaled_minus_hmm": float(np.mean(diff)) if name != "HMM" else 0.0,
                            "loss_gap_low": interval(gap)[0] if name != "HMM" else 0.0,
                            "loss_gap_high": interval(gap)[1] if name != "HMM" else 0.0})
        for f in F_VALUES:
            cell = rows & (f_of == f)
            cell_rate = summarize(probs["Step 4b"][cell], y[cell])["call_rate"]
            for name in models:
                s = summarize(probs[name][cell], y[cell])
                by_f.append({"switch_rate": rate, "f": f, "model": name, **s, "matched_call_rate": cell_rate,
                             "accuracy_matched": accuracy_at_call_rate(probs[name][cell], y[cell], cell_rate),
                             "loss_scaled": log_loss(scaled[name][cell], y[cell])})

    # 3. Two copies of the disease allele: each model's haplotype 1 probability in step 4d's calculation
    near = np.flatnonzero(np.abs(positions - STAND_IN) <= 100_000)    # father_match's window
    two_copy = []
    for dz_depth, dz_conc in ((60, 300), (2000, 5000)):
        for rate in SWITCH_RATES:
            sim = simulate_cases_dz(haps, dz, sets["test"], args.dz_cases, rng, positions=positions, target=target,
                                    dz_depth=dz_depth, dz_conc=dz_conc, switch_rate=rate)
            p_dz, f_hat, father = model_probs(sim, q, positions, target, networks, device, hmm_rate, reference)
            affected = sim["copies"] == 2
            window = father_match(sim, f_hat, haps[train_rows], dz[train_rows], near, prior)
            fathers = (("dosage", (prior, prior)),           # the allele's frequency for every father
                       ("matching", window),                 # step 4d, part 3: one reference haplotype in a 100 kb window
                       ("both", father["both"]),             # step 4f: his copy followed along the whole region
                       ("checked", father["checked"]))       # step 4f with the check on how well the reference set fits
            for name in models:
                ph1 = apply_temperature(p_dz[name], temperature[name])
                found = {f"{allele}_{how}": sens_at_spec(two_copy_prob(sim, f_hat, ph1, a, b, same_allele=same,
                                                                         dz_conc=dz_conc), affected)
                         for allele, same in (("same", True), ("different", False))
                         for how, (a, b) in fathers}
                two_copy.append({"dz_depth": dz_depth, "bias_sd": round(float(np.sqrt(0.25 / (dz_conc + 1))), 3),
                                 "switch_rate": rate, "model": name, "two_copy_cases": int(affected.sum()),
                                 "haplotype_accuracy": float(np.mean((p_dz[name] > 0.5) == (sim["y"] == 1))),
                                 **found, "mean_trust": float(father["trust"].mean())})

    # 4. Save and print
    write_csv(out / "overall.csv", overall)
    write_csv(out / "by_fetal_fraction.csv", by_f)
    write_csv(out / "two_copy.csv", two_copy)
    plot_reliability(probs, y, rate_of, out / "reliability.png")       # as each model comes, before any temperature
    plot_calls(probs, y, rate_of, out / "calls.png")
    (out / "summary.json").write_text(json.dumps(
        {"models": list(models), "hmm_switch_rate": hmm_rate, "jump_per_mb": jump_rate,
         "temperature": temperature, "typical_gain_curve": [float(c) for c in reference["typical_gain"]],
         "seed": args.seed,
         "test_cases": int(len(y)), "test_mothers": int(len(np.unique(test["mom"])))}, indent=2))

    print("\n(T) = after temperature scaling. calls = share with probability above 0.99 or below 0.01; wrong = how many of those are wrong")
    print(f"{'model':<21}  switch  accuracy  loss   loss(T)  ECE    ECE(T)  calls  wrong  calls(T)  wrong(T)  at 4b's call rate (95% CI)")
    for r in overall:
        print(f"{r['model']:<21}  {r['switch_rate']:<6g}  {r['accuracy']:.3f}     {r['loss']:.3f}  {r['loss_scaled']:.3f}    "
              f"{r['ece']:.3f}  {r['ece_scaled']:.3f}   {r['call_rate']:.2f}   {r['wrong_confident']:>4}   "
              f"{r['call_rate_scaled']:.2f}      {r['wrong_confident_scaled']:>4}      "
              f"{r['accuracy_matched']:.4f} ({r['accuracy_matched_low']:.4f} to {r['accuracy_matched_high']:.4f})")
    print("\nloss above the HMM's after temperature scaling (95% CI, mothers resampled):")
    for r in overall:
        if r["model"] != "HMM":
            print(f"  {r['model']:<21} switch {r['switch_rate']:<6g} {r['loss_scaled_minus_hmm']:+.4f} "
                  f"({r['loss_gap_low']:+.4f} to {r['loss_gap_high']:+.4f})")
    print("\ntwo-copy fetuses found at 98% specificity, with each model's temperature-scaled haplotype probability")
    print("father's side four ways: the allele's frequency, window matching (4d), the model of both parents (4f),")
    print("and that model with the check on how well the reference set fits each family")
    print("(same allele: frequency, window, both parents, with the check; different alleles: the same four):")
    for r in two_copy:
        print(f"  reads {r['dz_depth']:>4}  switch {r['switch_rate']:<6g} {r['model']:<21} "
              f"{r['same_dosage']:.3f} {r['same_matching']:.3f} {r['same_both']:.3f} {r['same_checked']:.3f}   "
              f"{r['different_dosage']:.3f} {r['different_matching']:.3f} {r['different_both']:.3f} {r['different_checked']:.3f}"
              f"   (haplotype accuracy {r['haplotype_accuracy']:.3f}; {r['two_copy_cases']} two-copy cases)")
    print(f"\nsaved overall.csv, by_fetal_fraction.csv, two_copy.csv, reliability.png, calls.png, and summary.json in {out}/")


if __name__ == "__main__":
    main()
