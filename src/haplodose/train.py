"""Train the network on simulated pregnancies (step 7).

Run it from the repo root, once for each network:

    python -m haplodose.train --network cnn --out results/cnn
    python -m haplodose.train --network gru --out results/gru

Every epoch trains on newly simulated pregnancies from the training people,
so the network never sees the same case twice. It does keep seeing the same
people, which is why validation cases come from other people. The validation
cases are simulated once, and training stops when the loss on them has
stopped improving.

Three checks worth running before trusting a result:

    python -m haplodose.train --check overfit    # can it memorize 32 cases?
    python -m haplodose.train --check shuffle    # shuffled labels: validation accuracy should be 50%

and the learning curve (learning_curve.png in --out), which is drawn after
every run.
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from haplodose.features import F_SCALE, depth_scale, make_features
from haplodose.likelihood import call_cases, call_cases_hmm, estimate_f
from haplodose.model import NETWORK_NAMES, build_network, n_parameters, receptive_field
from haplodose.simulate import simulate_mixture


def pick_device(name="auto"):
    """The Mac's GPU ("mps") if there is one, else the CPU."""
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def prepare(sim, q, positions, target, scale):
    """Tensors for a set of simulated cases.

    x: (cases, 6, SNPs) features. fhat: (cases,) fetal fraction from step
    4a, times F_SCALE so that it is near 1 like the other inputs. y: (cases,)
    the label, 1 if the fetus got observed haplotype 1 at the target. The
    true fetal fraction in sim is not used.
    """
    f_hat = estimate_f(sim["alt"], sim["depth"], sim["mat_gt"], q)
    x = make_features(sim, q, positions, target, scale)
    return {"x": torch.from_numpy(x),
            "fhat": torch.from_numpy((F_SCALE * f_hat).astype(np.float32)),
            "y": torch.from_numpy(sim["y"].astype(np.float32))}


def log_loss(prob, y):
    """Mean binary cross-entropy of probabilities against 0/1 labels: the
    loss the network is trained on, so other models can be put on its scale."""
    prob = np.clip(np.asarray(prob, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return float(-(y * np.log(prob) + (1 - y) * np.log1p(-prob)).mean())


def run_epoch(model, data, device, opt=None, batch_size=128):
    """One pass over a set of cases. Returns mean loss and accuracy.

    With an optimizer the model is trained, on batches in a new random
    order. Without one the model is only measured.
    """
    training = opt is not None
    model.train(training)
    loss_fn = nn.BCEWithLogitsLoss()
    x, fhat, y = (data[name].to(device) for name in ("x", "fhat", "y"))
    n = len(y)
    order = torch.randperm(n) if training else torch.arange(n)
    total, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for start in range(0, n, batch_size):
            rows = order[start:start + batch_size].to(device)
            logit = model(x[rows], fhat[rows])               # one log-odds score per case
            loss = loss_fn(logit, y[rows])
            if training:
                opt.zero_grad()                              # clear the last batch's gradients
                loss.backward()                              # gradients of the loss for every weight
                opt.step()                                   # move the weights
            total += loss.item() * len(rows)
            correct += ((logit > 0) == (y[rows] > 0.5)).sum().item()
    return total / n, correct / n


def fit(model, next_train, val, device, max_epochs=60, patience=8, lr=3e-4,
        batch_size=128, verbose=True):
    """Train with early stopping, and leave the best weights in the model.

    next_train: a function that returns the next epoch's training cases (the
    dict from prepare). val: the validation cases, the same every epoch.
    Training stops once the validation loss has gone `patience` epochs
    without a new best. Returns the history: one dict per epoch.
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, since_best, history = float("inf"), None, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        train_loss, _ = run_epoch(model, next_train(), device, opt, batch_size)
        val_loss, val_acc = run_epoch(model, val, device, batch_size=1024)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_accuracy": val_acc, "seconds": time.time() - start})
        if val_loss < best_loss:
            best_loss, since_best = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())   # keep the best weights so far
        else:
            since_best += 1
        if verbose:
            print(f"epoch {epoch:>3}  training loss {train_loss:.4f}  validation loss {val_loss:.4f}  "
                  f"validation accuracy {val_acc:.3f}{'  *' if since_best == 0 else ''}", flush=True)
        if since_best >= patience:
            break
    model.load_state_dict(best_state)
    return history


def predict(model, data, device, batch_size=1024):
    """Probability, for each case, that the fetus got observed haplotype 1."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(data["y"]), batch_size):
            rows = slice(start, start + batch_size)
            out.append(torch.sigmoid(model(data["x"][rows].to(device), data["fhat"][rows].to(device))).cpu())
    return torch.cat(out).numpy()


def overfit_one_batch(model, data, device, steps=400, lr=3e-3, n=32):
    """Train on the same 32 cases over and over. Returns the final loss.

    The loss should fall near 0. If the network cannot memorize 32 cases,
    there is a bug in the model, the features, or the loop.
    """
    batch = {name: data[name][:n] for name in ("x", "fhat", "y")}
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss, _ = run_epoch(model, batch, device, opt, batch_size=n)
    return loss


def plot_history(history, path, baselines=None):
    """Learning curve: training and validation loss by epoch.

    baselines: {label: validation loss} for other models, drawn as dashed
    gray lines so the network's curve can be read against them. The first
    epoch's training loss is usually far above everything else, so the axis
    is cut just above the rest and that value is written at the top.
    """
    import matplotlib
    matplotlib.use("Agg")                                    # draw to a file; no window needed
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, quiet, grid = "#191919", "#666666", "#e6e6e6"
    baselines = baselines or {}
    epochs = [h["epoch"] for h in history]
    best = min(history, key=lambda h: h["val_loss"])
    later = history[1:] if len(history) > 3 else history     # leave epoch 1 out when setting the axis
    shown = [h[key] for h in later for key in ("train_loss", "val_loss")] + list(baselines.values())
    low, high = min(shown + [best["val_loss"]]), max(shown)
    pad = 0.15 * (high - low) or 0.01
    top = high + 2 * pad

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    series = (("train_loss", "Training cases (new every epoch)", "#257de0"),
              ("val_loss", "Validation cases (fixed)", "#f47230"))
    for key, label, color in series:
        ax.plot(epochs, [h[key] for h in history], color=color, linewidth=2, label=label,
                solid_capstyle="round")
    ax.plot([best["epoch"]], [best["val_loss"]], "o", color="#f47230", markersize=8,
            markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.annotate(f"best validation loss (dot): {best['val_loss']:.3f}, at epoch {best['epoch']}", (1, 1),
                xycoords="axes fraction", xytext=(-4, -4), textcoords="offset points", ha="right", va="top",
                color=ink, fontsize=9)
    for label, value in baselines.items():
        above = value >= best["val_loss"]                    # write each label on the side away from the curves
        ax.axhline(value, color=quiet, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(f"{label}: {value:.3f}", (1, value), xycoords=("axes fraction", "data"),
                    xytext=(-4, 3 if above else -3), textcoords="offset points", ha="right",
                    va="bottom" if above else "top", color=quiet, fontsize=9)
    off_top = [(h["epoch"], h["train_loss"]) for h in history if h["train_loss"] > top]
    if off_top:
        epoch, value = off_top[0]
        ax.annotate(f"epoch {epoch}: {value:.3f}", (epoch, top), xytext=(14, -4), textcoords="offset points",
                    ha="left", va="top", color=quiet, fontsize=9)
    ax.set_ylim(low - pad, top)
    ax.set_xlim(0.5, len(history) + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Epoch", color=quiet)
    ax.set_ylabel("Loss (binary cross-entropy)", color=quiet)
    ax.set_title("Learning curve", loc="left", color=ink, fontsize=12, pad=30)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=quiet, length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, labelcolor=quiet,
              fontsize=9, handlelength=1.6, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the haplotype network on simulated pregnancies.")
    parser.add_argument("--prefix", default="data/hbb", help="files written by data.py")
    parser.add_argument("--out", default="results/cnn", help="folder for the model, history, and figure")
    parser.add_argument("--epochs", type=int, default=60, help="most epochs to run")
    parser.add_argument("--patience", type=int, default=8, help="epochs without a new best before stopping")
    parser.add_argument("--cases", type=int, default=20_000, help="new training cases per epoch")
    parser.add_argument("--val-cases", type=int, default=5_000)
    parser.add_argument("--network", default="cnn", choices=("cnn", "gru"),
                        help="cnn: convolutions, then an average over the SNPs. gru: recurrent, read at the target SNP")
    parser.add_argument("--lr", type=float, default=None,
                        help="learning rate. Left out: 3e-4 for cnn (at 1e-3 its validation loss jumped around "
                             "from epoch to epoch) and 1e-3 for gru")
    parser.add_argument("--hidden", type=int, default=48, help="gru: size of each pass's running summary")
    parser.add_argument("--width", type=int, default=32, help="filters per layer")
    parser.add_argument("--dilations", default="1,2,4", help="spacing of each layer's taps")
    parser.add_argument("--readout", default="mean", choices=("mean", "target"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto", help="auto, cpu, or mps")
    parser.add_argument("--regions", nargs="+", default=None, metavar="REGION",
                        help="train and validate on people from these regions only, for example EUR "
                             "(the population-shift test of step 9). Left out: everyone")
    parser.add_argument("--check", choices=("overfit", "shuffle"), help="run one of the checks instead")
    args = parser.parse_args()

    from haplodose.data import load_haplotypes, regions_of
    from haplodose.simulate import load_panel

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)                   # training cases
    val_rng = np.random.default_rng(args.seed + 1_000)       # validation cases: their own stream
    device = pick_device(args.device)
    dilations = tuple(int(d) for d in args.dilations.split(","))

    _, sample_ids, all_haps = load_haplotypes(args.prefix)
    columns, positions, target, sets = load_panel(args.prefix)
    if args.regions:                                         # keep only the training and validation people from these regions
        chosen = np.isin(regions_of(args.prefix, sample_ids), args.regions)
        sets = {name: people[chosen[people]] for name, people in sets.items()}
        print(f"regions {args.regions}: {len(sets['train'])} training people, {len(sets['val'])} validation people")
    haps = all_haps[:, columns]                              # panel SNPs only
    tr = sets["train"]
    q = haps[np.r_[2 * tr, 2 * tr + 1]].mean(axis=0)         # ALT frequency from training people only

    def simulate(people, n, generator):                      # f 2% to 10%; switch rate 0, 0.001, or 0.003 per case
        return simulate_mixture(haps, people, n, generator, positions=positions, target=target)

    first = simulate(tr, args.cases, rng)
    scale = depth_scale(first)                               # scaling from training cases only
    val_sim = simulate(sets["val"], args.val_cases, val_rng)
    val = prepare(val_sim, q, positions, target, scale)
    lr = args.lr if args.lr is not None else {"cnn": 3e-4, "gru": 1e-3}[args.network]
    config = {"network": args.network, "n_channels": int(val["x"].shape[1]), "target": int(target),
              "depth_scale": list(scale), "seed": args.seed, "cases_per_epoch": args.cases, "lr": lr,
              "regions": args.regions}                       # None: trained on people from every region
    if args.network == "cnn":
        config.update(width=args.width, dilations=list(dilations), readout=args.readout)
        shape = f"each output sees {receptive_field(9, dilations)} SNPs; readout {args.readout}"
    else:
        config.update(hidden=args.hidden)
        shape = "reads the SNPs from both ends; readout at the target SNP"
    model = build_network(config)
    print(f"{NETWORK_NAMES[args.network]}: {n_parameters(model):,} weights; {shape}; device {device}")

    if args.check == "overfit":
        loss = overfit_one_batch(model, prepare(first, q, positions, target, scale), device)
        print(f"loss after training on 32 cases only: {loss:.4f} (should be near 0)")
        return

    pending = [first]

    def next_train():
        sim = pending.pop() if pending else simulate(tr, args.cases, rng)
        data = prepare(sim, q, positions, target, scale)
        if args.check == "shuffle":                          # break the link between reads and labels
            data["y"] = data["y"][torch.randperm(len(data["y"]))]
        return data

    history = fit(model, next_train, val, device, args.epochs, args.patience, lr)

    # The same validation cases through step 4b and the step 4e HMM, on the network's loss scale
    y = val_sim["y"]
    _, prob_4b = call_cases(val_sim, q)
    _, prob_hmm, rate = call_cases_hmm(val_sim, q, positions, target)
    prob_net = predict(model, val, device)
    scores = {"network": prob_net, "step 4b": prob_4b, f"HMM (switch rate {rate})": prob_hmm}
    print("on the validation cases:")
    for name, prob in scores.items():
        print(f"  {name:>26}  loss {log_loss(prob, y):.4f}  accuracy {np.mean((prob > 0.5) == (y == 1)):.4f}")
    if args.check == "shuffle":
        print("labels were shuffled in training: validation accuracy should be near 0.50")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    config["validation"] = {name: {"loss": log_loss(prob, y),
                                   "accuracy": float(np.mean((prob > 0.5) == (y == 1)))}
                            for name, prob in scores.items()}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    with open(out / "history.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, out / "learning_curve.png",
                 {"Step 4b": log_loss(prob_4b, y), "HMM": log_loss(prob_hmm, y)})
    print(f"saved model.pt, config.json, history.csv, and learning_curve.png in {out}/")


if __name__ == "__main__":
    main()
