"""What breaks when the people tested differ from the people the models were built on? (step 9)

Run it from the repo root, after training both networks twice (see train.py's --regions):

    python -m haplodose.train --network cnn --regions EUR --out results/cnn_eur
    python -m haplodose.train --network gru --regions EUR --out results/gru_eur
    python -m haplodose.shift --out results/shift

Three things come from training people: the allele frequencies that steps
4a, 4b, and 4e use, the cases the networks learn from, and the reference
haplotypes that the father's side is matched against. Two set-ups are
compared:

  everyone   all three from training people of every region
  EUR only   all three from European training people only

Both are tuned on their own validation people and then scored on the same
test cases. The test cases are simulated region by region, with both parents
drawn from the test people of one region, so each region's results show how
well a set-up serves families from there.

The father's side is scored four ways: the allele's frequency, window
matching (step 4d), the model of both parents (step 4f), and that model
with the check on how well the reference set fits each family (joint.py).
father_side.csv scores the father's chance directly, on every case:
the average squared difference between the chance given to the father and
what he did (1 if he passed a disease allele, 0 if not). Lower is better.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from haplodose.evaluate import (CLASSICAL, _sure_first, accuracy_at_call_rate, apply_temperature,
                                fit_temperature, interval, load_network, model_probs,
                                mother_weights, summarize)
from haplodose.joint import estimate_jump_rate, typical_gain
from haplodose.likelihood import (estimate_f, estimate_switch_rate, father_match, sens_at_spec,
                                  two_copy_prob)
from haplodose.simulate import (STAND_IN, allele_at, simulate_cases, simulate_cases_dz,
                                simulate_mixture, simulate_reads)
from haplodose.train import log_loss, pick_device

REGIONS = ("AFR", "AMR", "CSA", "EAS", "EUR", "MID")
SWITCH_RATES = (0.0, 0.003)
DZ_SETTINGS = ((60, 300), (2000, 5000))                  # reads and bias (conc) at the disease position
COLORS = {"everyone": "#257de0", "EUR only": "#f47230"}


def with_disease_reads(sim, rng, dz_depth, dz_conc, err=0.002):
    """A copy of disease-allele cases with the reads at the disease position
    drawn again, at another depth and bias. The panel reads do not depend on
    those two, so the cases themselves are simulated only once."""
    out = dict(sim)
    n = len(sim["f"])
    for name, mat, fet in (("dz", 1, sim["copies"]),     # same allele: one position, where the mother has one copy
                           ("mom", 1, sim["y"]),         # different alleles: her position
                           ("dad", 0, sim["pat_dz"])):   # and his, where she has no copy
        out[f"{name}_depth"], out[f"{name}_alt"] = simulate_reads(
            sim["f"], np.full(n, mat), np.asarray(fet), rng, dz_depth, err, dz_conc)   # one "SNP" per case
    return out


def resampled_by_mother(mom, n_boot, rng):
    """Bootstrap by mother, as row numbers: each resample lists the cases of
    the mothers drawn, a mother drawn twice appearing twice."""
    mothers, index = np.unique(mom, return_inverse=True)
    cases_of = [np.flatnonzero(index == m) for m in range(len(mothers))]
    for _ in range(n_boot):
        yield np.concatenate([cases_of[m] for m in rng.integers(len(mothers), size=len(mothers))])


def build_setup(name, train, val, folders, haps, dz, positions, target, device):
    """Everything one set-up derives from its own training and validation
    people: allele frequencies, networks, reference haplotypes, and the
    settings tuned on validation cases."""
    rows = np.r_[2 * train, 2 * train + 1]
    q = haps[rows].mean(axis=0)
    networks = [load_network(folder, device) for folder in folders]
    val_sim = simulate_mixture(haps, val, 5000, np.random.default_rng(networks[0][2]["seed"] + 1000),
                               positions=positions, target=target)
    f_val = estimate_f(val_sim["alt"], val_sim["depth"], val_sim["mat_gt"], q)
    reads = (val_sim["alt"], val_sim["depth"], val_sim["mat_gt"], val_sim["obs_h1"])
    hmm_rate = estimate_switch_rate(*reads, q, f_val, positions, target)
    some = {key: val_sim[key][:2000] for key in ("alt", "depth", "mat_gt", "obs_h1")}
    reference = {"ref_haps": haps[rows], "ref_dz": dz[rows], "prior": float(dz[rows].mean()),
                 "jump_per_mb": estimate_jump_rate(some, f_val[:2000], haps[rows], positions, target, hmm_rate)}
    probs, _, father = model_probs(val_sim, q, positions, target, networks, device, hmm_rate, reference)
    reference["typical_gain"] = typical_gain(f_val, father["gain"])      # for the fit check: families this reference set fits
    return {"name": name, "q": q, "networks": networks, "hmm_rate": hmm_rate, "reference": reference,
            "temperature": {model: fit_temperature(p, val_sim["y"]) for model, p in probs.items()},
            "people": len(train)}


def plot_shift(mother, two_copy, path):
    """Each region's result under the two set-ups, as two dots joined by a
    line: on the left the mother's side, on the right two-copy fetuses
    found. The thin bars are 95% intervals from resampling mothers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, quiet, grid = "#191919", "#666666", "#e6e6e6"
    regions = [r for r in REGIONS if any(row["region"] == r for row in mother)]
    panels = (("Mother's side: accuracy at the same number of calls\n(model of both parents, switch rate 0.003)",
               {(r["region"], r["setup"]): (r["accuracy_matched"], r["accuracy_matched_low"], r["accuracy_matched_high"])
                for r in mother if r["model"] == "Both parents" and r["switch_rate"] == 0.003}),
              ("Two-copy fetuses found at 98% specificity\n(same allele, 60 reads, model of both parents with the fit check)",
               {(r["region"], r["setup"]): (r["same_checked"], r["same_checked_low"], r["same_checked_high"])
                for r in two_copy if r["dz_depth"] == 60}))
    nudge = {"everyone": -0.14, "EUR only": 0.14}            # the two dots sit just above and below the region's line
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150, sharey=True)
    for ax, (title, values) in zip(axes, panels):
        for i, region in enumerate(regions):
            pair = [values.get((region, setup)) for setup in COLORS]
            if None in pair:
                continue
            ax.plot([pair[0][0], pair[1][0]], [i + nudge["everyone"], i + nudge["EUR only"]], color="#cccccc",
                    linewidth=1.5, zorder=1, solid_capstyle="round")
            for setup, (value, low, high) in zip(COLORS, pair):
                y = i + nudge[setup]
                ax.plot([low, high], [y, y], color=COLORS[setup], linewidth=1.2, alpha=0.55, zorder=2,
                        solid_capstyle="round")
                ax.plot([value], [y], "o", color=COLORS[setup], markersize=8, markeredgecolor="white",
                        markeredgewidth=1.5, zorder=3, label=setup if i == 0 else None)
        ax.set_title(title, loc="left", color=ink, fontsize=9.5)
        ax.set_yticks(range(len(regions)), regions)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=quiet, length=0)
    axes[0].set_ylim(len(regions) - 0.5, -0.5)               # first region at the top (the two panels share this axis)
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, [f"Built on {label}" for label in labels], frameon=False, loc="upper left",
               bbox_to_anchor=(0.05, 0.93), ncol=2, labelcolor=quiet, fontsize=9, handletextpad=0.3)
    fig.suptitle("Parents from each region, tested under two set-ups", x=0.055, ha="left", color=ink, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path)
    plt.close(fig)


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Test two set-ups on parents from each region.")
    parser.add_argument("--prefix", default="data/hbb", help="files written by data.py")
    parser.add_argument("--networks", nargs="+", default=["results/cnn", "results/gru"],
                        help="networks trained on everyone")
    parser.add_argument("--networks-eur", nargs="+", default=["results/cnn_eur", "results/gru_eur"],
                        help="the same networks trained with --regions EUR")
    parser.add_argument("--out", default="results/shift")
    parser.add_argument("--cases", type=int, default=2000, help="test cases per region and switch rate")
    parser.add_argument("--dz-cases", type=int, default=8000, help="disease-allele test cases per region")
    parser.add_argument("--boot", type=int, default=300, help="bootstrap resamples of mothers")
    parser.add_argument("--seed", type=int, default=13, help="test cases; 11 was used before the fit check")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from haplodose.data import load_haplotypes, regions_of
    from haplodose.simulate import load_panel

    device = pick_device(args.device)
    rng = np.random.default_rng(args.seed)
    all_positions, sample_ids, all_haps = load_haplotypes(args.prefix)
    columns, positions, target, sets = load_panel(args.prefix)
    haps = all_haps[:, columns]
    dz = allele_at(all_haps, all_positions)                  # the stand-in for a disease allele
    region = regions_of(args.prefix, sample_ids)
    near = np.flatnonzero(np.abs(positions - STAND_IN) <= 100_000)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def from_eur(people):
        return people[region[people] == "EUR"]

    setups = [build_setup("everyone", sets["train"], sets["val"], args.networks, haps, dz, positions, target, device),
              build_setup("EUR only", from_eur(sets["train"]), from_eur(sets["val"]), args.networks_eur,
                          haps, dz, positions, target, device)]
    for setup, wanted in zip(setups, (None, ["EUR"])):       # each network must have been trained for its set-up
        for name, _, config in setup["networks"]:
            if config.get("regions") != wanted:
                raise ValueError(f"{name} in set-up '{setup['name']}' was trained with --regions {config.get('regions')}")
        print(f"{setup['name']}: {setup['people']} training people; HMM switch rate {setup['hmm_rate']}; "
              f"father's jump rate {setup['reference']['jump_per_mb']:g} per Mb", flush=True)
    models = CLASSICAL + tuple(name for name, _, _ in setups[0]["networks"])

    mother, two_copy, father_side = [], [], []
    for name in REGIONS:
        people = sets["test"][region[sets["test"]] == name]
        parts = []
        for rate in SWITCH_RATES:                            # the mother's side: f from 2% to 10%, at each switch rate
            part = simulate_cases(haps, people, args.cases, rng, positions=positions, target=target, switch_rate=rate)
            part["switch_rate"] = np.full(args.cases, rate)
            parts.append(part)
        sim = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        weights = mother_weights(sim["mom"], args.boot, rng)
        try:                                                 # the fetus's genotype: mothers with one copy of the stand-in
            sim_dz = simulate_cases_dz(haps, dz, people, args.dz_cases, rng, positions=positions, target=target)
            if not 0 < (sim_dz["copies"] == 2).sum() < args.dz_cases:
                raise ValueError("no two-copy fetuses, or nothing else")
            drawn = {s: with_disease_reads(sim_dz, rng, *s) for s in DZ_SETTINGS}
            resamples = [rows for rows in resampled_by_mother(sim_dz["mom"], args.boot, rng)
                         if 0 < (sim_dz["copies"][rows] == 2).sum() < len(rows)]
        except ValueError:                                   # too few carriers among this region's test people
            sim_dz = None
        print(f"{name}: {len(people)} test people" + ("" if sim_dz is not None else
              "; too few carriers of the stand-in for the two-copy test"), flush=True)

        for setup in setups:
            ref, temp = setup["reference"], setup["temperature"]
            probs, _, _ = model_probs(sim, setup["q"], positions, target, setup["networks"], device,
                                      setup["hmm_rate"], ref)
            for rate in SWITCH_RATES:
                rows = sim["switch_rate"] == rate
                y = sim["y"][rows]
                call_rate = summarize(probs["Step 4b"][rows], y)["call_rate"]      # step 4b's own call rate
                for model in models:
                    p = probs[model][rows]
                    order = _sure_first(p)
                    low, high = interval([accuracy_at_call_rate(p, y, call_rate, w[rows], order) for w in weights])
                    s = summarize(p, y)
                    mother.append({"region": name, "setup": setup["name"], "switch_rate": rate, "model": model,
                                   "test_people": len(people), **s, "matched_call_rate": call_rate,
                                   "accuracy_matched": accuracy_at_call_rate(p, y, call_rate),
                                   "accuracy_matched_low": low, "accuracy_matched_high": high,
                                   "loss_scaled": log_loss(apply_temperature(p, temp[model]), y)})
            if sim_dz is None:
                continue
            p_dz, f_hat, father = model_probs(sim_dz, setup["q"], positions, target, [], device, setup["hmm_rate"], ref)
            window = father_match(sim_dz, f_hat, ref["ref_haps"], ref["ref_dz"], near, ref["prior"])
            affected = sim_dz["copies"] == 2
            ways = (("frequency", (ref["prior"], ref["prior"])), ("window", window),
                    ("both", father["both"]), ("checked", father["checked"]))

            # the father's chance itself, on every case: squared difference from what he did
            passed = sim_dz["pat_dz"]
            error = {how: (np.where(sim_dz["y"] == 1, a, b) - passed) ** 2 for how, (a, b) in ways}   # his chance under the true answer for the mother
            row = {"region": name, "setup": setup["name"], "test_people": len(people),
                   **{f"error_{how}": float(e.mean()) for how, e in error.items()},
                   "mean_trust": float(father["trust"].mean())}
            for how in ("both", "checked"):                  # is it better or worse than the frequency alone? (below 0 = better)
                diff = error[how] - error["frequency"]
                row[f"{how}_minus_frequency"] = float(diff.mean())
                row[f"{how}_minus_frequency_low"], row[f"{how}_minus_frequency_high"] = interval(
                    [diff[i].mean() for i in resamples])
            father_side.append(row)
            ph_4b = apply_temperature(p_dz["Step 4b"], temp["Step 4b"])
            ph_both = apply_temperature(p_dz["Both parents"], temp["Both parents"])
            for (dz_depth, dz_conc), cases in drawn.items():
                row = {"region": name, "setup": setup["name"], "dz_depth": dz_depth, "test_people": len(people),
                       "two_copy_cases": int(affected.sum())}
                for allele, same in (("same", True), ("different", False)):
                    for how, (a, b) in ways:
                        ph = ph_4b if how in ("frequency", "window") else ph_both
                        prob = two_copy_prob(cases, f_hat, ph, a, b, same_allele=same, dz_conc=dz_conc)
                        row[f"{allele}_{how}"] = sens_at_spec(prob, affected)
                        if how in ("both", "checked"):       # intervals for the model of both parents, without and with the check
                            low, high = interval([sens_at_spec(prob[i], affected[i]) for i in resamples])
                            row[f"{allele}_{how}_low"], row[f"{allele}_{how}_high"] = low, high
                two_copy.append(row)

    write_csv(out / "mother_side.csv", mother)
    if two_copy:
        write_csv(out / "two_copy.csv", two_copy)
        write_csv(out / "father_side.csv", father_side)
    plot_shift(mother, two_copy, out / "shift.png")
    (out / "summary.json").write_text(json.dumps(
        {"seed": args.seed, "setups": [{"name": s["name"], "training_people": s["people"], "hmm_switch_rate": s["hmm_rate"],
                                         "jump_per_mb": s["reference"]["jump_per_mb"], "temperature": s["temperature"],
                                         "typical_gain_curve": [float(c) for c in s["reference"]["typical_gain"]]}
                                        for s in setups]}, indent=2))

    print("\nmother's side, switch rate 0.003: accuracy at step 4b's call rate (everyone / EUR only)")
    print("region  " + "".join(f"{m:>24}" for m in models))
    for name in REGIONS:
        cells = []
        for model in models:
            pair = [r["accuracy_matched"] for setup in ("everyone", "EUR only") for r in mother
                    if (r["region"], r["setup"], r["model"], r["switch_rate"]) == (name, setup, model, 0.003)]
            cells.append(f"{pair[0]:.3f} / {pair[1]:.3f}".rjust(24))
        print(f"{name:<8}" + "".join(cells))
    print("\ntwo-copy fetuses found at 98% specificity, same allele (everyone / EUR only); "
          "father's side: frequency, window matching, both parents, both parents with the fit check")
    for r in two_copy:
        if r["setup"] == "everyone":
            other = next(o for o in two_copy if (o["region"], o["dz_depth"], o["setup"]) == (r["region"], r["dz_depth"], "EUR only"))
            print(f"  {r['region']}  reads {r['dz_depth']:>4}  " + "   ".join(
                f"{r['same_' + how]:.3f} / {other['same_' + how]:.3f}" for how in ("frequency", "window", "both", "checked"))
                + f"   with the check, 95% interval: {r['same_checked_low']:.2f} to {r['same_checked_high']:.2f} / "
                  f"{other['same_checked_low']:.2f} to {other['same_checked_high']:.2f}")
    print("\nthe father's chance, squared error on every case (lower is better): frequency, window, both parents, with the check;")
    print("then the weight the check gave the reference set, and both parents minus frequency, without and with the check (95% interval)")
    for r in father_side:
        print(f"  {r['region']}  {r['setup']:<9} " + " ".join(f"{r['error_' + how]:.4f}" for how in ("frequency", "window", "both", "checked"))
              + f"   weight {r['mean_trust']:.2f}"
              + f"   {r['both_minus_frequency']:+.4f} ({r['both_minus_frequency_low']:+.4f} to {r['both_minus_frequency_high']:+.4f})"
              + f"   {r['checked_minus_frequency']:+.4f} ({r['checked_minus_frequency_low']:+.4f} to {r['checked_minus_frequency_high']:+.4f})")
    print(f"\nsaved mother_side.csv, two_copy.csv, father_side.csv, shift.png, and summary.json in {out}/")


if __name__ == "__main__":
    main()
