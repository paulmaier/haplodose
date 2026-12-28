#!/usr/bin/env python
"""Write one Markdown page from the tables that evaluate.py and shift.py saved."""
import argparse
import csv
from pathlib import Path


def rows_of(path):
    path = Path(path)
    return list(csv.DictReader(open(path))) if path.exists() else []


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, help="folder written by haplodose.evaluate")
    parser.add_argument("--shift", required=True, help="folder written by haplodose.shift")
    parser.add_argument("--out", default="report.md")
    parser.add_argument("--note", default="", help="a line to put at the top of the page")
    args = parser.parse_args()

    page = ["# haplodose results", ""] + ([args.note, ""] if args.note else []) + [
            "## The mother's side, on test people", "",
            "Accuracy at the same number of calls: each model's most confident cases, as many as step 4b calls.", ""]
    page.append(table(
        ["Switch rate", "Model", "Accuracy", "Loss after temperature", "Confident calls", "Wrong and confident",
         "Accuracy at the same number of calls"],
        [[f"{float(r['switch_rate']):g}", r["model"], f"{float(r['accuracy']):.3f}", f"{float(r['loss_scaled']):.3f}",
          f"{100 * float(r['call_rate']):.0f}%", r["wrong_confident"],
          f"{float(r['accuracy_matched']):.3f} ({float(r['accuracy_matched_low']):.3f} to {float(r['accuracy_matched_high']):.3f})"]
         for r in rows_of(f"{args.eval}/overall.csv")]))
    page += ["", f"![Accuracy among calls at every call rate]({args.eval}/calls.png)", "",
             "## Two-copy fetuses found at 98% specificity, on test people", "",
             "The father's side four ways: the allele's frequency, window matching, the model of both parents, and that "
             "model with the check on how well the reference set fits each family. The mother's side is the model of "
             "both parents.", ""]
    page.append(table(
        ["Reads at the disease position", "Switch rate", "Same allele: frequency", "window matching", "both parents",
         "with the fit check", "Different alleles: frequency", "window matching", "both parents", "with the fit check"],
        [[r["dz_depth"], f"{float(r['switch_rate']):g}"] + [f"{float(r[key]):.3f}" for key in
          ("same_dosage", "same_matching", "same_both", "same_checked",
           "different_dosage", "different_matching", "different_both", "different_checked")]
         for r in rows_of(f"{args.eval}/two_copy.csv") if r["model"] == "Both parents"]))
    shift = rows_of(f"{args.shift}/two_copy.csv")
    if shift:
        page += ["", "## Population shift", "",
                 "Parents from each region. Two-copy fetuses found (same allele, father's side from the model of both "
                 "parents with the fit check) when the models are built on everyone, and on European training people "
                 "only. The last column is the European-only set-up without the fit check.", ""]
        by = {(r["region"], r["dz_depth"], r["setup"]): r for r in shift}
        regions = sorted({r["region"] for r in shift})
        depths = sorted({r["dz_depth"] for r in shift}, key=int)
        page.append(table(
            ["Region", "Reads at the disease position", "Built on everyone", "Built on EUR only", "EUR only, no fit check"],
            [[region, depth] + [f"{float(by[(region, depth, setup)][key]):.3f}" if (region, depth, setup) in by else ""
                                for setup, key in (("everyone", "same_checked"), ("EUR only", "same_checked"),
                                                   ("EUR only", "same_both"))]
             for region in regions for depth in depths]))
        page += ["", f"![Each region under the two set-ups]({args.shift}/shift.png)"]
    Path(args.out).write_text("\n".join(page) + "\n")


if __name__ == "__main__":
    main()
