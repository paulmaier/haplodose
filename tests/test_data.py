"""Tests for data.py on small made-up data (no real genotypes)."""
import numpy as np
import pandas as pd

from haplodose.data import choose_panel, connected_components, nearest_snp, split_people


def test_families_join_through_chains():
    # 0-1 and 1-2 are pairs, so 0, 1 and 2 are one family; 3 is alone
    fam = connected_components(4, [(0, 1), (1, 2)])
    assert fam[0] == fam[1] == fam[2] != fam[3]


def test_split_keeps_families_and_holds_out_oceania():
    n = 200
    meta = pd.DataFrame({"region": ["OCE"] * 10 + ["EUR"] * (n - 10),
                         "family": np.arange(n)})
    meta.loc[[10, 11, 12], "family"] = 10       # a family of three
    meta.loc[[5, 50], "family"] = 5             # an Oceanian with a relative elsewhere
    sets = split_people(meta, np.random.default_rng(1))
    every = np.concatenate(list(sets.values()))
    assert len(every) == n == len(np.unique(every))
    assert {0, 5, 9, 50} <= set(sets["heldout"])
    assert sum(i in idx for idx in sets.values() for i in (10, 11, 12)) == 3
    assert len({k for k, idx in sets.items() if 10 in idx or 11 in idx or 12 in idx}) == 1
    assert abs(len(sets["train"]) / (n - 11) - 0.6) < 0.05


def test_panel_uses_minor_allele_and_spacing():
    positions = np.array([1000, 2000, 5000, 9000, 9500])
    haps = np.zeros((20, 5), dtype=np.int8)
    haps[:5, 0] = 1                              # frequency 0.25: kept
    haps[:, 1] = 1                               # frequency 1: monomorphic, dropped
    haps[:17, 2] = 1                             # frequency 0.85: minor allele 0.15, kept
    haps[:6, 3] = 1                              # kept
    haps[:6, 4] = 1                              # 500 bp from the last kept SNP: dropped
    panel = choose_panel(haps, np.arange(10), positions, min_maf=0.1, min_spacing=3000)
    assert list(panel) == [0, 2, 3]
    target, dist = nearest_snp(positions, panel, gene=(4000, 6000))
    assert target == 2 and dist == 0
