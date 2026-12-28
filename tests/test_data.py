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


def test_made_up_files_load_like_the_real_ones(tmp_path):
    from haplodose.data import load_haplotypes, load_metadata, regions_of, write_synthetic
    from haplodose.simulate import STAND_IN, allele_at
    prefix = str(tmp_path / "hbb")
    write_synthetic(prefix, np.random.default_rng(0), n_people=120, n_snps=300)
    positions, ids, haps = load_haplotypes(prefix)
    assert haps.shape == (2 * len(ids), len(positions)) and set(np.unique(haps)) == {0, 1}
    meta = load_metadata(prefix + ".meta.tsv.bgz", ids)
    assert set(meta["region"]) == {"AFR", "AMR", "CSA", "EAS", "EUR", "MID", "OCE"}
    assert meta["related"].sum() >= 2                       # a few pairs of relatives
    assert list(regions_of(prefix, ids)) == list(meta["region"])
    stand_in = allele_at(haps, positions)                   # a SNP sits at the stand-in position, and it is rare
    assert STAND_IN in positions and 0 < stand_in.mean() < 0.10
    sets = split_people(meta, np.random.default_rng(1))
    panel = choose_panel(haps, sets["train"], positions)
    assert len(panel) > 30 and STAND_IN not in positions[panel]
    # neighboring SNPs travel together: over 12 SNPs in a row, people share a limited set of haplotypes
    # (at most one per founder and region, plus a few that span a switch of founder), where SNPs drawn
    # independently would give a different one for nearly every person
    few = str(tmp_path / "few")
    write_synthetic(few, np.random.default_rng(0), n_people=120, n_snps=300, n_founders=8)
    _, _, shared = load_haplotypes(few)
    kinds = [len({row.tobytes() for row in shared[:, j:j + 12]}) for j in range(0, 280, 20)]
    scrambled = np.random.default_rng(1).permuted(shared, axis=0)           # each SNP shuffled among people
    kinds_scrambled = [len({row.tobytes() for row in scrambled[:, j:j + 12]}) for j in range(0, 280, 20)]
    assert np.mean(kinds) < 0.5 * np.mean(kinds_scrambled)
