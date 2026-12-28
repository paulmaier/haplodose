"""Tests for shift.py on small made-up data (no real genotypes)."""
import numpy as np

from haplodose.shift import resampled_by_mother, with_disease_reads
from haplodose.simulate import simulate_cases_dz


def made_up_cases(n=4000, seed=1):
    rng = np.random.default_rng(0)
    haps = (rng.random((240, 60)) < rng.uniform(0.2, 0.8, 60)).astype(np.int8)
    dz = (np.random.default_rng(2).random(240) < 0.3).astype(np.int8)
    return simulate_cases_dz(haps, dz, np.arange(120), n, np.random.default_rng(seed),
                             positions=np.arange(60) * 15_000, target=30, f_range=(0.10, 0.10))


def test_disease_reads_are_redrawn_and_nothing_else_changes():
    sim = made_up_cases()
    deep = with_disease_reads(sim, np.random.default_rng(3), dz_depth=4000, dz_conc=20_000)
    for key in ("alt", "depth", "mat_gt", "obs_h1", "f", "y", "copies", "pat_dz", "mom", "dad"):
        assert deep[key] is sim[key]                        # the cases and their panel reads are the same objects
    assert deep["dz_depth"].mean() > 3500 and sim["dz_depth"].mean() < 100
    share = deep["dz_alt"] / deep["dz_depth"]               # f = 0.10: expected 0.45, 0.50, 0.55 for 0, 1, 2 copies
    for copies, expected in ((0, 0.45), (1, 0.50), (2, 0.55)):
        assert abs(share[sim["copies"] == copies].mean() - expected) < 0.004
    his = deep["dad_alt"] / deep["dad_depth"]               # his position: 0.05 if he passed it, else errors only
    assert abs(his[sim["pat_dz"] == 1].mean() - 0.05) < 0.004 and his[sim["pat_dz"] == 0].mean() < 0.004
    hers = deep["mom_alt"] / deep["mom_depth"]              # her position: 0.50 if the fetus got her copy, else 0.45
    assert abs(hers[sim["y"] == 1].mean() - 0.50) < 0.004 and abs(hers[sim["y"] == 0].mean() - 0.45) < 0.004


def test_resampling_by_mother_keeps_her_cases_together():
    mom = np.array([5, 5, 5, 8, 8, 2])
    seen = set()
    for rows in resampled_by_mother(mom, 200, np.random.default_rng(0)):
        counts = np.bincount(rows, minlength=6)
        assert counts[0] == counts[1] == counts[2] and counts[3] == counts[4]     # a mother's cases come as a block
        assert counts[[0, 3, 5]].sum() == 3                 # three mothers drawn each time
        seen.add(tuple(counts[[0, 3, 5]]))
    assert len(seen) > 3                                    # and the draws differ from one resample to the next
