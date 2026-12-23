"""Tests for simulate.py on small made-up data (no real genotypes)."""
import numpy as np

from haplodose.simulate import one_case, simulate_cases, simulate_reads


def made_up_haps(n_people=200, n_snps=60, alt_freq=0.4, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((2 * n_people, n_snps)) < alt_freq).astype(np.int8)


POSITIONS = np.arange(60) * 15_000          # 60 SNPs over about 0.9 Mb
TARGET = 30


def test_shapes_and_labels_about_half():
    haps = made_up_haps()
    sim = simulate_cases(haps, np.arange(200), 2000, np.random.default_rng(1),
                         positions=POSITIONS, target=TARGET)
    for k in ("mat_gt", "obs_h1", "depth", "alt"):
        assert sim[k].shape == (2000, 60)
    assert sim["f"].shape == sim["y"].shape == (2000,)
    assert np.all((sim["f"] >= 0.02) & (sim["f"] <= 0.10))
    assert np.all(sim["alt"] <= sim["depth"])
    assert abs(sim["y"].mean() - 0.5) < 0.04


def test_without_a_fetus_shares_are_half_and_error():
    # f = 0: the ALT share averages 0.5 at the mother's het sites and about err at her hom REF sites
    haps = made_up_haps()
    sim = simulate_cases(haps, np.arange(200), 1500, np.random.default_rng(2),
                         positions=POSITIONS, target=TARGET, f_range=(0, 0))
    share = sim["alt"] / np.maximum(sim["depth"], 1)
    assert abs(share[sim["mat_gt"] == 1].mean() - 0.5) < 0.005
    assert abs(share[sim["mat_gt"] == 0].mean() - 0.002) < 0.0005


def test_fetal_allele_share_without_error():
    # f = 0.1, no error: mother hom REF, fetus one ALT -> share 0.05; sites with no ALT anywhere stay at 0
    rng = np.random.default_rng(3)
    mat = np.zeros(40_000, np.int8)
    fet = np.r_[np.ones(20_000, np.int8), np.zeros(20_000, np.int8)]
    d, alt = simulate_reads(0.1, mat, fet, rng, err=0.0)
    assert abs(alt[:20_000].sum() / d[:20_000].sum() - 0.05) < 0.002
    assert alt[20_000:].sum() == 0                   # p = 0 exactly: no beta draw, no reads


def test_no_errors_means_label_is_inheritance():
    # mother: haplotype 1 all ALT, haplotype 2 all REF; father all REF
    mh = np.array([np.ones(60), np.zeros(60)], np.int8)
    fh = np.zeros((2, 60), np.int8)
    rng = np.random.default_rng(4)
    for _ in range(50):
        mat_gt, fet_gt, obs_h1, y = one_case(mh, fh, POSITIONS / 1e6, TARGET, rng,
                                             switch_rate=0.0, crossover_per_mb=0.0)
        assert np.all(mat_gt == 1) and np.all(obs_h1 == 1)    # observed phase is the true phase
        assert np.all(fet_gt == y)                             # fetus got haplotype 1 everywhere, or nowhere


def test_switch_errors_and_crossovers_alternate():
    mh = np.array([np.ones(60), np.zeros(60)], np.int8)
    fh = np.zeros((2, 60), np.int8)
    # a switch at every het site: the observed haplotype 1 alternates between her two haplotypes
    _, _, obs_h1, _ = one_case(mh, fh, POSITIONS / 1e6, TARGET, np.random.default_rng(5),
                               switch_rate=1.0, crossover_per_mb=0.0)
    assert np.all(np.abs(np.diff(obs_h1)) == 1)
    # a crossover in every gap: the fetus's maternal allele alternates
    _, fet_gt, _, _ = one_case(mh, fh, POSITIONS / 1e6, TARGET, np.random.default_rng(6),
                               switch_rate=0.0, crossover_per_mb=1000.0)
    assert np.all(np.abs(np.diff(fet_gt)) == 1)


def test_same_seed_same_cases():
    haps = made_up_haps()
    a = simulate_cases(haps, np.arange(200), 50, np.random.default_rng(7), positions=POSITIONS, target=TARGET)
    b = simulate_cases(haps, np.arange(200), 50, np.random.default_rng(7), positions=POSITIONS, target=TARGET)
    assert all(np.array_equal(a[k], b[k]) for k in a)
