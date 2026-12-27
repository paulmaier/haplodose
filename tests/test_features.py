"""Tests for features.py on small made-up data (no real genotypes)."""
import numpy as np

from haplodose.features import CHANNELS, depth_scale, make_features
from haplodose.simulate import simulate_cases

POSITIONS = np.array([100_000, 200_000, 300_000, 400_000])
TARGET = 1


def tiny_case():
    """One case, four SNPs, written out by hand."""
    return {"mat_gt": np.array([[1, 1, 0, 2]], np.int8),     # het, het, hom REF, hom ALT
            "obs_h1": np.array([[1, 0, 0, 1]], np.int8),     # allele on observed haplotype 1
            "depth":  np.array([[50, 40, 100, 0]], np.int32),
            "alt":    np.array([[30, 10, 3, 0]], np.int32)}


def test_shape_and_type():
    x = make_features(tiny_case(), np.full(4, 0.3), POSITIONS, TARGET, scale=(4.0, 1.0))
    assert x.shape == (1, len(CHANNELS), 4) and x.dtype == np.float32
    assert len(CHANNELS) == 6


def test_channels_on_a_hand_built_case():
    q = np.array([0.3, 0.3, 0.3, 0.3])
    x = make_features(tiny_case(), q, POSITIONS, TARGET, scale=(4.0, 2.0))[0]
    het, hap1_lean, lacking, log_depth, hap1_freq, dist = x
    assert het.tolist() == [1, 1, 0, 0]
    # SNP 0: haplotype 1 has ALT, 30 of 50 reads are ALT: 5 above 25, and the SD is sqrt(50)/2
    # SNP 1: haplotype 1 has REF, 30 of 40 reads are REF: 10 above 20, and the SD is sqrt(40)/2
    assert np.allclose(hap1_lean, [5 / (np.sqrt(50) / 2), 10 / (np.sqrt(40) / 2), 0, 0])
    # SNP 2: she is hom REF, so the allele she lacks is ALT: 3 of 100, times 10. SNP 3 has no reads.
    assert np.allclose(lacking, [0, 0, 0.3, 0])
    assert np.allclose(log_depth, (np.log1p([50, 40, 100, 0]) - 4.0) / 2.0)
    # the frequency of the haplotype 1 allele: q where it is ALT, 1 - q where it is REF
    assert np.allclose(hap1_freq, [0.3, 0.7, 0.7, 0.3])
    assert np.allclose(dist, [-0.1, 0.0, 0.1, 0.2])


def test_hom_alt_mother_counts_ref_reads_as_the_allele_she_lacks():
    sim = {"mat_gt": np.array([[2]], np.int8), "obs_h1": np.array([[1]], np.int8),
           "depth": np.array([[100]], np.int32), "alt": np.array([[96]], np.int32)}
    x = make_features(sim, np.array([0.5]), np.array([0]), 0, scale=(0.0, 1.0))
    assert np.isclose(x[0, 2, 0], 0.4)                # 4 of 100 reads, times 10


def test_scale_comes_from_the_cases_it_is_given():
    rng = np.random.default_rng(0)
    haps = (rng.random((200, 50)) < 0.4).astype(np.int8)
    positions = np.arange(50) * 20_000
    train = simulate_cases(haps, np.arange(60), 200, rng, positions=positions, target=25)
    deep = simulate_cases(haps, np.arange(60, 100), 100, rng, positions=positions, target=25, depth=200)
    scale = depth_scale(train)
    q = haps.mean(axis=0)
    x_train = make_features(train, q, positions, 25, scale)
    x_deep = make_features(deep, q, positions, 25, scale)
    assert abs(x_train[:, 3].mean()) < 1e-4 and abs(x_train[:, 3].std() - 1) < 1e-4
    assert x_deep[:, 3].mean() > 3                # scaled with the training cases' numbers, not its own
    assert np.isfinite(x_train).all() and np.isfinite(x_deep).all()


def test_reads_lean_the_way_the_label_says():
    rng = np.random.default_rng(1)
    haps = (rng.random((400, 120)) < 0.5).astype(np.int8)
    positions = np.arange(120) * 8_000
    sim = simulate_cases(haps, np.arange(200), 1500, rng, positions=positions, target=60,
                         f_range=(0.10, 0.10), crossover_per_mb=0.0)
    x = make_features(sim, haps.mean(axis=0), positions, 60, depth_scale(sim))
    mean_lean = x[:, 1].sum(axis=1) / x[:, 0].sum(axis=1)       # average over her het SNPs
    assert mean_lean[sim["y"] == 1].mean() > mean_lean[sim["y"] == 0].mean() + 0.3
    assert 0.8 < x[:, 1][x[:, 0] == 1].std() < 1.5              # in SDs, so its spread is near 1
