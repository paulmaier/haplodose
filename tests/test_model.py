"""Tests for model.py on random inputs."""
import pytest
import torch

from haplodose.model import HaploCNN, n_parameters, receptive_field


def test_output_is_one_logit_per_case():
    torch.manual_seed(0)
    model = HaploCNN(n_channels=6)
    x, fhat = torch.randn(8, 6, 300), torch.rand(8)
    assert model(x, fhat).shape == (8,)
    assert model.conv(x).shape == (8, 32, 300)        # padding keeps the SNP axis at 300


def test_parameter_count():
    # 3 conv layers: (6*9 + 1)*32 + 2 * (32*9 + 1)*32; head: (33 + 1)*32 + (32 + 1)
    assert n_parameters(HaploCNN(n_channels=6)) == 1_760 + 2 * 9_248 + 1_088 + 33


def test_receptive_field_is_57_snps():
    assert receptive_field(9, (1, 2, 4)) == 57
    torch.manual_seed(0)
    model = HaploCNN(n_channels=6, readout="target", target=150)
    x = torch.randn(1, 6, 300, requires_grad=True)
    model(x, torch.rand(1)).sum().backward()
    touched = torch.nonzero(x.grad.abs().sum(dim=(0, 1))).flatten()   # SNPs the output depends on
    assert touched.min() == 150 - 28 and touched.max() == 150 + 28


def test_mean_readout_sees_every_snp():
    torch.manual_seed(0)
    model = HaploCNN(n_channels=6)
    x = torch.randn(1, 6, 300, requires_grad=True)
    model(x, torch.rand(1)).sum().backward()
    assert (x.grad.abs().sum(dim=(0, 1)) > 0).all()


def test_fetal_fraction_reaches_the_output():
    torch.manual_seed(0)
    model = HaploCNN(n_channels=6)
    x = torch.randn(4, 6, 100)
    assert not torch.allclose(model(x, torch.zeros(4)), model(x, torch.ones(4)))


def test_bad_readout_is_refused():
    with pytest.raises(ValueError):
        HaploCNN(readout="max")
    with pytest.raises(ValueError):
        HaploCNN(readout="target")                    # no target index given


# The recurrent network

def test_recurrent_network_gives_one_logit_per_case():
    from haplodose.model import HaploGRU
    torch.manual_seed(0)
    model = HaploGRU(n_channels=6, target=150)
    assert model(torch.randn(8, 6, 300), torch.rand(8)).shape == (8,)
    # 2 passes x 3 gates x (7 inputs x 48 + 48 x 48 + 2 x 48 biases), then the head
    assert n_parameters(model) == 2 * 3 * (7 * 48 + 48 * 48 + 2 * 48) + (96 + 1) * 32 + (32 + 1)


def test_recurrent_network_sees_both_ends_of_the_region():
    from haplodose.model import HaploGRU
    torch.manual_seed(0)
    model = HaploGRU(n_channels=6, target=40)
    x = torch.randn(1, 6, 80, requires_grad=True)
    model(x, torch.rand(1)).sum().backward()
    reach = x.grad.abs().sum(dim=(0, 1))                    # how much each SNP moves the output
    assert reach[0] > 0 and reach[-1] > 0                   # the first and last SNP both reach the target
    assert reach[38:43].mean() > 10 * reach[[0, -1]].mean() # and SNPs next to the target count far more, before training


def test_recurrent_network_uses_the_fetal_fraction_and_needs_a_target():
    from haplodose.model import HaploGRU
    torch.manual_seed(0)
    model = HaploGRU(n_channels=6, target=10)
    x = torch.randn(4, 6, 30)
    assert not torch.allclose(model(x, torch.zeros(4)), model(x, torch.ones(4)))
    with pytest.raises(ValueError):
        HaploGRU(n_channels=6)


def test_build_network_from_settings():
    from haplodose.model import HaploGRU, build_network
    old = {"n_channels": 6, "width": 32, "dilations": [1, 2, 4], "readout": "mean", "target": 5}   # no "network" key
    assert isinstance(build_network(old), HaploCNN)
    assert isinstance(build_network({**old, "network": "cnn"}), HaploCNN)
    assert isinstance(build_network({"network": "gru", "n_channels": 6, "hidden": 16, "target": 5}), HaploGRU)
