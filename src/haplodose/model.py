"""The networks (step 6): two designs for the same job.

Input is the (cases, channels, SNPs) array from features.py, plus the fetal
fraction estimate, one number per case. Output is one logit per case: the
log-odds that the fetus got the mother's observed haplotype 1 at the target
SNP (the label y). The sigmoid of the logit is the probability.

HaploCNN, the first design, slides filters along the SNPs and then averages
over them. On test cases it turned out no more accurate than step 4b at the
same number of calls: once the SNPs are averaged, the network cannot tell
the SNPs beyond a switch error from the ones next to the target.

HaploGRU, the second design, reads the SNPs in order and keeps a running
summary, so SNPs beyond a switch can be overruled by the ones nearer the
target. It came close to the HMM of step 4e.
"""
import torch
from torch import nn


def receptive_field(k=9, dilations=(1, 2, 4)):
    """How many SNPs one output position sees.

    A layer with k taps spaced d apart spans d * (k - 1) + 1 SNPs, and each
    further layer adds its own d * (k - 1). With 9 taps and dilations 1, 2,
    and 4 that is 1 + 8 * (1 + 2 + 4) = 57 SNPs.
    """
    return 1 + (k - 1) * sum(dilations)


class HaploCNN(nn.Module):
    """Convolution layers along the SNPs, then a small head.

    n_channels: rows of the feature array (6). width: filters per layer.
    k: taps per filter. dilations: spacing of the taps, one layer each.
    readout: how the SNP axis is collapsed to one value per filter.
      "mean"    average over all SNPs
      "target"  the value at the target SNP only, so the network sees the
                receptive_field() SNPs centered on it (needs `target`)
    """

    def __init__(self, n_channels=6, width=32, k=9, dilations=(1, 2, 4),
                 readout="mean", target=None):
        super().__init__()
        if readout not in ("mean", "target"):
            raise ValueError("readout must be 'mean' or 'target'")
        if readout == "target" and target is None:
            raise ValueError("readout='target' needs the index of the target SNP")
        self.readout, self.target = readout, target
        layers, in_ch = [], n_channels
        for d in dilations:
            layers += [nn.Conv1d(in_ch, width, kernel_size=k, dilation=d,
                                 padding=d * (k - 1) // 2),   # keeps the output as long as the input
                       nn.ReLU()]
            in_ch = width
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(width + 1, 32), nn.ReLU(),
                                  nn.Linear(32, 1))

    def forward(self, x, fhat):
        h = self.conv(x)                          # (batch, width, SNPs)
        if self.readout == "mean":
            h = h.mean(dim=2)                     # average over SNPs: (batch, width)
        else:
            h = h[:, :, self.target]              # at the target SNP only: (batch, width)
        h = torch.cat([h, fhat[:, None]], dim=1)  # add the fetal fraction: (batch, width + 1)
        return self.head(h).squeeze(1)            # one logit per case


class HaploGRU(nn.Module):
    """A recurrent network along the SNPs, read out at the target SNP.

    A GRU (gated recurrent unit) takes the SNPs one at a time and keeps a
    running summary, which it updates at every SNP. This one is
    bidirectional: one pass starts at the left end of the region and one at
    the right end. At the target SNP the left pass has seen every SNP up to
    it, and the right pass every SNP from it on. The two summaries there go
    to a small head. That is the shape of the HMM's forward and backward
    passes (step 4e), with the update rule fitted from cases instead of
    written down.

    The fetal fraction is given at every SNP, as a seventh input row,
    because how far the reads should lean depends on it at every step.

    n_channels: rows of the feature array (6). hidden: size of each pass's
    running summary. target: index of the target SNP.
    """

    def __init__(self, n_channels=6, hidden=48, target=None):
        super().__init__()
        if target is None:
            raise ValueError("HaploGRU needs the index of the target SNP")
        self.target = target
        self.gru = nn.GRU(n_channels + 1, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 32), nn.ReLU(),
                                  nn.Linear(32, 1))

    def forward(self, x, fhat):
        f_row = fhat[:, None, None].expand(-1, 1, x.shape[2])   # the fetal fraction, repeated along the SNPs
        z = torch.cat([x, f_row], dim=1).transpose(1, 2)        # (batch, SNPs, 7): nn.GRU wants the SNP axis second
        h, _ = self.gru(z)                                      # (batch, SNPs, 2 * hidden): both passes' summaries at every SNP
        return self.head(h[:, self.target]).squeeze(1)          # read them at the target SNP: one logit per case


NETWORK_NAMES = {"cnn": "Convolutional network", "gru": "Recurrent network"}


def build_network(config):
    """The network that a config.json from train.py describes."""
    kind = config.get("network", "cnn")          # folders from before there were two kinds hold the convolutional one
    if kind == "gru":
        return HaploGRU(config["n_channels"], config["hidden"], target=config["target"])
    return HaploCNN(config["n_channels"], config["width"], dilations=tuple(config["dilations"]),
                    readout=config["readout"], target=config["target"])


def n_parameters(model):
    """Number of fitted weights in a model."""
    return sum(p.numel() for p in model.parameters())
