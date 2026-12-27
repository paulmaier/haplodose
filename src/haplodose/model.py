"""The network: a small 1-D convolutional network over the panel SNPs (step 6).

Input is the (cases, channels, SNPs) array from features.py, plus the fetal
fraction estimate, one number per case. Output is one logit per case: the
log-odds that the fetus got the mother's observed haplotype 1 at the target
SNP (the label y). The sigmoid of the logit is the probability.

Why convolutions: the evidence is a signal along the chromosome, and a
switch error or a crossover flips its sign partway along. A filter that
slides along the SNPs can detect that edge wherever it falls.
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


def n_parameters(model):
    """Number of fitted weights in a model."""
    return sum(p.numel() for p in model.parameters())
