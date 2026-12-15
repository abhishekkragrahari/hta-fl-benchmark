"""Models for the multi-hospital study.

Group normalisation is used throughout instead of batch normalisation.  Under a
non-IID partition a hospital's batch statistics reflect its own case mix, so
averaging BatchNorm running statistics across hospitals mixes incompatible
estimates; GroupNorm has no cross-client state and avoids the problem.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _gn(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = max_groups
    while groups > 1 and channels % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class SmallCNN(nn.Module):
    """Two convolutional blocks then a classifier; ~0.2-0.4M parameters.

    Deliberately small: the study varies hospitals, heterogeneity, attacks and
    aggregation rules, and a compact model keeps that factorial tractable while
    leaving the comparison between rules unaffected.
    """

    def __init__(self, in_channels: int, num_classes: int, img_size: int = 28):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), _gn(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1), _gn(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), _gn(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), _gn(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        spatial = img_size // 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * spatial * spatial, 128), nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.n1 = _gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = _gn(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False), _gn(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.act(self.n1(self.c1(x)))
        out = self.n2(self.c2(out))
        return self.act(out + self.short(x))


class ResNet18GN(nn.Module):
    """ResNet-18 with GroupNorm, adapted to small medical images.

    The 7x7 stem and initial max-pool of the ImageNet original are replaced by a
    3x3 stem: at 28x28 the original stem discards most of the spatial extent
    before the first residual block.
    """

    def __init__(self, in_channels: int, num_classes: int, img_size: int = 28):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False), _gn(64),
            nn.ReLU(inplace=True))
        cfg = [(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)]
        blocks = []
        for cin, cout, stride in cfg:
            blocks += [_BasicBlock(cin, cout, stride), _BasicBlock(cout, cout, 1)]
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.fc(self.pool(x).flatten(1))


def build_model(name: str, in_channels: int, num_classes: int,
                img_size: int = 28) -> nn.Module:
    if name == "smallcnn":
        return SmallCNN(in_channels, num_classes, img_size)
    if name == "resnet18":
        return ResNet18GN(in_channels, num_classes, img_size)
    raise ValueError(f"unknown model '{name}'")


# ---------------------------------------------------------------------------
# Flat-vector view of the parameters, which is the interface every aggregation
# rule sees.  Keeping this in one place means a rule never touches the model.
# ---------------------------------------------------------------------------
def state_to_vector(state: dict, keys: list) -> torch.Tensor:
    return torch.cat([state[k].reshape(-1).float() for k in keys])


def vector_to_state(vec: torch.Tensor, reference: dict, keys: list) -> dict:
    out, i = {}, 0
    for k in keys:
        ref = reference[k]
        n = ref.numel()
        out[k] = vec[i:i + n].view_as(ref).to(ref.dtype)
        i += n
    return out


def trainable_keys(model: nn.Module) -> list:
    """Parameter keys in a fixed order; buffers are excluded deliberately.

    GroupNorm carries no running buffers, so the parameter vector is the whole
    of what a hospital communicates.
    """
    return [k for k, _ in model.named_parameters()]
