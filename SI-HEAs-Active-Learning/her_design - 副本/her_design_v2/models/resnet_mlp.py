import torch
import torch.nn as nn
from typing import List


def _act(name: str):
    name = (name or 'relu').lower()
    return {
        'relu': nn.ReLU(),
        'gelu': nn.GELU(),
        'silu': nn.SiLU(),
        'leakyrelu': nn.LeakyReLU(0.1),
        'elu': nn.ELU(),
        'tanh': nn.Tanh(),
    }.get(name, nn.ReLU())


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.1, activation: str = 'relu', bn: bool = True):
        super().__init__()
        act = _act(activation)
        layers = [nn.Linear(dim, hidden)]
        if bn:
            layers.append(nn.BatchNorm1d(hidden))
        layers += [act]
        if dropout and dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(hidden, dim)]
        if bn:
            layers.append(nn.BatchNorm1d(dim))
        self.net = nn.Sequential(*layers)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + x)


class ResNetMLP(nn.Module):
    def __init__(self,
                 input_dim: int = 5,
                 output_dim: int = 1,
                 width: int = 128,
                 depth: int = 4,
                 hidden: int = 256,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 batch_norm: bool = True):
        super().__init__()
        act = _act(activation)
        self.stem = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.BatchNorm1d(width) if batch_norm else nn.Identity(),
            act,
        )
        blocks = []
        for _ in range(max(1, depth)):
            blocks.append(ResidualBlock(width, hidden, dropout, activation, batch_norm))
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.BatchNorm1d(width // 2) if batch_norm else nn.Identity(),
            act,
            nn.Linear(width // 2, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        z = self.blocks(z)
        y = self.head(z)
        return y


def build_model(input_dim: int = 5,
                output_dim: int = 1,
                width: int = 128,
                depth: int = 4,
                hidden: int = 256,
                dropout: float = 0.1,
                activation: str = 'relu',
                batch_norm: bool = True) -> nn.Module:
    return ResNetMLP(input_dim=input_dim,
                     output_dim=output_dim,
                     width=width,
                     depth=depth,
                     hidden=hidden,
                     dropout=dropout,
                     activation=activation,
                     batch_norm=batch_norm)
