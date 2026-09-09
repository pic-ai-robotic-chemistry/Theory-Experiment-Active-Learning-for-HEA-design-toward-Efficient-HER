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


class HighwayLayer(nn.Module):
    def __init__(self, dim: int, activation: str = 'relu', dropout: float = 0.0):
        super().__init__()
        self.H = nn.Linear(dim, dim)
        self.T = nn.Linear(dim, dim)
        self.activation = _act(activation)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        # Initialize bias of transform gate to negative to encourage carry at start
        nn.init.constant_(self.T.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.activation(self.H(x))
        t = torch.sigmoid(self.T(x))
        h = self.dropout(h)
        return h * t + x * (1 - t)


class HighwayMLP(nn.Module):
    def __init__(self,
                 input_dim: int = 5,
                 output_dim: int = 1,
                 width: int = 128,
                 depth: int = 6,
                 activation: str = 'relu',
                 dropout: float = 0.1,
                 batch_norm: bool = False):
        super().__init__()
        act = _act(activation)
        self.stem = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.BatchNorm1d(width) if batch_norm else nn.Identity(),
            act,
        )
        layers = []
        for _ in range(max(1, depth)):
            layers.append(HighwayLayer(width, activation=activation, dropout=dropout))
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(width, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        z = self.blocks(z)
        y = self.head(z)
        return y


def build_model(input_dim: int = 5,
                output_dim: int = 1,
                width: int = 128,
                depth: int = 6,
                activation: str = 'relu',
                dropout: float = 0.1,
                batch_norm: bool = False) -> nn.Module:
    return HighwayMLP(input_dim=input_dim,
                      output_dim=output_dim,
                      width=width,
                      depth=depth,
                      activation=activation,
                      dropout=dropout,
                      batch_norm=batch_norm)
