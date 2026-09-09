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


class MLP(nn.Module):
    def __init__(self,
                 input_dim: int = 5,
                 output_dim: int = 1,
                 hidden_sizes: List[int] = None,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 batch_norm: bool = True):
        super().__init__()
        if hidden_sizes is None or len(hidden_sizes) == 0:
            hidden_sizes = [128, 128, 64]
        layers = []
        in_dim = input_dim
        act = _act(activation)
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act)
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        y = self.head(z)
        return y


def build_model(input_dim: int = 5,
                output_dim: int = 1,
                hidden_sizes: List[int] = None,
                dropout: float = 0.1,
                activation: str = 'relu',
                batch_norm: bool = True) -> nn.Module:
        return MLP(input_dim=input_dim,
                   output_dim=output_dim,
                   hidden_sizes=hidden_sizes,
                   dropout=dropout,
                   activation=activation,
                   batch_norm=batch_norm)
