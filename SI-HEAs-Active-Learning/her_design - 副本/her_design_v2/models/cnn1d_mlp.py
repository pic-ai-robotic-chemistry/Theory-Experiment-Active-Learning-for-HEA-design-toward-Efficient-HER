import torch
import torch.nn as nn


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


class CNN1DMLP(nn.Module):
    def __init__(self,
                 input_dim: int = 5,
                 output_dim: int = 1,
                 channels: int = 32,
                 kernel_size: int = 3,
                 activation: str = 'relu',
                 dropout: float = 0.1):
        super().__init__()
        act = _act(activation)
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            act,
            nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            act,
            nn.AdaptiveAvgPool1d(1)
        )
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // 2),
            act,
            nn.Dropout(dropout),
            nn.Linear(channels // 2, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 5)
        z = x.unsqueeze(1)  # (B, 1, 5)
        z = self.conv(z)    # (B, C, 1)
        z = z.squeeze(-1)   # (B, C)
        y = self.mlp(z)
        return y


def build_model(input_dim: int = 5,
                output_dim: int = 1,
                channels: int = 32,
                kernel_size: int = 3,
                activation: str = 'relu',
                dropout: float = 0.1) -> nn.Module:
    return CNN1DMLP(input_dim=input_dim,
                    output_dim=output_dim,
                    channels=channels,
                    kernel_size=kernel_size,
                    activation=activation,
                    dropout=dropout)
