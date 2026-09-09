import math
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


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        L = x.size(1)
        return x + self.pe[:, :L, :]


class AttentionMLP(nn.Module):
    def __init__(self,
                 input_dim: int = 5,
                 output_dim: int = 1,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_layers: int = 2,
                 dim_feedforward: int = 128,
                 dropout: float = 0.1,
                 activation: str = 'relu',
                 batch_norm: bool = False):
        super().__init__()
        self.input_dim = input_dim
        self.embed = nn.Linear(1, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=input_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout,
                                                   activation=activation,
                                                   batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            _act(activation),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 5)
        x = x.unsqueeze(-1)  # (B, 5, 1)
        z = self.embed(x)    # (B, 5, d_model)
        z = self.pos_enc(z)
        z = self.encoder(z)  # (B, 5, d_model)
        z = self.norm(z)
        z = z.mean(dim=1)    # global average pool over tokens
        y = self.head(z)
        return y


def build_model(input_dim: int = 5,
                output_dim: int = 1,
                d_model: int = 64,
                nhead: int = 4,
                num_layers: int = 2,
                dim_feedforward: int = 128,
                dropout: float = 0.1,
                activation: str = 'relu',
                batch_norm: bool = False) -> nn.Module:
    return AttentionMLP(input_dim=input_dim,
                        output_dim=output_dim,
                        d_model=d_model,
                        nhead=nhead,
                        num_layers=num_layers,
                        dim_feedforward=dim_feedforward,
                        dropout=dropout,
                        activation=activation,
                        batch_norm=batch_norm)
