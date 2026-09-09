import torch.nn as nn
from .mlp import build_model as build_mlp
from .resnet_mlp import build_model as build_resnet_mlp
from .highway import build_model as build_highway
from .attention_mlp import build_model as build_attention_mlp
from .cnn1d_mlp import build_model as build_cnn1d_mlp

MODEL_REGISTRY = {
    "mlp": build_mlp,
    "resnet": build_resnet_mlp,
    "highway": build_highway,
    "attention": build_attention_mlp,
    "cnn1d": build_cnn1d_mlp,
}

def build(model_name: str, input_dim: int = 5, output_dim: int = 1, **kwargs) -> nn.Module:
    name = model_name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](input_dim=input_dim, output_dim=output_dim, **kwargs)
