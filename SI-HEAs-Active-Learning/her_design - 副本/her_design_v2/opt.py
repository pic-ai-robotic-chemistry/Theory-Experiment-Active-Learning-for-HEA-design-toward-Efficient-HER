import os
import json
import argparse
import random
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from matplotlib import pyplot as plt

try:
    from . import models
    from .data import load_dataset, make_loaders, FEATURE_COLUMNS
    from .train_test import set_seed, get_device, train_one_epoch, evaluate, metrics_from_arrays
except ImportError:
    import her_design_v2.models as models  # type: ignore
    from her_design_v2.data import load_dataset, make_loaders, FEATURE_COLUMNS  # type: ignore
    from her_design_v2.train_test import set_seed, get_device, train_one_epoch, evaluate, metrics_from_arrays  # type: ignore


def sample_params(model: str) -> Dict[str, Any]:
    # Random search space; simple and model-agnostic where possible
    space = {
        'lr': 10 ** np.random.uniform(-4.5, -2.5),
        'weight_decay': 10 ** np.random.uniform(-6, -3),
        'batch_size': int(random.choice([2, 4, 8, 12])),
    }
    m = model.lower()
    if m == 'mlp':
        depth = random.choice([2, 3, 4])
        base = random.choice([64, 128, 256])
        hidden_sizes = [base] * depth
        space.update({'hidden_sizes': hidden_sizes,
                      'dropout': random.choice([0.0, 0.1, 0.2, 0.3]),
                      'activation': random.choice(['relu', 'gelu', 'silu']),
                      'batch_norm': random.choice([True, False])})
    elif m == 'resnet':
        space.update({'width': random.choice([64, 128, 256]),
                      'depth': random.choice([2, 3, 4, 5]),
                      'hidden': random.choice([128, 256, 512]),
                      'dropout': random.choice([0.0, 0.1, 0.2, 0.3]),
                      'activation': random.choice(['relu', 'gelu', 'silu']),
                      'batch_norm': random.choice([True, False])})
    elif m == 'highway':
        space.update({'width': random.choice([64, 128, 256]),
                      'depth': random.choice([4, 6, 8, 10]),
                      'dropout': random.choice([0.0, 0.1, 0.2]),
                      'activation': random.choice(['relu', 'gelu', 'silu']),
                      'batch_norm': random.choice([False, True])})
    elif m == 'attention':
        space.update({'d_model': random.choice([32, 64, 96]),
                      'nhead': random.choice([2, 4]),
                      'num_layers': random.choice([1, 2, 3]),
                      'dim_feedforward': random.choice([64, 128, 256]),
                      'dropout': random.choice([0.0, 0.1, 0.2]),
                      'activation': random.choice(['relu', 'gelu'])})
    elif m == 'cnn1d':
        space.update({'channels': random.choice([16, 32, 64]),
                      'kernel_size': random.choice([3, 5]),
                      'dropout': random.choice([0.0, 0.1, 0.2]),
                      'activation': random.choice(['relu', 'gelu', 'silu'])})
    else:
        pass
    return space


def run_trial(model_name: str,
              params: Dict[str, Any],
              csv_path: str,
              seed: int,
              max_epochs: int,
              patience: int,
              target_col: str = "rate_limiting_barrier") -> Tuple[float, Dict[str, float]]:
    set_seed(seed)
    device = get_device()
    split = load_dataset(csv_path, test_size=0.2, seed=seed, target_col=target_col)
    batch_size = int(params.pop('batch_size', 64))
    train_loader, test_loader = make_loaders(split, batch_size=batch_size)

    # Separate optimizer params and model kwargs
    lr = float(params.pop('lr', 1e-3))
    weight_decay = float(params.pop('weight_decay', 1e-4))

    model = models.build(model_name, input_dim=len(FEATURE_COLUMNS), output_dim=1, **params)
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=max(3, patience // 3))

    best = float('inf')
    best_state = None
    patience_left = patience

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, _, _ = evaluate(model, test_loader, criterion, device)
        scheduler.step(val_loss)
        if val_loss < best - 1e-6:
            best = val_loss
            best_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
        if patience_left <= 0:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    # Evaluate in original scale
    _, y_pred_s, y_true_s = evaluate(model, test_loader, criterion, device)
    y_pred = split.y_scaler.inverse(y_pred_s)
    y_true = split.y_scaler.inverse(y_true_s)
    metrics = metrics_from_arrays(y_true, y_pred)

    _, y_train_pred_s, y_train_true_s = evaluate(model, train_loader, criterion, device)
    y_train_pred = split.y_scaler.inverse(y_train_pred_s)
    y_train_true = split.y_scaler.inverse(y_train_true_s)
    train_metrics = metrics_from_arrays(y_train_true, y_train_pred)

    plt.scatter(y_train_true, y_train_pred, label="Train")
    plt.scatter(y_true, y_pred, label="Test")
    plt.plot([0, 1], [0, 1])
    plt.xlabel('true')
    plt.ylabel('pred')
    plt.title(f"Train R2 = {train_metrics['r2']}\nTest R2 = {metrics['r2']}")
    plt.legend()
    plt.show()

    return metrics['mse'], metrics


def optimize_hyperparams(model: str = 'mlp',
                         csv_path: str = None,
                         n_trials: int = 30,
                         seed: int = 42,
                         max_epochs: int = 200,
                         patience: int = 30,
                         target_col: str = "rate_limiting_barrier") -> Dict[str, Any]:
    if csv_path is None:
        repo_root = os.path.dirname(os.path.dirname(__file__))
        csv_path = os.path.join(repo_root, 'data_v2', 'result_for_theo_1.csv')

    best_score = float('inf')
    best_params: Dict[str, Any] = {}
    best_metrics: Dict[str, float] = {}
    rng = random.Random(seed)

    for t in range(n_trials):
        params = sample_params(model)
        # Keep a copy to report
        trial_params = dict(params)
        # Use deterministic but different seed per trial
        trial_seed = seed + t
        score, metrics = run_trial(model, params, csv_path, trial_seed, max_epochs, patience, target_col=target_col)
        if score < best_score:
            best_score = score
            best_params = trial_params
            best_metrics = metrics
        print(f"Trial {t+1}/{n_trials} | model={model} | score(MSE)={score:.6f} | params={trial_params}")

    result = {
        'model': model,
        'best_mse': float(best_score),
        'best_params': best_params,
        'best_metrics': best_metrics,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description='Hyperparameter optimization (random search)')
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'resnet', 'highway', 'attention', 'cnn1d'])
    parser.add_argument('--csv-path', type=str, default='../data_v2/result_for_theo_1.csv')
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--save', type=str, default=os.path.join(os.path.dirname(__file__), 'opt_results.json'))
    args = parser.parse_args()

    result = optimize_hyperparams(model=args.model,
                                  csv_path=args.csv_path,
                                  n_trials=args.trials,
                                  seed=args.seed,
                                  max_epochs=args.epochs,
                                  patience=args.patience,
                                  target_col="H")

    with open(args.save, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print("Optimization result saved to:", args.save)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
