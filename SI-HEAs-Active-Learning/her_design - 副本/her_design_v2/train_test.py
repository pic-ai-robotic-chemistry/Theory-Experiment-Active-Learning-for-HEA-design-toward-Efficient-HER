import os
import json
import math
import argparse
import random
from typing import Dict, Any, Tuple

from cuspy import ConfigUtils

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score

from her_design_v2.torch_utils import TorchUtils
from her_design_v2.data_model_utils import DataModelUtils
import her_design_v2.models as models


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    # Both are shape (N, 1) or (N,)
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    var = float(np.var(y_true))
    r2 = float(1.0 - (mse / (var + 1e-12)))
    rmse = float(math.sqrt(mse))
    return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}


def train_one_epoch(model: nn.Module, loader, optimizer, criterion, device: torch.device) -> float:
    model.train()
    running = 0.0
    for X, y in loader:
        X = X.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        running += loss.item() * X.size(0)
    return running / len(loader.dataset)


def evaluate(model: nn.Module, loader, criterion, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total = 0.0
    preds = []
    trues = []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)
            pred = model(X)
            loss = criterion(pred, y)
            total += loss.item() * X.size(0)
            preds.append(pred.detach().cpu().numpy())
            trues.append(y.detach().cpu().numpy())
    avg_loss = total / len(loader.dataset)
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    return avg_loss, preds, trues


def parse_model_kwargs(s: str) -> Dict[str, Any]:
    if not s:
        return {}
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # fallback: key1=val1,key2=val2
        result: Dict[str, Any] = {}
        for part in s.split(','):
            if not part.strip():
                continue
            if '=' not in part:
                continue
            k, v = part.split('=', 1)
            k = k.strip()
            v = v.strip()
            # Try to interpret lists and numbers
            if v.startswith('[') and v.endswith(']'):
                try:
                    result[k] = json.loads(v)
                    continue
                except Exception:
                    pass
            try:
                if '.' in v:
                    result[k] = float(v)
                else:
                    result[k] = int(v)
                continue
            except ValueError:
                pass
            if v.lower() in ('true', 'false'):
                result[k] = (v.lower() == 'true')
            else:
                result[k] = v
        return result


def create_plot(ax, model_name, target_name, y_train, pred_train, y_test, pred_test):

    train_r2 = round(r2_score(y_train, pred_train), 2)
    test_r2 = round(r2_score(y_test, pred_test), 2)

    min_v = min([min(y_train), min(y_test), min(pred_train), min(pred_test)])
    max_v = max([max(y_train), max(y_test), max(pred_train), max(pred_test)])

    ax.scatter(y_train, pred_train, label=f'Train R2 = {train_r2}', alpha=0.5)
    ax.scatter(y_test, pred_test, label=f'Test R2 = {test_r2}', alpha=0.5)
    ax.plot([min_v, max_v], [min_v, max_v], c='red', linestyle='--')
    ax.set_title(f"{model_name} for {target_name}")
    ax.legend()


def try_all_models(config, idx):
    batch_size = 8
    epochs = 300
    lr = 1e-2
    weight_decay = 1e-5
    seed = 42
    patience = 30

    fig, axes = plt.subplots(6, 5, figsize=(15, 18))
    colors = plt.cm.Set3(np.linspace(0, 1, 25))

    prev_X, _ = DataModelUtils.load_previous_exp_data(config, idx)
    prev_X = np.array(prev_X)

    for row, y_col in enumerate(['rate_limiting_barrier', 'H', 'OH', 'H2O', 's1', 's2']):
        for col, model_name in enumerate(['mlp', 'resnet', 'highway', 'attention', 'cnn1d']):
            model_dp = os.path.join(config.root, f'ITER-{idx}', f'ml_{y_col}')
            if not os.path.exists(model_dp):
                os.mkdir(model_dp)
            best_model_fp = os.path.join(model_dp, f'best_{model_name}.pth')
            metrics_fp = os.path.join(model_dp, f'metrics_{model_name}.json')

            set_seed(seed)
            device = TorchUtils.get_device()

            split = TorchUtils.load_dataset(config, idx, target_col=y_col)
            train_loader, test_loader = TorchUtils.make_loaders(split, batch_size=batch_size)

            mkwargs = parse_model_kwargs('')

            model = models.build(model_name, input_dim=len(config.elements), output_dim=1, **mkwargs)
            model.to(device)

            criterion = nn.MSELoss()
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=max(5, patience // 3))

            best_loss = float('inf')
            best_state = None
            patience_left = patience

            for epoch in range(1, epochs + 1):
                train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
                val_loss, _, _ = evaluate(model, test_loader, criterion, device)
                scheduler.step(val_loss)
                if val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    best_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in
                                  model.state_dict().items()}
                    patience_left = patience
                else:
                    patience_left -= 1
                print(
                    f"Epoch {epoch:04d} | train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={optimizer.param_groups[0]['lr']:.2e}")
                if patience_left <= 0:
                    print("Early stopping.")
                    break

            if best_state is not None:
                model.load_state_dict(best_state)

            # Final evaluation on test in original scale
            test_loss, y_pred_s, y_true_s = evaluate(model, test_loader, criterion, device)
            # Inverse standardization
            y_pred = split.y_scaler.inverse(y_pred_s)
            y_true = split.y_scaler.inverse(y_true_s)
            results = metrics_from_arrays(y_true, y_pred)

            train_loss, y_pred_train, y_true_train = evaluate(model, train_loader, criterion, device)
            y_pred_train = split.y_scaler.inverse(y_pred_train)
            y_true_train = split.y_scaler.inverse(y_true_train)
            results_train = metrics_from_arrays(y_true_train, y_pred_train)

            model.eval()
            xxx = torch.from_numpy(split.x_scaler.transform(prev_X))
            pred_prev = model(torch.from_numpy(split.x_scaler.transform(prev_X)).to(device)).detach().cpu().numpy()
            pred_prev = split.y_scaler.inverse(pred_prev)

            ax = axes[row, col]
            create_plot(ax, model_name, y_col, y_true_train, y_pred_train, y_true, y_pred)

            # Save model and metrics
            torch.save({'model_name': model_name,
                        'model_kwargs': mkwargs,
                        'state_dict': model.state_dict(),
                        'x_mean': split.x_scaler.mean,
                        'x_std': split.x_scaler.std,
                        'y_mean': split.y_scaler.mean,
                        'y_std': split.y_scaler.std}, best_model_fp)

            with open(metrics_fp, 'w', encoding='utf-8') as f:
                json.dump({'test_loss_std': float(test_loss), 'metrics': results}, f, indent=2)

            print("Train metrics (original scale):", results_train)
            print("Test metrics (original scale):", results)
            print("Saved model to:", best_model_fp)
            print("Saved metrics to:", metrics_fp)
    fig.supxlabel('Actual Value')
    fig.supylabel('Predicted Value')
    plt.tight_layout()
    plt.savefig(config.selected_nn_model_fig_fp.replace('[ITER]', str(idx)), dpi=300)


if __name__ == '__main__':
    # main()
    conf = ConfigUtils.load_config('../config_v2.json').her_genetic_config
    try_all_models(conf, 2)
