import os
import random
import json
from typing import Dict, Any, Tuple

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, root_mean_squared_error
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from cuspy import ConfigUtils

import her_design_v2.models as models
from her_design_v2.data_model_utils import DataModelUtils


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TabularDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X.float()
        self.y = y.float().view(-1, 1)

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class NNMLTrain:

    def __init__(self, config, idx):
        self.idx = idx

        self.data_df = DataModelUtils.load_all_prev_theo_data_as_df(config, idx)

        self.device = DataModelUtils.get_device()

        self.config = config.her_all_config

        set_seed(self.config.seed)

    @staticmethod
    def metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        y_true = y_true.reshape(-1)
        y_pred = y_pred.reshape(-1)
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}

    @staticmethod
    def create_plot_without_test(ax, subtitle, y_train, pred_train):

        train_r2 = round(r2_score(y_train, pred_train), 2)

        min_v = min([min(y_train), min(pred_train)])
        max_v = max([max(y_train), max(pred_train)])

        ax.scatter(y_train, pred_train, label=f'R2 = {train_r2}', alpha=0.5)
        ax.plot([min_v, max_v], [min_v, max_v], c='red', linestyle='--')
        ax.set_title(subtitle)
        ax.legend()

    @staticmethod
    def create_plot(ax, subtitle, y_train, pred_train, y_test, pred_test):

        train_r2 = round(r2_score(y_train, pred_train), 2)
        test_r2 = round(r2_score(y_test, pred_test), 2)

        min_v = min([min(y_train), min(y_test), min(pred_train), min(pred_test)])
        max_v = max([max(y_train), max(y_test), max(pred_train), max(pred_test)])

        ax.scatter(y_train, pred_train, label=f'Train R2 = {train_r2}', alpha=0.5)
        ax.scatter(y_test, pred_test, label=f'Test R2 = {test_r2}', alpha=0.5)
        ax.plot([min_v, max_v], [min_v, max_v], c='red', linestyle='--')
        ax.set_title(subtitle)
        ax.legend()

    def get_init_model(self, model_name):
        model = models.build(model_name, input_dim=len(self.config.elements), output_dim=1, activation='elu')
        model.to(self.device)
        return model

    def array_to_dataloader(self, data_X, data_y, batch_size):
        _dataset = TabularDataset(torch.from_numpy(data_X),
                                  torch.from_numpy(data_y))
        return DataLoader(_dataset, batch_size=batch_size, shuffle=True)

    def train_one_epoch(self, model: nn.Module, loader, optimizer, criterion) -> float:
        model.train()
        running = 0.0
        for X, y in loader:
            X = X.to(self.device)
            y = y.to(self.device)
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * X.size(0)
        return running / len(loader.dataset)

    def evaluate(self, model: nn.Module, loader, criterion) -> Tuple[float, np.ndarray, np.ndarray]:
        model.eval()
        total = 0.0
        preds = []
        trues = []
        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                y = y.to(self.device)
                pred = model(X)
                loss = criterion(pred, y)
                total += loss.item() * X.size(0)
                preds.append(pred.detach().cpu().numpy())
                trues.append(y.detach().cpu().numpy())
        avg_loss = total / len(loader.dataset)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        return avg_loss, preds, trues

    def train_by_x_y(self, X_train, X_test, y_train, y_test, model_name):

        batch_size = 8
        epochs = 300
        lr = 1e-2
        weight_decay = 1e-5
        seed = 42
        patience = 30

        model = self.get_init_model(model_name)
        train_loader = self.array_to_dataloader(X_train, y_train, batch_size)
        test_loader = self.array_to_dataloader(X_test, y_test, batch_size)


        criterion = nn.MSELoss()
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=max(5, patience // 3))

        best_loss = float('inf')
        best_state = None
        patience_left = patience

        for epoch in range(1, epochs + 1):
            train_loss = self.train_one_epoch(model, train_loader, optimizer, criterion)
            val_loss, _, _ = self.evaluate(model, test_loader, criterion)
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

        # return model

        test_loss, y_pred, y_true = self.evaluate(model, test_loader, criterion)
        results = self.metrics_from_arrays(y_true, y_pred)

        train_loss, y_pred_train, y_true_train = self.evaluate(model, train_loader, criterion)
        results_train = self.metrics_from_arrays(y_true_train, y_pred_train)

        return model, results, results_train, y_true_train, y_pred_train, y_true, y_pred

    def train_one_col(self, y_col, model_name, col, axes, model_dp):

        kfold_results_train_fp = os.path.join(model_dp, f'kfold_results_train_{model_name}_{y_col}.csv')
        kfold_results_test_fp = os.path.join(model_dp, f'kfold_results_test_{model_name}_{y_col}.csv')
        if not os.path.exists(model_dp):
            os.mkdir(model_dp)
        # best_model_fp = os.path.join(model_dp, f'best_{model_name}.pth')
        # metrics_fp = os.path.join(model_dp, f'metrics_{model_name}.json')

        X_all = np.array(self.data_df[self.config.elements], np.float32)
        y_all = np.array(self.data_df[y_col], np.float32)

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)

        all_model_state_dict = {}

        all_train_results = {"mse": [], "mae": [], "rmse": [], "r2": []}
        all_test_results = {"mse": [], "mae": [], "rmse": [], "r2": []}

        final_train_results = {}
        final_test_results = {}

        # final_train_results = {"mse_mean": [], "mse_min": [], "mse_max": [],
        #                        "mae_mean": [], "mae_min": [], "mae_max": [],
        #                        "rmse_mean": [], "rmse_min": [], "rmse_max": [],
        #                        "r2_mean": [], "r2_min": [], "r2_max": []}
        # final_train_results = {"mse_mean": [], "mse_min": [], "mse_max": [],
        #                        "mae_mean": [], "mae_min": [], "mae_max": [],
        #                        "rmse_mean": [], "rmse_min": [], "rmse_max": [],
        #                        "r2_mean": [], "r2_min": [], "r2_max": []}
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X_all)):
            print(f"\n=== 第 {fold + 1} 折 ===")

            # 分割数据
            X_train_fold, X_val_fold = X_all[train_idx], X_all[val_idx]
            y_train_fold, y_val_fold = y_all[train_idx], y_all[val_idx]

            this_model, results_test, results_train, y_true_train, y_pred_train, y_true_test, y_pred_test = self.train_by_x_y(X_train_fold, X_val_fold, y_train_fold, y_val_fold, model_name)
            all_model_state_dict[f'F{fold}'] = this_model.state_dict()
            for key in results_train.keys():
                all_train_results[key].append(results_train[key])
                all_test_results[key].append(results_test[key])
            ax = axes[fold, col]
            self.create_plot(ax, f"{model_name} ({fold})", y_true_train, y_pred_train, y_true_test, y_pred_test)
        torch.save(all_model_state_dict, os.path.join(model_dp, f'kfold_model_state_dict_{model_name}_{y_col}.pth'))
        all_train_results_df = pd.DataFrame(all_train_results)
        all_test_results_df = pd.DataFrame(all_test_results)
        all_train_results_df.to_csv(kfold_results_train_fp, index=False, encoding='utf-8')
        all_test_results_df.to_csv(kfold_results_test_fp, index=False, encoding='utf-8')

        for key in all_train_results.keys():
            min_train_value = all_train_results_df[key].min()
            max_train_value = all_train_results_df[key].max()
            mean_train_value = all_train_results_df[key].mean()

            min_test_value = all_test_results_df[key].min()
            max_test_value = all_test_results_df[key].max()
            mean_test_value = all_test_results_df[key].mean()

            final_train_results[f"{key}_mean"] = mean_train_value
            final_train_results[f"{key}_min"] = min_train_value
            final_train_results[f"{key}_max"] = max_train_value

            final_test_results[f"{key}_mean"] = mean_test_value
            final_test_results[f"{key}_min"] = min_test_value
            final_test_results[f"{key}_max"] = max_test_value
        return final_train_results, final_test_results

    def train_all(self):
        for y_col in ['rate_limiting_barrier', 'H', 'OH', 'H2O', 's1', 's2']:

            fig, axes = plt.subplots(5, 4, figsize=(12, 15))
            model_dp = os.path.join(self.config.root, f'ITER-{self.idx}', f'ml_{y_col}')
            fig_fp = os.path.join(model_dp, f"kfold_fig_{y_col}.jpg")
            final_train_results_fp = os.path.join(model_dp, f"kfold_final_results_train_{y_col}.csv")
            final_test_results_fp = os.path.join(model_dp, f"kfold_final_results_test_{y_col}.csv")
            final_train_results = {'model_name': []}
            final_test_results = {'model_name': []}
            for col, model_name in enumerate(['mlp', 'resnet', 'highway', 'cnn1d']):

                train_result, test_result = self.train_one_col(y_col, model_name, col, axes, model_dp)
                for key in train_result.keys():
                    if key not in final_train_results:
                        final_train_results[key] = []
                    final_train_results[key].append(train_result[key])
                    if key not in final_test_results:
                        final_test_results[key] = []
                    final_test_results[key].append(test_result[key])

                final_train_results['model_name'].append(model_name)
                final_test_results['model_name'].append(model_name)

            fig.supxlabel('Actual Value')
            fig.supylabel('Predicted Value')
            plt.tight_layout()
            plt.savefig(fig_fp, dpi=300)
            plt.close('all')

            # print(final_train_results)
            final_train_results_df = pd.DataFrame(final_train_results)
            final_test_results_df = pd.DataFrame(final_test_results)
            final_train_results_df.to_csv(final_train_results_fp, index=False, encoding='utf-8')
            final_test_results_df.to_csv(final_test_results_fp, index=False, encoding='utf-8')

    def train_by_x_y_without_test(self, X_train, y_train, model_name, ax, target):
        model_fp = self.config.best_model_state_fp.replace('[ITER]', str(self.idx)).replace('[TARGET]', target).replace('[MODEL_NAME]', model_name)
        results_fp = self.config.best_model_results_fp.replace('[ITER]', str(self.idx)).replace('[TARGET]', target).replace('[MODEL_NAME]', model_name)

        batch_size = 8
        epochs = 300
        lr = 1e-2
        weight_decay = 1e-5
        seed = 42
        patience = 30

        model = self.get_init_model(model_name)
        train_loader = self.array_to_dataloader(X_train, y_train, batch_size)
        criterion = nn.MSELoss()
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=max(5, patience // 3))

        best_loss = float('inf')
        best_state = None
        patience_left = patience

        for epoch in range(1, epochs + 1):
            train_loss = self.train_one_epoch(model, train_loader, optimizer, criterion)
            scheduler.step(train_loss)
            if train_loss < best_loss - 1e-6:
                best_loss = train_loss
                best_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in
                              model.state_dict().items()}
                patience_left = patience
            else:
                patience_left -= 1
            print(
                f"Epoch {epoch:04d} | train_loss={train_loss:.6f} val_loss={train_loss:.6f} lr={optimizer.param_groups[0]['lr']:.2e}")
            if patience_left <= 0:
                print("Early stopping.")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        train_loss, y_pred_train, y_true_train = self.evaluate(model, train_loader, criterion)
        results_train = self.metrics_from_arrays(y_true_train, y_pred_train)
        with open(results_fp, 'w')as f:
            json.dump(results_train, f, indent=4)
        torch.save(model.state_dict(), model_fp)

        self.create_plot_without_test(ax, f"{target} ({model_name})", y_true_train, y_pred_train)

    def train_best(self):
        with open(self.config.selected_models_fp.replace('[ITER]', str(self.idx)), 'r')as f:
            selected_models = json.load(f)

        fig, axes = plt.subplots(2, 3, figsize=(9, 6))
        for n, (target, model_name) in enumerate(selected_models.items()):
            row = n // 3
            col = n % 3
            ax = axes[row, col]
            # if target in ['s1', 's2']:
            #     continue

            X_all = np.array(self.data_df[self.config.elements], np.float32)
            y_all = np.array(self.data_df[target], np.float32)
            self.train_by_x_y_without_test(X_all, y_all, model_name, ax, target)
        for i in range(5, 2 * 3):
            row = i // 3
            col = i % 3
            axes[row, col].set_visible(False)
        fig.supxlabel('Actual Value')
        fig.supylabel('Predicted Value')
        plt.tight_layout()
        plt.savefig(self.config.best_model_fig_fp.replace('[ITER]', str(self.idx)), dpi=300)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config_v2.json')
    nmt = NNMLTrain(conf, 2)
    # nmt.train_all()
    nmt.train_best()
