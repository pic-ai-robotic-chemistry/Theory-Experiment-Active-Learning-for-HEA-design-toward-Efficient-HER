
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


@dataclass
class Split:
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    x_scaler: "Standardizer"
    y_scaler: "Standardizer"


class Standardizer:
    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None, eps: float = 1e-8):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = None if std is None else np.asarray(std, dtype=np.float64)
        self.eps = eps

    def fit(self, x: np.ndarray):
        # return self
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0)
        self.std[self.std < self.eps] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        # return x
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        # return x
        return x * self.std + self.mean


class TabularDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X.float()
        self.y = y.float().view(-1, 1)

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class TorchUtils:

    def __init__(self):
        pass

    @classmethod
    def load_prev_theo_data(cls, config, idx):
        res_df = None
        for i in range(1, idx+1):
            theo_fp = config.results_for_theo_fp.replace('[ITER]', str(i))
            _df = pd.read_csv(theo_fp, encoding='utf-8')
            if res_df is None:
                res_df = _df
            else:
                res_df = pd.concat([res_df, _df])
        return res_df

    @classmethod
    def load_dataset(cls, config, idx, target_col: str,
                     test_size: float = 0.2,
                     seed: int = 42) -> Split:
        feature_cols = config.elements
        df = cls.load_prev_theo_data(config, idx)
        # Drop rows with missing values in required columns
        cols = [target_col] + feature_cols

        X = df[feature_cols].to_numpy(dtype=np.float32)
        y = df[target_col].to_numpy(dtype=np.float32).reshape(-1, 1)

        # Shuffle
        rng = np.random.RandomState(seed)
        indices = np.arange(len(X))
        rng.shuffle(indices)
        X = X[indices]
        y = y[indices]

        n = len(X)
        n_test = int(round(n * test_size))
        n_train = n - n_test
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]

        # Standardize based on train stats
        x_scaler = Standardizer().fit(X_train)
        y_scaler = Standardizer().fit(y_train)
        X_train_s = x_scaler.transform(X_train)
        X_test_s = x_scaler.transform(X_test)
        y_train_s = y_scaler.transform(y_train)
        y_test_s = y_scaler.transform(y_test)

        return Split(
            X_train=torch.from_numpy(X_train_s),
            y_train=torch.from_numpy(y_train_s),
            X_test=torch.from_numpy(X_test_s),
            y_test=torch.from_numpy(y_test_s),
            x_scaler=x_scaler,
            y_scaler=y_scaler,
        )

    @classmethod
    def make_loaders(cls, split: Split, batch_size: int = 8) -> Tuple[DataLoader, DataLoader]:
        train_ds = TabularDataset(split.X_train, split.y_train)
        test_ds = TabularDataset(split.X_test, split.y_test)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader

    @classmethod
    def get_device(cls) -> torch.device:
        return torch.device('cpu')
        # return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
