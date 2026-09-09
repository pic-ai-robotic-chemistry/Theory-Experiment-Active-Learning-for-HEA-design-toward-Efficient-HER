import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


class KFold4NN:

    def __init__(self, config, idx):
        self.config = config
        self.idx = idx


    def k_fold_cross_validation(self, model, X, y, k=5, epochs=100, batch_size=8, lr=0.001, random_state=42):
        """
        执行K折交叉验证

        参数:
        - model_class: 模型类（未实例化）
        - X: 输入特征 (numpy数组或tensor)
        - y: 目标值 (numpy数组或tensor)
        - k: 折数，默认5
        - epochs: 训练轮数
        - batch_size: 批次大小
        - lr: 学习率
        - random_state: 随机种子
        """

        # 转换为numpy数组（如果是tensor）
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(y, torch.Tensor):
            y = y.numpy()

        # 设置设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # K折分割器
        kfold = KFold(n_splits=k, shuffle=True, random_state=random_state)

        # 存储每折的结果
        fold_results = {
            'train_mse': [],
            'val_mse': [],
            'train_mae': [],
            'val_mae': [],
            'train_r2': [],
            'val_r2': []
        }

        print(f"开始{k}折交叉验证...")

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            print(f"\n=== 第 {fold + 1} 折 ===")

            # 分割数据
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]

            # 数据标准化
            scaler_X = StandardScaler()
            scaler_y = StandardScaler()

            X_train_scaled = scaler_X.fit_transform(X_train_fold)
            X_val_scaled = scaler_X.transform(X_val_fold)
            y_train_scaled = scaler_y.fit_transform(y_train_fold.reshape(-1, 1)).flatten()
            y_val_scaled = scaler_y.transform(y_val_fold.reshape(-1, 1)).flatten()

            # 转换为tensor
            X_train_tensor = torch.FloatTensor(X_train_scaled)
            y_train_tensor = torch.FloatTensor(y_train_scaled)
            X_val_tensor = torch.FloatTensor(X_val_scaled)
            y_val_tensor = torch.FloatTensor(y_val_scaled)

            # 创建数据加载器
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

            # 初始化模型
            model = model_class(input_dim=X.shape[1], output_dim=1)
            model.to(device)

            # 优化器和损失函数
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.MSELoss()

            # 训练模型
            model.train()
            for epoch in range(epochs):
                epoch_loss = 0.0
                for batch_X, batch_y in train_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                    optimizer.zero_grad()
                    outputs = model(batch_X).squeeze()
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()

                # 每50轮打印一次损失
                if (epoch + 1) % 50 == 0:
                    print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / len(train_loader):.6f}")

            # 评估模型
            def evaluate_model(data_loader, scaler_y_obj, original_y):
                model.eval()
                predictions = []
                with torch.no_grad():
                    for batch_X, _ in data_loader:
                        batch_X = batch_X.to(device)
                        pred = model(batch_X).squeeze()
                        predictions.append(pred.cpu().numpy())

                predictions = np.concatenate(predictions)
                # 反标准化预测值
                predictions_original = scaler_y_obj.inverse_transform(predictions.reshape(-1, 1)).flatten()

                # 计算指标
                mse = mean_squared_error(original_y, predictions_original)
                mae = mean_absolute_error(original_y, predictions_original)
                r2 = r2_score(original_y, predictions_original)

                return mse, mae, r2, predictions_original

            # 评估训练集和验证集
            train_mse, train_mae, train_r2, train_pred = evaluate_model(train_loader, scaler_y, y_train_fold)
            val_mse, val_mae, val_r2, val_pred = evaluate_model(val_loader, scaler_y, y_val_fold)

            # 存储结果
            fold_results['train_mse'].append(train_mse)
            fold_results['val_mse'].append(val_mse)
            fold_results['train_mae'].append(train_mae)
            fold_results['val_mae'].append(val_mae)
            fold_results['train_r2'].append(train_r2)
            fold_results['val_r2'].append(val_r2)

            print(f"训练集 - MSE: {train_mse:.6f}, MAE: {train_mae:.6f}, R²: {train_r2:.6f}")
            print(f"验证集 - MSE: {val_mse:.6f}, MAE: {val_mae:.6f}, R²: {val_r2:.6f}")

        # 计算平均结果和标准差
        results_summary = {}
        for metric in fold_results:
            mean_val = np.mean(fold_results[metric])
            std_val = np.std(fold_results[metric])
            results_summary[metric] = {'mean': mean_val, 'std': std_val}

        return fold_results, results_summary

    # 绘制结果函数
    def plot_cv_results(self, fold_results):
        """绘制交叉验证结果"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        metrics = [('MSE', 'train_mse', 'val_mse'),
                   ('MAE', 'train_mae', 'val_mae'),
                   ('R²', 'train_r2', 'val_r2')]

        for i, (name, train_key, val_key) in enumerate(metrics):
            folds = range(1, len(fold_results[train_key]) + 1)
            axes[i].plot(folds, fold_results[train_key], 'o-', label='训练集', color='blue')
            axes[i].plot(folds, fold_results[val_key], 's-', label='验证集', color='red')
            axes[i].set_xlabel('折数')
            axes[i].set_ylabel(name)
            axes[i].set_title(f'{name} 跨折变化')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


    def print_cv_summary(self, results_summary):
        """打印交叉验证汇总结果"""
        print("\n" + "=" * 60)
        print("5折交叉验证结果汇总")
        print("=" * 60)

        for metric, values in results_summary.items():
            metric_name = metric.replace('_', ' ').title()
            print(f"{metric_name:15}: {values['mean']:.6f} ± {values['std']:.6f}")