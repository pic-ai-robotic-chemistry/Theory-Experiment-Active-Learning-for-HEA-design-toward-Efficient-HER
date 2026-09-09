
import torch
import numpy as np
import torch.optim as optim
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ParameterGrid


class TorchUtils:

    # 训练和评估函数
    @classmethod
    def train_and_evaluate(cls, model, train_loader, val_loader, epochs, lr, criterion):
        optimizer = optim.Adam(model.parameters(), lr=lr)
        for epoch in range(epochs):
            model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        # 验证集评估
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                val_preds.append(outputs.numpy())
                val_targets.append(batch_y.numpy())
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        return mean_squared_error(val_targets, val_preds)

    # 网格搜索
    @classmethod
    def grid_search(cls, X, y, param_grid):
        best_params = None
        best_score = float('inf')
        for params in ParameterGrid(param_grid):
            print(f"Testing parameters: {params}")
            # 数据划分
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
            train_loader, val_loader = create_data_loaders(X_train, y_train, X_val, y_val, params['batch_size'])
            # 模型初始化
            model = HighwayNN(input_size=5, hidden_size=params['hidden_size'])
            # 损失函数
            criterion = nn.MSELoss()
            # 训练和评估
            val_score = train_and_evaluate(model, train_loader, val_loader, params['epochs'], params['lr'], criterion)
            print(f"Validation MSE: {val_score}")
            # 保存最佳参数
            if val_score < best_score:
                best_score = val_score
                best_params = params
        return best_params, best_score
