import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

# from her_design.res_net import ResNet as Model
from her_design.highway_nn import NNModel as Model
from her_design.highway_nn import TransferLearningNNModel as TransferLearningModel
from her_design_test_step.data_model_utils import DataModelUtils
from cuspy import ConfigUtils

np.random.seed(36)


class TrainAndVal:

    @classmethod
    def get_dataloader(cls, X, y, batch_size):
        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32),
                                torch.tensor(y, dtype=torch.float32))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        return dataloader

    @classmethod
    def process(cls, X, y, config, label, idx, batch_size):
        device = torch.device(config.device)
        model = DataModelUtils.load_model_for_train(config, label, idx)
        model_fp = DataModelUtils.get_model_fp(config, label, idx)
        process_dp = config.process_dp.replace('PROJ', label)
        y = DataModelUtils.normalize(y, process_dp, label, idx)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=36)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
        train_dataloader = cls.get_dataloader(X_train, y_train, batch_size)
        val_dataloader = cls.get_dataloader(X_val, y_val, batch_size)

        cls.train(model, train_dataloader, criterion, optimizer, device)
        cls.val(model, val_dataloader, criterion, device)
        torch.save(model.state_dict(), model_fp)

    @classmethod
    def train(cls, model, train_dataloader, criterion, optimizer, device):
        model.train()
        for epoch in range(200):
            total_loss = 0.0
            for inputs, targets in train_dataloader:
                inputs = inputs.to(device)
                optimizer.zero_grad()
                outputs = model(inputs).squeeze(1).to(device)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{200}], Loss: {total_loss / len(train_dataloader):.4f}")

    @classmethod
    def val(cls, model, val_dataloader, criterion, device):
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_dataloader:
                inputs = inputs.to(device)
                outputs = model(inputs).squeeze(1).to('cpu')
                loss = criterion(outputs, targets)
                total_loss += loss.item()
        print(f"Loss: {total_loss / len(val_dataloader):.4f}")


if __name__ == '__main__':
    pass
