import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

# from her_design.res_net import ResNet as Model
from her_design.highway_nn import NNModel as Model
from her_design.highway_nn import TransferLearningNNModel as TransferLearningModel
from her_design.data_model_utils import DataModelUtils
from cuspy import ConfigUtils

np.random.seed(32)


class TrainAndVal:

    def __init__(self, config, idx, transfer = True):
        self.config = config
        self.idx = idx
        self.batch_size = 10 if idx == 0 else 2
        self.device = torch.device(self.config.device)
        if (idx == 0 and config.proj != 'theo-exp-tra') or config.proj == 'pure' or not transfer:
            self.model = Model(is_exp=idx > 1).to(self.device)
            print(f"{config.proj} {idx} is training.")
        elif config.proj == 'theo-exp-tra':
            self.model = TransferLearningModel(is_exp=idx > 1).to(self.device)
            self.model.load_state_dict(DataModelUtils.load_theo_model_state(config))
            print(f"{config.proj} {idx} is transfer learning from theo.")
        else:
            self.model = TransferLearningModel(is_exp=idx > 1).to(self.device)
            self.model.load_state_dict(DataModelUtils.load_model_state(config, 0))
            print(f"{config.proj} {idx} is transfer learning.")
        self.model.eval()

    def get_dataloader(self, X, y):
        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32),
                                torch.tensor(y, dtype=torch.float32))
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        return dataloader

    def process_tot(self):
        X, y = DataModelUtils.load_all_exp_data_ignore_proj(self.config)
        y = DataModelUtils.normalize(config=self.config, idx='tot', y=y)
        # X, y = DataModelUtils.load_all_exp_data(self.config, self.idx)
        # y = DataModelUtils.normalize(config=self.config, idx=self.idx, y=y)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=32)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        train_dataloader = self.get_dataloader(X_train, y_train)
        val_dataloader = self.get_dataloader(X_val, y_val)

        self.train(train_dataloader, criterion, optimizer)
        self.val(val_dataloader, criterion)
        torch.save(self.model.state_dict(), self.config.tot_model_fp)

    def process(self):
        X, y = DataModelUtils.load_data(self.config, self.idx)
        # X = DataModelUtils.normalize_x(X)
        # X, y = DataModelUtils.load_all_exp_data(self.config, self.idx)
        y = DataModelUtils.normalize(config=self.config, idx=self.idx, y=y)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=32)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.0005, weight_decay=1e-4)
        train_dataloader = self.get_dataloader(X_train, y_train)
        val_dataloader = self.get_dataloader(X_val, y_val)

        self.train(train_dataloader, criterion, optimizer)
        self.val(val_dataloader, criterion)
        torch.save(self.model.state_dict(), self.config.model_fp.replace('IDX', str(self.idx)))

    def train(self, train_dataloader, criterion, optimizer):
        self.model.train()
        for epoch in range(200):
            total_loss = 0.0
            for inputs, targets in train_dataloader:
                inputs = inputs.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(inputs).squeeze(1).to('cpu')
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{200}], Loss: {total_loss / len(train_dataloader):.4f}")

    def val(self, val_dataloader, criterion):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_dataloader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs).squeeze(1).to('cpu')
                loss = criterion(outputs, targets)
                total_loss += loss.item()
        print(f"Loss: {total_loss / len(val_dataloader):.4f}")


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    tav = TrainAndVal(conf, 0, transfer=True)
    tav.process()
    # tav.process_tot()
