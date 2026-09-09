import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error

# from her_design.res_net import ResNet as Model
from her_design.highway_nn import NNModel as Model
from her_design.highway_nn import TransferLearningNNModel as TransferLearningModel
from her_design_test_step.data_model_utils import DataModelUtils
from cuspy import ConfigUtils

np.random.seed(36)


class TrainAndVal:

    @classmethod
    def load_model(cls, config, label, idx):
        if idx == 0 and 'theo' in label:
            model = Model(is_exp=False).to(config.device)
            print(f"{label} {idx} is training (is_exp=False).")
        elif idx > 0 and 'theo' in label:
            model = TransferLearningModel(is_exp=True).to(config.device)
            model.load_state_dict(DataModelUtils.load_model_state(config, label, 0))
            print(f"{label} {idx} is transfer learning from {label} {idx}.")
        else:
            model = Model(is_exp=True).to(config.device)
            if idx > 0:
                model.load_state_dict(DataModelUtils.load_model_state(config, label, idx-1))
                print(f"load state dict from {label} {idx-1}.")
            print(f"{label} {idx} is training (is_exp=True).")
        return model

    @classmethod
    def get_dataloader(cls, X, y, batch_size):
        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32),
                                torch.tensor(y, dtype=torch.float32))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        return dataloader

    @classmethod
    def process_train_only(cls, X, y, config, label, idx, batch_size):
        device = torch.device(config.device)
        model = cls.load_model(config, label, idx)
        model_fp = DataModelUtils.get_model_fp(config, label, idx)
        process_dp = config.process_dp.replace('PROJ', label)
        y = DataModelUtils.normalize(y, process_dp, label, idx)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
        train_dataloader = cls.get_dataloader(X, y, batch_size)

        cls.train(model, train_dataloader, criterion, optimizer, device)

        model.eval()
        model = model.cpu()
        pred = model(torch.tensor(X, dtype=torch.float)).detach().cpu().numpy()
        r2 = r2_score(y, pred)
        mae = mean_absolute_error(y, pred)
        print(f"r2 = {r2}, mae = {mae}")
        result = {'R2': r2, 'MAE': mae}
        DataModelUtils.save_model(model, result, config, label, idx)

        plt.scatter(pred, y)
        plt.plot([0, 1], [0, 1])
        plt.show()

    @classmethod
    def train(cls, model, train_dataloader, criterion, optimizer, device, epoch_num=200):
        model.train()

        for epoch in range(epoch_num):
            total_loss = 0.0
            for inputs, targets in train_dataloader:
                targets = targets.to(device)
                inputs = inputs.to(device)
                optimizer.zero_grad()
                outputs = model(inputs).squeeze(1).to(device)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{epoch_num}], Loss: {total_loss / len(train_dataloader):.4f}")

        # model.eval()
        # pred = None
        # for inputs, _ in train_dataloader:
        #     inputs = inputs.to(device)
        #     outputs = model(inputs).squeeze(1).to(device)
        #     if pred is None:
        #         pred = outputs
        #     else:
        #         pred = torch.cat((pred, outputs))
        # return pred.to(torch.device('cpu')).detach().numpy()

    @classmethod
    def process_kfold(cls, X, y):
        pass


if __name__ == '__main__':
    pass
