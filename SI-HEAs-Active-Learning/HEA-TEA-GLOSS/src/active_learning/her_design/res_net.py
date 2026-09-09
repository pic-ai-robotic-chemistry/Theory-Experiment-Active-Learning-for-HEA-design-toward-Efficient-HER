import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split


# 定义残差块
class ResidualBlock(nn.Module):
    def __init__(self, input_dim):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(input_dim, input_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(input_dim, input_dim)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)  # 添加 Dropout
        out = self.fc2(out)
        out += residual
        out = self.relu(out)
        return out


# 定义残差深度神经网络
class ResNet(nn.Module):
    def __init__(self, num_blocks=5):
        super(ResNet, self).__init__()
        self.input_layer = nn.Linear(5, 128)
        self.relu = nn.ReLU()
        self.res_blocks = nn.Sequential(*[ResidualBlock(128) for _ in range(num_blocks)])
        self.output_layer = nn.Linear(128, 1)

    def forward(self, x):
        out = self.input_layer(x)
        out = self.relu(out)
        out = self.res_blocks(out)
        out = self.output_layer(out)
        return out
