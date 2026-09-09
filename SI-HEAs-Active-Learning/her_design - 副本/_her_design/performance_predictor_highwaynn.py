
from her_design.performance_predictor_base import PerformancePredictorBase
import torch.nn as nn


# 定义Highway网络
class HighwayNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(HighwayNN, self).__init__()
        self.hidden_layer = nn.Linear(input_size, hidden_size)  # 非线性变换部分
        self.gate_layer = nn.Linear(input_size, hidden_size)    # 门控单元
        self.input_transform = nn.Linear(input_size, hidden_size)  # 投影输入到hidden_size
        self.output_layer = nn.Linear(hidden_size, 1)           # 输出层
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h = self.relu(self.hidden_layer(x))  # 非线性变换
        t = self.sigmoid(self.gate_layer(x))  # 门控单元
        c = 1 - t  # Complement gate
        x_proj = self.input_transform(x)  # 将输入x投影到hidden_size维度
        highway_out = h * t + x_proj * c  # Highway公式
        out = self.output_layer(highway_out)  # 输出层
        return out


class PerformancePredictor(PerformancePredictorBase):

    def __init__(self):
        self.model = HighwayNN(5, 10)
        PerformancePredictorBase.__init__(self, self.model, "HighwayNN")


if __name__ == '__main__':
    pass

