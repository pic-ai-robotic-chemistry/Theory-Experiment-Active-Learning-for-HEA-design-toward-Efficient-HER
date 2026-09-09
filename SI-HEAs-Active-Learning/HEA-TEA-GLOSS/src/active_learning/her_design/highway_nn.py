from torch import nn
from torch.nn import Sequential
from torch.nn import functional as F

class Highway(nn.Module):

    def __init__(self, input_size):
        super(Highway, self).__init__()
        self.func = nn.ReLU() # relu
        self.proj = nn.Linear(input_size, input_size)
        self.transform = nn.Linear(input_size, input_size)
        self.transform.bias.data.fill_(-2.0)

    def forward(self, in_data):
        proj_result = self.func(self.proj(in_data))
        proj_gate = self.func(self.transform(in_data))
        gated = (proj_gate * proj_result) + ((1 - proj_gate) * in_data)
        return gated


class NNModel(nn.Module):

    # 类的构造方法，在后续运行NNModel(13)的时候，就会自动调用这一方法
    # self指的是实例本身, num_features是我们定义的传入参数：
    # 例如当我们运行 model = NNModel(13)，13就是num_features，self 就是model自身
    def __init__(self, num_features=5, size_hide=128, num_hide_layers=10, num_exp_layers=5, is_exp=False):
        # 下面这一行是运行父类(nn.Module)的构造方法
        super(NNModel, self).__init__()

        # 定义多个全连接层
        self.l1 = nn.Linear(num_features, size_hide)
        self.hide_layers = Sequential(*[Highway(size_hide) for _ in range(num_hide_layers)])
        self.exp_layers = Sequential(*[Highway(size_hide) for _ in range(num_exp_layers)])
        self.l2 = nn.Linear(size_hide, 1)
        self.is_exp = is_exp

    # 后续我们使用 model = NNModel(13)实例化了一个模型之后，
    # 使用 pred = model(features)即可获得预测值，
    # 其中 model(features) 时，就是在运行下方的forward方法
    def forward(self, features):
        x = F.relu(self.l1(features)) # relu
        y = self.hide_layers(x)
        if self.is_exp:
            y = self.exp_layers(y)
        y = F.relu(self.l2(y)) # relu
        # y = F.sigmoid(self.l2(y))
        return y


# 迁移学习模型
class TransferLearningNNModel(NNModel):

    def __init__(self, is_exp):
        super(TransferLearningNNModel, self).__init__(is_exp=is_exp)

        # 冻结 hide_layers 的参数
        for param in self.hide_layers.parameters():
            param.requires_grad = False

    def forward(self, features):
        x = F.relu(self.l1(features))  # relu
        y = self.hide_layers(x)
        if self.is_exp:
            y = self.exp_layers(y)
        y = F.relu(self.l2(y))  # relu
        # y = F.sigmoid(self.l2(y))
        return y
