import os

import random
import numpy as np
import pandas as pd
import torch
from cuspy import ConfigUtils
from matplotlib import pyplot as plt

from her_design_test_step.data_model_utils import DataModelUtils
from her_design_test_step.train_only import TrainAndVal
from her_design_test_step.gloss_algorithm import GLOSSAlgorithm


def setup_reproducibility(seed=36):
    """
    设置完整的可复现环境

    Args:
        seed (int): 随机种子值
    """
    # 1. Python内置random
    random.seed(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. PyTorch CPU
    torch.manual_seed(seed)

    # 4. PyTorch GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 5. Python hash种子
    os.environ['PYTHONHASHSEED'] = str(seed)

    # 6. CUDA确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    # 7. PyTorch确定性算法
    try:
        torch.use_deterministic_algorithms(True)
    except:
        # 旧版本PyTorch可能不支持
        pass


class TestStepProcess:

    def __init__(self, config, step, is_pure_exp, theo_num, is_random=False):
        self.config = config
        self.step = step
        self.is_pure_exp = is_pure_exp
        self.theo_num = theo_num
        self.random_state = 36
        self.is_random = is_random

        key = "pure_exp" if is_pure_exp else f"theo{theo_num}_exp"
        if is_random:
            key = "random"
        self.label = f"{key}_step{step}"
        self.process_dp = self.config.process_dp.replace('PROJ', self.label)
        if not os.path.exists(self.process_dp):
            os.makedirs(self.process_dp)
        self.EXP_DATA_FP = os.path.join(self.process_dp, f"EXP_{self.label}_IDX.csv")

        self.batch_size = max(step // 4, 2)
        if not is_pure_exp and not is_random:
            self.batch_size = 10
        print(f"batch_size: {self.batch_size}")

    def exp(self, idx):
        if idx == 0:
            exp_df = pd.read_csv(self.config.init_exp_fp)
            exp_df = exp_df.sample(n=self.step, random_state=self.random_state)
            exp_df['Y'] = exp_df['Over Potential/mV']
        else:
            exp_df = DataModelUtils.load_recommend(self.config, self.label, idx-1)
            exp_df['Y'] = exp_df['Exp Over Potential (mV)']
        exp_df.to_csv(self.EXP_DATA_FP.replace('IDX', str(idx)), index=False)
        return exp_df

    def theo(self, idx):
        pass

    def train_ml(self, idx):
        if self.is_random:
            X, y = DataModelUtils.load_exp_data(self.process_dp, self.label, max_idx=idx)
            return X
        if idx > 0 or 'pure' in self.label:
            X, y = DataModelUtils.load_exp_data(self.process_dp, self.label, max_idx=idx)
            TrainAndVal.process_train_only(X, y, self.config, self.label, idx, self.batch_size)
        else:
            X, y = DataModelUtils.load_theo_data(self.config.init_theo_fp)
            TrainAndVal.process_train_only(X, y, self.config, self.label, idx, self.batch_size)
        return X

    def sample(self, idx, explored_x):
        if self.is_random:
            GLOSSAlgorithm.recommend_random(explored_x, self.config, self.label, idx, self.step)
        else:
            model = DataModelUtils.load_model_for_test(self.config, self.label, idx)
            model.to(torch.device('cpu'))
            GLOSSAlgorithm.get_recommend(model, explored_x, self.config, self.label, idx, self.step)

    def process(self):
        virtual_exp_space, virtual_exp = DataModelUtils.load_virtual_x_space(self.config)
        # plt.hist(virtual_exp, bins=100)
        # plt.show()
        for i in range(10):
            if i == 0 and not self.is_pure_exp and not self.is_random:
                print(f"跳过理论模型的训练")
                self.sample(0, [])
            else:
                if i == 0 and not self.is_pure_exp and not self.is_random:
                    self.theo(i)
                else:
                    self.exp(i)
                explored_x = self.train_ml(i)
                # explored_x = []
                self.sample(i, explored_x)


if __name__ == '__main__':
    setup_reproducibility(36)
    conf = ConfigUtils.load_config('../config.json').her_step_config
    # for step in [6, 8, 10, 12, 14]:
    for step in [20, 30, 40]:
        tsp = TestStepProcess(conf, step=step, is_pure_exp=True, theo_num=1000, is_random=True)
        tsp.process()
