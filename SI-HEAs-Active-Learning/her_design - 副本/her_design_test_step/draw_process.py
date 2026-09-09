
import os

import numpy as np
import pandas as pd
from cuspy import ConfigUtils
from matplotlib import pyplot as plt


class DrawProcess:

    def __init__(self, config):
        self.config = config

    def load_min_values_by_process(self, label):
        process_dp = self.config.process_dp.replace('PROJ', label)
        res_min_values = []
        xs = []
        gap = 0
        for idx in range(10):
            exp_data_fp = os.path.join(process_dp, f"EXP_{label}_{idx}.csv")
            print(exp_data_fp)
            if not os.path.exists(exp_data_fp):
                # res_min_values.append(0)
                gap = 1
                continue
            exp_data_df = pd.read_csv(exp_data_fp)
            min_value = exp_data_df['Y'].min()
            res_min_values.append(min_value)
            xs.append(idx)
        xs = np.array(xs)
        # xs = xs - gap
        return xs, np.array(res_min_values)

    def draw_min_values(self):
        colors = {'pure_exp': 'C0', 'theo1000_exp': 'C2', 'random': 'C1'}
        plt.figure(figsize=(6, 14), dpi=300)
        for key in ['pure_exp', 'theo1000_exp', 'random']:
            for s, step in enumerate([6, 8, 10, 12, 14, 20, 30, 40]):
                label = f"{key}_step{step}"
                xs, min_values = self.load_min_values_by_process(label)
                if step == 6:
                    plt.plot(xs, min_values+s*20, label=key, c=colors[key])
                else:
                    plt.plot(xs, min_values+s*20, c=colors[key])
        plt.xlabel('Iteration Number')
        plt.ylabel('Min Over Potential')
        plt.yticks([20, 40, 60, 80, 100, 120, 140, 160], ['20', '20', '20', '20', '20', '20', '20', '20'])
        plt.legend()
        plt.show()


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_step_config
    dp = DrawProcess(conf)
    dp.draw_min_values()
