
import math

import numpy as np
import pandas as pd

from cuspy import ConfigUtils


class RatioSampleV2:

    def __init__(self, config):
        self.config = config

    @classmethod
    def get_ratios(cls, tot_num, min_ratio, max_ratio, num_el=5):
        min_num = math.ceil(tot_num * min_ratio)
        max_num = math.floor(tot_num * max_ratio)
        print(f"min_num: {min_num}, max_num: {max_num}")
        stand_gap = int((max_num - min_num) // (num_el - 1))
        sel_range = stand_gap // 5
        sel_range_dis = ((max_num - min_num) - sel_range * 5) // 4
        stand_sel_ranges = []
        for i in range(num_el):
            start = min_num + (sel_range + sel_range_dis) * i
            end = min((start + sel_range), max_num)
            stand_sel_ranges.append((start, end))
        print(1)

    def get_all_ratios(self, min_ratio, max_ratio):
        grid_size = 31  # 网格分辨率
        grid = np.linspace(min_ratio, max_ratio, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点
        np.save(self.config.all_ratios_fp, mesh)

    def is_ratio_valid_for_init_theo(self, ratios):
        ratio_nodes = [0.05, 0.13, 0.20, 0.27, 0.35]
        gap = 0.005
        ratio_sel_range = [(0.05, 0.05 + gap),
                           (0.13 - gap, 0.13 + gap),
                           (0.20 - gap, 0.20 + gap),
                           (0.27 - gap, 0.27 + gap),
                           (0.35 - gap, 0.35)]
        # ratio_sel_range = [(0.05, 0.05), (0.13, 0.13), (0.20, 0.20), (0.28, 0.28), (0.34, 0.34)]
        is_valid = True
        for ratio in ratios:
            if not any([start <= ratio <= end for start, end in ratio_sel_range]):
                is_valid = False
                break
        return is_valid

    def get_init_theo_ratios(self, num_theo):
        all_ratios = np.load(self.config.all_ratios_fp)
        tot_num = 0
        el1_ratios = []
        el2_ratios = []
        el3_ratios = []
        el4_ratios = []
        el5_ratios = []
        for ratios in all_ratios:
            if self.is_ratio_valid_for_init_theo(ratios):
                tot_num += 1
                el1_ratios.append(ratios[0])
                el2_ratios.append(ratios[1])
                el3_ratios.append(ratios[2])
                el4_ratios.append(ratios[3])
                el5_ratios.append(ratios[4])
        res_df = pd.DataFrame({'Ir': el1_ratios, 'Mn': el2_ratios, 'Cr': el3_ratios,
                               'Fe': el4_ratios, 'Cu': el5_ratios})
        res_df.to_csv(self.config.ratios_for_theo_fp.replace('[ITER]', '1'), index=False, encoding='utf-8')
        print(tot_num)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config_v2.json').her_config
    # RatioSampleV2.get_ratios(768, 0.05, 0.35)
    rs = RatioSampleV2(conf)
    # rs.get_all_ratios(0.05, 0.35)
    rs.get_init_theo_ratios(100)
