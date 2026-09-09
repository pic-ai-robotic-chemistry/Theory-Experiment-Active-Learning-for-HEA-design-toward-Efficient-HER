
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from umap import UMAP
import numpy as np
from scipy.ndimage import minimum_filter
import torch
from cuspy import ConfigUtils

from her_design_test_step.data_model_utils import DataModelUtils


class GLOSSAlgorithm:

    MIN_GAP = 0

    def __init__(self):
        pass

    @classmethod
    def calc_min_distance(cls, points, target_points):
        points_extended = points[:, np.newaxis, :]
        target_points_extended = target_points[np.newaxis, :, :]
        distance = np.linalg.norm(points_extended - target_points_extended, axis=2)
        average_distance = np.min(distance, axis=1)
        return average_distance

    @classmethod
    def get_stranger_recommend(cls, x, virtual_exp, y, explored_x, recommended_x, num=10):
        distance = cls.calc_min_distance(x, explored_x)
        score = y - distance

        sorted_indices = np.argsort(score)
        sorted_y = y[sorted_indices]
        sorted_x = x[sorted_indices]
        sorted_virtual_exp = virtual_exp[sorted_indices]
        sorted_distance = distance[sorted_indices]
        recommend_values = []
        recommend_ratios = []
        recommend_virtual_exp = []
        for rank, (value, ratio, distance, virtual_value) in enumerate(zip(sorted_y, sorted_x, sorted_distance, sorted_virtual_exp), start=1):
            if np.isinf(value):
                break
            if any([np.all(np.abs(o_ratio - ratio) <= cls.MIN_GAP) for o_ratio in recommend_ratios]):
                continue
            if any([np.all(np.abs(o_ratio - ratio) <= cls.MIN_GAP) for o_ratio in recommended_x]):
                continue
            print(f"局部推荐：排名 {rank}: 值 = {value:.2f}, 坐标 = {tuple(ratio)}, 距离 = {distance:.2f}")
            recommend_ratios.append(ratio)
            recommend_values.append(value)
            recommend_virtual_exp.append(virtual_value)
            if len(recommend_ratios) >= num:
                break
        return np.array(recommend_ratios), np.array(recommend_values), np.array(recommend_virtual_exp)

    @classmethod
    def get_global_recommend(cls, x, virtual_exp, y, num=20):
        # 按照性能从小到大排序
        sorted_indices = np.argsort(y)
        sorted_y = y[sorted_indices]
        sorted_x = x[sorted_indices]
        sorted_virtual_exp = virtual_exp[sorted_indices]
        recommend_values = []
        recommend_ratios = []
        recommend_virtual_exp = []
        for rank, (value, ratio, virtual_value) in enumerate(zip(sorted_y, sorted_x, sorted_virtual_exp), start=1):
            if np.isinf(value):
                break
            if any([np.all(np.abs(o_ratio - ratio) <= cls.MIN_GAP) for o_ratio in recommend_ratios]):
                continue
            print(f"全局推荐：排名 {rank}: 值 = {value:.2f}, 坐标 = {tuple(ratio)}")
            recommend_ratios.append(ratio)
            recommend_values.append(value)
            recommend_virtual_exp.append(virtual_value)
            if len(recommend_ratios) >= num:
                break
        return np.array(recommend_ratios), np.array(recommend_values), np.array(recommend_virtual_exp)

    @classmethod
    def get_local_recommend(cls, pred_perf_5_dim, grid, global_recommend_ratios, num=10):
        # 寻找局部最低点
        # 使用 minimum_filter 找到局部最小值
        filtered_tensor = minimum_filter(pred_perf_5_dim, size=3, mode='constant', cval=np.inf)

        # 找到局部最低点的位置
        local_minima = (pred_perf_5_dim == filtered_tensor) & (pred_perf_5_dim != np.inf)
        minima_indices = np.argwhere(local_minima)

        # 提取局部最低点的值和对应的坐标
        local_minima_values = pred_perf_5_dim[local_minima]
        local_minima_coords = [grid[idx] for idx in minima_indices.T]

        # 打印结果
        recommend_ratios = []
        recommend_values = []
        for value, coord in zip(local_minima_values, zip(*local_minima_coords)):
            if any([all([abs(r - c) < 0.04 for r, c in zip(ratios, coord)]) for ratios in recommend_ratios]):
                continue
            if any([all([abs(r - c) < 0.04 for r, c in zip(ratios, coord)]) for ratios in global_recommend_ratios]):
                continue
            print(f"局部最低点值: {value}, 对应的坐标: {coord}")
            recommend_ratios.append(coord)
            recommend_values.append(value)
            if len(recommend_ratios) >= num:
                break
        return recommend_ratios, recommend_values

    @classmethod
    def recommend_random(cls, explored_ratios, config, label, idx, step):
        virtual_exp_space, virtual_exp = DataModelUtils.load_virtual_x_space(config)
        idxes = np.argsort(virtual_exp)
        random_indices = np.random.choice(idxes, size=len(idxes), replace=False)
        random_virtual_exp_space = virtual_exp_space[random_indices]
        random_virtual_exp = virtual_exp[random_indices]
        recommend_values = []
        recommend_ratios = []
        for ratios, value in zip(random_virtual_exp_space, random_virtual_exp):
            if np.isinf(value):
                break
            if any([all([abs(r - c) <= cls.MIN_GAP for r, c in zip(ratios, o_ratio)]) for o_ratio in recommend_ratios]):
                continue
            if any([all([abs(r - c) <= cls.MIN_GAP for r, c in zip(ratios, o_ratio)]) for o_ratio in explored_ratios]):
                continue
            recommend_values.append(value)
            recommend_ratios.append(ratios)
            if len(recommend_values) >= step:
                break
        recommend_values = np.array(recommend_values)
        recommend_ratios = np.array(recommend_ratios)

        recommend_df = pd.DataFrame({'ID': list(range(1, len(recommend_values) + 1)),
                                     'Au': [f'{v:.2f}' for v in recommend_ratios[:, 0]],
                                     'Cu': [f'{v:.2f}' for v in recommend_ratios[:, 1]],
                                     'Pd': [f'{v:.2f}' for v in recommend_ratios[:, 2]],
                                     'Pt': [f'{v:.2f}' for v in recommend_ratios[:, 3]],
                                     'Ir': [f'{v:.2f}' for v in recommend_ratios[:, 4]],
                                     'Predicted Over Potential (mV)': recommend_values,
                                     'Exp Over Potential (mV)': recommend_values})
        DataModelUtils.save_recommend(recommend_df, config, label, idx)


    @classmethod
    def get_recommend(cls, model, explored_ratios, config, label, idx, step):

        strange_num = step // 2
        global_num = step - strange_num

        if len(explored_ratios) == 0:
            global_num = step
            strange_num = 0

        virtual_exp_space, virtual_exp = DataModelUtils.load_virtual_x_space(config)

        pred_perf = model(torch.tensor(virtual_exp_space, dtype=torch.float)).detach().numpy().flatten()
        global_recommend_ratios, global_recommend_values, global_recommend_virtual_exp = cls.get_global_recommend(virtual_exp_space, virtual_exp, pred_perf, num=global_num)
        # explored_ratios = global_recommend_ratios
        if strange_num > 0:
            strange_recommend_ratios, strange_recommend_values, strange_recommend_virtual_exp = cls.get_stranger_recommend(virtual_exp_space, virtual_exp, pred_perf, explored_ratios, global_recommend_ratios, num=strange_num)

            recommend_ratios = np.vstack((global_recommend_ratios, strange_recommend_ratios))
            recommend_values = np.concatenate((global_recommend_values, strange_recommend_values))
            recommend_virtual_exp = np.concatenate((global_recommend_virtual_exp, strange_recommend_virtual_exp))
            recommend_desc = ['global'] * len(global_recommend_values) + ['strange'] * len(strange_recommend_values)
        else:
            recommend_ratios = global_recommend_ratios
            recommend_values = global_recommend_values
            recommend_virtual_exp = global_recommend_virtual_exp
            recommend_desc = ['global'] * len(global_recommend_values)

        recommend_values = DataModelUtils.anti_normalize(recommend_values, config, label, idx)

        recommend_df = pd.DataFrame({'ID': list(range(1, len(recommend_desc)+1)),
                                     'Au': [f'{v:.2f}' for v in recommend_ratios[:, 0]],
                                     'Cu': [f'{v:.2f}' for v in recommend_ratios[:, 1]],
                                     'Pd': [f'{v:.2f}' for v in recommend_ratios[:, 2]],
                                     'Pt': [f'{v:.2f}' for v in recommend_ratios[:, 3]],
                                     'Ir': [f'{v:.2f}' for v in recommend_ratios[:, 4]],
                                     'Predicted Over Potential (mV)': recommend_values,
                                     'Exp Over Potential (mV)': recommend_virtual_exp,
                                     'label': recommend_desc})
        DataModelUtils.save_recommend(recommend_df, config, label, idx)


if __name__ == '__main__':
    pass
