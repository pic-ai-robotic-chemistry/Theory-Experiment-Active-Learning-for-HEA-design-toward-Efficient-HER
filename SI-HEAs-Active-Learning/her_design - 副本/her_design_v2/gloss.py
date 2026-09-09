
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from umap import UMAP
import numpy as np
from scipy.ndimage import minimum_filter
import torch
from cuspy import ConfigUtils

from her_design_v2.data_model_utils import DataModelUtils


class Gloss:

    def __init__(self):
        pass

    @classmethod
    def get_stranger_recommend(cls, pred_perf_5_dim, grid, config, idx, global_recommend_ratios, local_recommend_ratios, prev_ratios, num=2):
        # 找到五阶张量的前100个最小值及其对应的坐标
        flat_tensor = pred_perf_5_dim.flatten()  # 将张量展平为一维数组
        sorted_indices = np.argsort(flat_tensor)  # 对展平后的数组进行升序排序
        top_100_indices = sorted_indices  # 取前100个最小值的索引

        # 将一维索引转换为五维坐标
        top_100_coords = np.unravel_index(top_100_indices, pred_perf_5_dim.shape)
        top_100_coords = np.array(top_100_coords).T  # 转置为 (100, 5) 的形状

        # 提取前100个最小值
        top_100_values = flat_tensor[top_100_indices]

        # 将五维索引映射回原始的网格坐标
        top_100_grid_coords = np.array([grid[coord] for coord in top_100_coords.T]).T

        prev_x = np.vstack((prev_ratios, np.array(global_recommend_ratios), np.array(local_recommend_ratios)))
        strange_value = []
        for coord, value in zip(top_100_grid_coords, top_100_values):
            if np.isinf(value) or len(strange_value) >= 100000:
                break
            # if any([all([abs(r - c) < 0.02 for r, c in zip(ratios, coord)]) for ratios in global_recommend_ratios]):
            #     strange_value.append(0)
            #     continue
            # if any([all([abs(r - c) < 0.02 for r, c in zip(ratios, coord)]) for ratios in local_recommend_ratios]):
            #     strange_value.append(0)
            #     continue
            strange_value.append(min([sum([abs(c - p) for c, p in zip(coord, px)]) for px in prev_x]))

        strange_sorted_indices = np.argsort(strange_value)[-10000:]
        recommend_ratios = []
        recommend_values = []
        for i, (coord, value) in enumerate(zip(top_100_grid_coords, top_100_values)):
            if np.isinf(value):
                break
            if i not in strange_sorted_indices:
                continue
            if any([all([abs(r - c) < 0.04 for r, c in zip(ratios, coord)]) for ratios in prev_x]):
                continue
            if any([all([abs(r - c) < 0.04 for r, c in zip(ratios, coord)]) for ratios in recommend_ratios]):
                continue
            recommend_ratios.append(coord)
            recommend_values.append(value)
            print(f"陌生区域推荐：Rank {i + 1}: Value = {value}, Coordinates = {coord}")
            if len(recommend_ratios) >= num:
                break
        return recommend_ratios, recommend_values


    @classmethod
    def get_global_recommend(cls, pred_perf_5_dim, grid, prev_ratios, num=4):
        # 找到五阶张量的前100个最小值及其对应的坐标
        flat_tensor = pred_perf_5_dim.flatten()  # 将张量展平为一维数组
        sorted_indices = np.argsort(flat_tensor)  # 对展平后的数组进行升序排序
        top_100_indices = sorted_indices  # 取前100个最小值的索引

        # 将一维索引转换为五维坐标
        top_100_coords = np.unravel_index(top_100_indices, pred_perf_5_dim.shape)
        top_100_coords = np.array(top_100_coords).T  # 转置为 (100, 5) 的形状

        # 提取前100个最小值
        top_100_values = flat_tensor[top_100_indices]

        # 将五维索引映射回原始的网格坐标
        top_100_grid_coords = np.array([grid[coord] for coord in top_100_coords.T]).T

        # 打印结果
        print("五阶张量的前100个最小值及其对应的坐标：")
        recommend_ratios = []
        recommend_values = []
        for rank, (value, coord) in enumerate(zip(top_100_values, top_100_grid_coords), start=1):
            if np.isinf(value):
                break
            if any([np.all(np.abs(ratios - coord) < 0.04) for ratios in recommend_ratios]) or any([np.all(np.abs(ratios - coord) < 0.04) for ratios in prev_ratios]):
                continue
            print(f"全局推荐：排名 {rank}: 值 = {value:.6f}, 坐标 = {tuple(coord)}")
            recommend_ratios.append(coord)
            recommend_values.append(value)
            if len(recommend_ratios) >= num:
                break
        return recommend_ratios, recommend_values

    @classmethod
    def get_local_recommend(cls, pred_perf_5_dim, grid, global_recommend_ratios, prev_ratios, num=2):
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
            if any([all([abs(r - c) < 0.04 for r, c in zip(ratios, coord)]) for ratios in prev_ratios]):
                continue
            print(f"局部最低点值: {value}, 对应的坐标: {coord}")
            recommend_ratios.append(coord)
            recommend_values.append(value)
            if len(recommend_ratios) >= num:
                break
        return recommend_ratios, recommend_values


    @classmethod
    def get_recommend(cls, config, idx, process_name):
        if process_name == 'pure_exp':
            model = DataModelUtils.load_pure_exp_model(config, idx)
        elif process_name == 'theo_exp':
            model = DataModelUtils.load_theo_exp_model(config, idx)
        else:
            raise ValueError("process_name must be 'pure_exp' or 'theo_exp'")

        grid_size = 31  # 网格分辨率
        grid = np.linspace(0.05, 0.35, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        pred_perf = model.predict(mesh)

        pred_perf_5_dim = np.full((grid_size, grid_size, grid_size, grid_size, grid_size), np.inf)
        indices = (mesh * 100 - 5).astype(int)
        for i, value in zip(indices, pred_perf):
            pred_perf_5_dim[tuple(i)] = value

        prev_ratios, _ = DataModelUtils.load_previous_exp_data(config, idx)
        prev_ratios = np.array(prev_ratios)

        global_recommend_ratios, global_recommend_values = cls.get_global_recommend(pred_perf_5_dim, grid, prev_ratios)
        local_recommend_ratios, local_recommend_values = cls.get_local_recommend(pred_perf_5_dim, grid,
                                                                                 global_recommend_ratios, prev_ratios)
        strange_recommend_ratios, strange_recommend_values = cls.get_stranger_recommend(pred_perf_5_dim, grid, config,
                                                                                        idx, global_recommend_ratios,
                                                                                        local_recommend_ratios, prev_ratios)
        recommend_ratios = np.array(global_recommend_ratios + local_recommend_ratios + strange_recommend_ratios)
        recommend_values = np.array(global_recommend_values + local_recommend_values + strange_recommend_values)
        recommend_labels = ['global']*len(global_recommend_ratios) + ['local']*len(local_recommend_ratios) + ['strange']*len(strange_recommend_ratios)
        recommend_df = pd.DataFrame({'序号': list(range(1, len(recommend_labels)+1)),
                                     'Ir': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 0]],
                                     'Mn': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 1]],
                                     'Cr': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 2]],
                                     'Fe': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 3]],
                                     'Co': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 4]],
                                     '预测性能': recommend_values,
                                     'label': recommend_labels})
        recommend_df.to_csv(config.ratios_for_exp_fp.replace('[ITER]', str(idx+1)), index=False)


if __name__ == '__main__':
    # conf = ConfigUtils.load_config('../config_v2.json').her_pure_exp_config
    # Gloss.get_recommend(conf, 1, 'pure_exp')
    conf = ConfigUtils.load_config('../config_v2.json').her_config
    Gloss.get_recommend(conf, 1, 'theo_exp')
