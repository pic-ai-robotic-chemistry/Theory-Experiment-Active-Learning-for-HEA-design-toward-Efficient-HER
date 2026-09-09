
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from umap import UMAP
import numpy as np
from scipy.ndimage import minimum_filter
import torch
from cuspy import ConfigUtils

from her_design.data_model_utils import DataModelUtils


class TraversalUtils:

    def __init__(self):
        pass

    @classmethod
    def get_stranger_recommend(cls, pred_perf_5_dim, grid, config, idx, global_recommend_ratios, local_recommend_ratios, num=10):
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

        prev_x = None
        if config.proj in ['pure-tra', 'theo-exp-tra']:
            start = 0
        else:
            start = 1
        for i in range(start, idx+1):
            X, _ = DataModelUtils.load_data(config, i)
            if i == start:
                prev_x = X
            else:
                prev_x = np.vstack((prev_x, X))
        prev_x = np.vstack((prev_x, np.array(global_recommend_ratios), np.array(local_recommend_ratios)))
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
            if any([all([abs(r - c) < 0.02 for r, c in zip(ratios, coord)]) for ratios in global_recommend_ratios]):
                continue
            if any([all([abs(r - c) < 0.02 for r, c in zip(ratios, coord)]) for ratios in local_recommend_ratios]):
                continue
            if any([all([abs(r - c) < 0.02 for r, c in zip(ratios, coord)]) for ratios in recommend_ratios]):
                continue
            recommend_ratios.append(coord)
            recommend_values.append(value)
            print(f"陌生区域推荐：Rank {i + 1}: Value = {value}, Coordinates = {coord}")
            if len(recommend_ratios) >= num:
                break
        return recommend_ratios, recommend_values


    @classmethod
    def get_global_recommend(cls, pred_perf_5_dim, grid, num=20):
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
            if any([np.all(np.abs(ratios - coord) < 0.04) for ratios in recommend_ratios]):
                continue
            print(f"全局推荐：排名 {rank}: 值 = {value:.6f}, 坐标 = {tuple(coord)}")
            recommend_ratios.append(coord)
            recommend_values.append(value)
            if len(recommend_ratios) >= num:
                break
        return recommend_ratios, recommend_values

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
    def get_recommend(cls, config, idx):
        model = DataModelUtils.load_model(config, idx)
        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=32, n_jobs=-1)
        grid_size = 31  # 网格分辨率
        grid = np.linspace(0.05, 0.35, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        pred_perf = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()

        pred_perf_5_dim = np.full((grid_size, grid_size, grid_size, grid_size, grid_size), np.inf)
        indices = (mesh * 100 - 5).astype(int)
        for i, value in zip(indices, pred_perf):
            pred_perf_5_dim[tuple(i)] = value

        global_recommend_ratios, global_recommend_values = cls.get_global_recommend(pred_perf_5_dim, grid)
        local_recommend_ratios, local_recommend_values = cls.get_local_recommend(pred_perf_5_dim, grid,
                                                                                 global_recommend_ratios)
        strange_recommend_ratios, strange_recommend_values = cls.get_stranger_recommend(pred_perf_5_dim, grid, config,
                                                                                        idx, global_recommend_ratios,
                                                                                        local_recommend_ratios)
        recommend_ratios = np.array(global_recommend_ratios + local_recommend_ratios + strange_recommend_ratios)
        recommend_values = np.array(global_recommend_values + local_recommend_values + strange_recommend_values)
        recommend_labels = ['global']*len(global_recommend_ratios) + ['local']*len(local_recommend_ratios) + ['strange']*len(strange_recommend_ratios)
        recommend_df = pd.DataFrame({'序号': list(range(1, len(recommend_labels)+1)),
                                     'Au': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 0]],
                                     'Cu': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 1]],
                                     'Pd': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 2]],
                                     'Pt': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 3]],
                                     'Ir': [f'{round(v, 2)}ml' for v in recommend_ratios[:, 4]],
                                     '预测性能': recommend_values,
                                     'label': recommend_labels})
        recommend_df.to_csv(config.recommend_perf_fp.replace('IDX', str(idx+1)), index=False)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    TraversalUtils.get_recommend(conf, 0)
