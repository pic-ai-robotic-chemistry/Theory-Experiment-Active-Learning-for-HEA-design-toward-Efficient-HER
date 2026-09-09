
import torch
import numpy as np
from umap import UMAP
from sklearn.preprocessing import MinMaxScaler
from cuspy import ConfigUtils

from her_design.data_model_utils import DataModelUtils


class Traversal:

    def __init__(self, config, idx):
        self.config = config
        self.idx = idx

    def design_her(self):
        model = DataModelUtils.load_model(self.config, self.idx)
        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=32, n_jobs=-1)
        grid_size = 31  # 网格分辨率
        grid = np.linspace(0.05, 0.35, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        pred_perf = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()

        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]
        z = pred_perf


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    Traversal(conf, 0).design_her()
