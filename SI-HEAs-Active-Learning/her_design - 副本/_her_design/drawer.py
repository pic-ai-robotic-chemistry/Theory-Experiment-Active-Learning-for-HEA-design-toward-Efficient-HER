import os
import json
import pickle

import seaborn as sns
import torch
from cuspy import ConfigUtils
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt, gridspec
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from umap import UMAP
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from cycler import cycler

np.random.seed(32)
os.environ["LOKY_MAX_CPU_COUNT"] = "24"  # 将 "4" 替换为你的实际核心数

# =============== 全局样式设置 ===============
plt.style.use('default')  # 使用默认样式作为基础

# 1. 字体设置
plt.rcParams['font.family'] = ['Arial', 'sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False    # 负号显示
plt.rcParams['mathtext.fontset'] = 'stix'     # 数学公式字体

# 2. 图像基础设置
plt.rcParams['figure.dpi'] = 300              # 图像分辨率
plt.rcParams['figure.figsize'] = [8, 6]       # 默认图像大小
plt.rcParams['savefig.dpi'] = 300            # 保存图像的分辨率
plt.rcParams['savefig.bbox'] = 'tight'        # 保存图像时裁剪空白边缘
plt.rcParams['savefig.pad_inches'] = 0.1      # 保存图像时的边距

# 3. 字体大小设置
plt.rcParams['font.size'] = 12                # 默认字体大小
plt.rcParams['axes.titlesize'] = 14           # 标题字体大小
plt.rcParams['axes.labelsize'] = 12           # 轴标签字体大小
plt.rcParams['xtick.labelsize'] = 10          # x轴刻度标签字体大小
plt.rcParams['ytick.labelsize'] = 10          # y轴刻度标签字体大小
plt.rcParams['legend.fontsize'] = 10          # 图例字体大小

# 4. 线条样式设置
plt.rcParams['lines.linewidth'] = 1.5         # 线条宽度
plt.rcParams['lines.markersize'] = 6          # 标记大小
plt.rcParams['lines.markeredgewidth'] = 1     # 标记边缘宽度

# 5. 坐标轴样式设置
plt.rcParams['axes.linewidth'] = 1.0          # 轴线宽度
plt.rcParams['axes.grid'] = False             # 关闭网格
plt.rcParams['axes.facecolor'] = 'white'      # 坐标轴区域背景色设为白色
plt.rcParams['figure.facecolor'] = 'white'    # 图像背景色设为白色

# 6. 配色方案设置
# 使用科学绘图友好的配色方案
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
plt.rcParams['axes.prop_cycle'] = cycler(color=colors)

# 7. 图例设置
plt.rcParams['legend.frameon'] = True         # 图例边框
plt.rcParams['legend.framealpha'] = 0.8       # 图例透明度
plt.rcParams['legend.edgecolor'] = '0.8'      # 图例边框颜色
plt.rcParams['legend.fancybox'] = True        # 圆角图例

# 8. 边框设置
plt.rcParams['axes.spines.top'] = True        # 显示顶部边框
plt.rcParams['axes.spines.right'] = True      # 显示右侧边框


from her_design.nn_model import NNModel


class Drawer:

    def __init__(self, config, is_exp):
        self.config = config
        self.is_exp = is_exp
        self.best_model = None
        self.best_params = None
        self.load_param()
        self.load_model(is_exp)

    def load_param(self):
        with open(self.config.best_params_fp, 'r')as f:
            self.best_params = json.load(f)

    def load_model(self, is_exp):
        self.best_model = NNModel(num_features=5, size_hide=self.best_params['hidden_size'], num_hide_layers=self.best_params['num_hidden_layers']).to('cpu')
        if not is_exp:
            self.best_model.load_state_dict(torch.load(self.config.best_theo_model_fp))
        else:
            self.best_model.load_state_dict(torch.load(self.config.best_exp_model_fp))
        self.best_model.eval()

    def load_theo_model(self):
        model = NNModel(num_features=5, size_hide=self.best_params['hidden_size'],
                        num_hide_layers=self.best_params['num_hidden_layers']).to('cpu')
        model.load_state_dict(torch.load(self.config.best_theo_model_fp))
        model.eval()
        return model

    def load_exp_model_by_idx(self, idx: int):
        model_fp = self.config.n_best_exp_model_fp.replace('EXPIDX', str(idx))
        model = NNModel(num_features=5, size_hide=self.best_params['hidden_size'], num_hide_layers=self.best_params['num_hidden_layers']).to('cpu')
        model.load_state_dict(torch.load(model_fp))
        model.eval()
        return model

    def draw_radia(self):
        pass

    def load_theo_data(self):
        # 读取数据
        data = pd.read_csv(self.config.theo_fp)
        X = data[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = data['ln_avg_value'].values
        return X, y

    def load_exp_data(self, exp_idx):
        df = pd.read_csv(self.config.exp_fp.replace('EXPIDX', str(exp_idx)))
        # df = None
        # for idx in range(exp_idx):
        #     idx += 1
        #     _df = pd.read_csv(self.config.exp_fp.replace('EXPIDX', str(idx)))
        #     if df is None:
        #         df = _df
        #     else:
        #         df = pd.concat([df, _df])
        X = df[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = df['Over Potential/mV'].values
        # y = df['Performance'].values
        return X, y

    def load_tot_exp_data(self, exp_idx):
        # df = pd.read_csv(self.config.exp_fp.replace('EXPIDX', str(exp_idx)))
        df = None
        for idx in range(exp_idx):
            idx += 1
            _df = pd.read_csv(self.config.exp_fp.replace('EXPIDX', str(idx)))
            if df is None:
                df = _df
            else:
                df = pd.concat([df, _df])
        X = df[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = df['Over Potential/mV'].values
        # y = df['Performance'].values
        return X, y

    def get_candidate_points(self, scaler, tsne):
        if not self.is_exp:
            fp = '../data/第一次实验推荐.csv'
        else:
            # fp = '../data/第二次实验推荐.csv'
            # fp = '../data/第三次实验推荐.csv'
            fp = '../data/第四次实验推荐.csv'
        df = pd.read_csv(fp)
        x_can = []
        for _, row in df.iterrows():
            idx = row['序号']
            # x_can.append([row['Au'], row['Cu'], row['Pd'], row['Pt'], row['Ir']])
            x = np.array([[row['Au'], row['Cu'], row['Pd'], row['Pt'], row['Ir']]])
            yield idx, tsne.transform(scaler.transform(x))[0]
        # return np.array(x_can)

    def draw_heatmap(self):
        # if not os.path.exists(self.config.tsne_fp):
        #     data, performance_values = self.load_theo_data()
        #
        #     # 2. t-SNE降维
        #     scaler = MinMaxScaler()
        #     data_scaled = scaler.fit_transform(data)  # 归一化数据
        #     # tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        #     tsne = UMAP(n_components=2, random_state=42)
        #     # tsne = PCA(n_components=2)
        #     data_2d = tsne.fit_transform(data_scaled)
        #     with open(self.config.tsne_fp, 'wb')as f:
        #         pickle.dump(tsne, f)
        #     with open(self.config.scaler_fp, 'wb')as f:
        #         pickle.dump(scaler, f)
        # else:
        #     with open(self.config.tsne_fp, 'rb')as f:
        #         tsne = pickle.load(f)
        #     with open(self.config.scaler_fp, 'rb')as f:
        #         scaler = pickle.load(f)

        # 3. 构建全空间网格点
        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=42)
        grid_size = 20  # 网格分辨率
        grid = np.linspace(0, 1, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        # 4. 预测性能值
        predicted_performance = self.best_model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()  # 使用你的模型预测性能值

        # 5. 将网格点降维
        # can_x = self.get_candidate_points(scaler, tsne)
        # added_mesh = np.concatenate((mesh, can_x), axis=0)

        # added_mesh_2d = tsne.fit_transform(scaler.transform(added_mesh))
        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
        # mesh_2d = added_mesh_2d[:-20, :]
        # can_2d = added_mesh_2d[-20:, :]

        # 6. 绘制热力图
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]
        z = predicted_performance

        # 创建二维网格
        xi = np.linspace(x.min(), x.max(), grid_size)
        yi = np.linspace(y.min(), y.max(), grid_size)
        zi = plt.tricontourf(x, y, z, levels=100, cmap='viridis_r')

        for idx, position in self.get_candidate_points(scaler, tsne):
            plt.text(position[0], position[1], str(int(idx)))
        # for idx, pos in enumerate(can_2d):
        #     plt.text(pos[0], pos[1], str(idx+1))

        # plt.colorbar(label='Predicted ΔG (kJ/mol)')
        plt.colorbar(label=r'Predicted $\eta$ (mV)')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        # plt.title(r'Predicted ΔG Distribution in 2D UMAP Space of Alloy Compositions')
        plt.title(r'Predicted $\eta$ in 2D UMAP Space of Alloy Compositions')
        # plt.title('Performance Potential Surface (UMAP) Based on 20 Experimental Data')
        # plt.title('Performance Potential Surface (UMAP) Based on 40 Experimental Data')
        plt.show()

    def draw_violin_for_each(self):
        _, y1 = self.load_exp_data(1)
        df = pd.DataFrame({
            'Group': ['1'] * 20,
            'Value': np.concatenate([y1])
        })

        # 创建violin图
        plt.figure(figsize=(6, 6))
        sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
        # sns.violinplot(data=df, x='Group', y='Value')
        plt.title('Violin Plot of Performance Data by Gaussian Process')
        plt.xlabel('Experimental Batch')
        plt.ylabel('Over Potential / mV')
        plt.ylim([0, 200])

        # 添加数据点
        sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)

        plt.show()

    def draw_violin(self):
        _, y1 = self.load_exp_data(1)
        _, y2 = self.load_exp_data(2)
        _, y3 = self.load_exp_data(3)
        _, y4 = self.load_exp_data(4)
        df = pd.DataFrame({
            'Group': ['1'] * 20 + ['2'] * 20 + ['3'] * 20 + ['4'] * 20,
            'Value': np.concatenate([y1, y2, y3, y4])
        })

        # 创建violin图
        plt.figure(figsize=(24, 6))
        sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
        # sns.violinplot(data=df, x='Group', y='Value')
        plt.title('Violin Plot of Performance Data by Gaussian Process')
        plt.xlabel('Experimental Batch')
        plt.ylabel('Over Potential / mV')

        # 添加数据点
        sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)

        plt.show()

    def draw_violin_with_text(self):
        _, y1 = self.load_exp_data(1)
        _, y2 = self.load_exp_data(2)
        _, y3 = self.load_exp_data(3)
        _, y4 = self.load_exp_data(4)
        df = pd.DataFrame({
            'Group': ['1'] * 20 + ['2'] * 20 + ['3'] * 20 + ['4'] * 20,
            'Value': np.concatenate([y1, y2, y3, y4])
        })

        # 创建violin图
        plt.figure(figsize=(24, 6))
        sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
        plt.title('Violin Plot of Performance Data by Gaussian Process')
        plt.xlabel('Experimental Batch')
        plt.ylabel('Over Potential / mV')

        # 替换散点为数字标签
        for i, group in enumerate(['1', '2', '3', '4']):
            group_data = df[df['Group'] == group]
            y_values = group_data['Value'].values
            # 为每个组添加数字标签（1-20）
            for j, y in enumerate(y_values):
                plt.text(i, y, str(j + 1), ha='center', va='center', fontsize=6)

        plt.show()

    def get_exp_candidate_points(self, scaler, tsne, exp_idx):
        fps = ['../data/第一次实验推荐.csv', '../data/第二次实验推荐.csv', '../data/第三次实验推荐.csv', '../data/第四次实验推荐.csv', '../data/第五次实验推荐.csv']
        fp = fps[exp_idx]
        df = pd.read_csv(fp)
        x_can = []
        for _, row in df.iterrows():
            idx = row['序号']
            # x_can.append([row['Au'], row['Cu'], row['Pd'], row['Pt'], row['Ir']])
            x = np.array([[row['Au'], row['Cu'], row['Pd'], row['Pt'], row['Ir']]])
            yield idx, tsne.transform(scaler.transform(x))[0]

    def draw_exps(self):

        # fig = plt.figure(figure=(17, 5))
        fig = plt.figure(figsize=(12, 5), dpi=300)
        # gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.1])
        gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.1])
        ax1 = plt.subplot(gs[0])
        ax2 = plt.subplot(gs[1])
        # ax3 = plt.subplot(gs[2])
        cax = plt.subplot(gs[2])

        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=42)
        grid_size = 20  # 网格分辨率
        grid = np.linspace(0, 1, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        # 4. 预测性能值
        model1 = self.load_exp_model_by_idx(1)
        predicted_1 = model1(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten() * 200  # 使用你的模型预测性能值

        model2 = self.load_exp_model_by_idx(2)
        predicted_2 = model2(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten() * 200

        # model3 = self.load_exp_model_by_idx(3)
        # predicted_3 = model3(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()

        min_z = min(predicted_1.min(), predicted_2.min())
        max_z = max(predicted_2.max(), predicted_2.max())

        xi = np.linspace(x.min(), x.max(), grid_size)
        yi = np.linspace(y.min(), y.max(), grid_size)
        z1 = ax1.tricontourf(x, y, predicted_1, levels=100, cmap='viridis_r', vmin=min_z, vmax=max_z)
        z2 = ax2.tricontourf(x, y, predicted_2, levels=100, cmap='viridis_r', vmin=min_z, vmax=max_z)

        for idx, position in self.get_exp_candidate_points(scaler, tsne, 1):
            # ax1.text(position[0], position[1], str(int(idx)))
            ax1.scatter(position[0], position[1], color='white', alpha=0.5, edgecolor='red')
            print(f"1: {idx} - {position[0]} - {position[1]}")

        for idx, position in self.get_exp_candidate_points(scaler, tsne, 2):
            # ax2.text(position[0], position[1], str(int(idx)))
            ax2.scatter(position[0], position[1], color='white', alpha=0.5, edgecolor='red')
            print(f"2: {idx} - {position[0]} - {position[1]}")

        fig.colorbar(z2, cax=cax, label='Predicted $\eta$ (mV)')
        ax1.set_title('Predicted $\eta$ in 2D UMAP Space of Alloy\nCompositions Based on 20 Experimental Data')
        ax2.set_title('Predicted $\eta$ in 2D UMAP Space of Alloy\nCompositions Based on 40 Experimental Data')
        ax1.set_xlabel('UMAP Component 1')
        ax1.set_ylabel('UMAP Component 2')
        ax2.set_xlabel('UMAP Component 1')
        ax2.set_ylabel('UMAP Component 2')

        plt.show()

    def draw_ratios_on_heatmap(self, el_idx):
        el = ["Au", "Cu", "Pd", "Pt", "Ir"][el_idx]
        fig = plt.figure(figsize=(7, 5), dpi=300)

        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=42)
        grid_size = 20  # 网格分辨率
        grid = np.linspace(0, 1, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        ratios = mesh[:,el_idx]
        xi = np.linspace(x.min(), x.max(), grid_size)
        yi = np.linspace(y.min(), y.max(), grid_size)
        z1 = plt.tricontourf(x, y, ratios, levels=100, cmap='viridis_r', vmin=0, vmax=1)
        fig.colorbar(z1, label=f'Ratio of Element: {el}')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')

        plt.show()

    def draw_exp_by_idx_by_seaborn(self, exp_idx):
        # 设置seaborn样式
        sns.set_style("whitegrid")
        sns.set_context("paper", font_scale=1.2)

        # 创建图形和轴对象
        f, ax = plt.subplots(figsize=(7, 5), dpi=300)

        # 准备数据
        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=42)
        grid_size = 20
        grid = np.linspace(0, 1, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]

        # 降维
        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))

        # 预测性能值
        model = self.load_exp_model_by_idx(exp_idx)
        predicted = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten() * 200

        # 创建数据框
        df = pd.DataFrame({
            'UMAP1': mesh_2d[:, 0],
            'UMAP2': mesh_2d[:, 1],
            'Predicted': predicted
        })

        # 使用seaborn的kdeplot创建热力图
        g = sns.kdeplot(
            data=df,
            x='UMAP1',
            y='UMAP2',
            fill=True,
            cmap='viridis_r',
            levels=100,
            thresh=0,
            ax=ax
        )

        # 添加等高线
        g = sns.kdeplot(
            data=df,
            x='UMAP1',
            y='UMAP2',
            color='k',
            alpha=0.2,
            linewidths=0.5,
            levels=15,
            ax=ax
        )

        # 添加实验点
        if exp_idx < 4:
            scatter_data = []
            for idx, position in self.get_exp_candidate_points(scaler, tsne, exp_idx):
                scatter_data.append({
                    'x': position[0],
                    'y': position[1]
                })
                print(f"{exp_idx}: {idx} - {position[0]} - {position[1]}")

            scatter_df = pd.DataFrame(scatter_data)
            sns.scatterplot(
                data=scatter_df,
                x='x',
                y='y',
                color='white',
                alpha=0.5,
                edgecolor='red',
                s=50,
                ax=ax
            )
        else:
            for i in range(1, 5, 1):
                scatter_data = []
                for idx, position in self.get_exp_candidate_points(scaler, tsne, i):
                    scatter_data.append({
                        'x': position[0],
                        'y': position[1]
                    })
                scatter_df = pd.DataFrame(scatter_data)
                sns.scatterplot(
                    data=scatter_df,
                    x='x',
                    y='y',
                    alpha=0.5,
                    edgecolor='red',
                    s=50,
                    ax=ax
                )

        # 添加颜色条和标题
        norm = plt.Normalize(vmin=0, vmax=410)
        sm = plt.cm.ScalarMappable(cmap='viridis_r', norm=norm)
        f.colorbar(sm, ax=ax, label='Predicted $\eta$ (mV)')

        # 设置标题和标签
        ax.set_title(f'Predicted $\eta$ in 2D UMAP Space of Alloy\nCompositions Based on {20*exp_idx} Experimental Data')
        ax.set_xlabel('UMAP Component 1')
        ax.set_ylabel('UMAP Component 2')

        # 调整布局
        f.tight_layout()

        # 显示图形
        plt.show()

    def draw_exp_by_idx(self, exp_idx):

        # fig = plt.figure(figure=(17, 5))
        fig = plt.figure(figsize=(7, 5), dpi=300)

        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=42)
        grid_size = 20  # 网格分辨率
        grid = np.linspace(0, 1, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        # 4. 预测性能值
        model = self.load_exp_model_by_idx(exp_idx)
        predicted = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()  # 使用你的模型预测性能值
        predicted = predicted * 200

        predicted = np.clip(predicted, 0, 330) # TODO
        predicted[0] = 0

        min_z = predicted.min()
        max_z = predicted.max()

        xi = np.linspace(x.min(), x.max(), grid_size)
        yi = np.linspace(y.min(), y.max(), grid_size)

        # z1 = plt.tricontourf(x, y, predicted, levels=100, cmap='gist_rainbow', vmin=0, vmax=410)
        z1 = plt.tricontourf(x, y, predicted, levels=100, cmap='gist_rainbow', vmin=0, vmax=330) # TODO
        plt.tricontour(x, y, predicted, levels=15, colors='k', alpha=0.2, linewidths=0.5)

        if exp_idx < 4:
            for idx, position in self.get_exp_candidate_points(scaler, tsne, exp_idx):
                # plt.text(position[0], position[1], str(int(idx)), fontsize=4)
                plt.scatter(position[0], position[1], color='white', alpha=0.5, edgecolor='red')
                print(f"{exp_idx}: {idx} - {position[0]} - {position[1]}")
        else:
            for i in range(1, 5, 1):
                pos_xs = []
                pos_ys = []
                for idx, position in self.get_exp_candidate_points(scaler, tsne, i):
                    # plt.text(position[0], position[1], str(int(idx)), fontsize=4)
                    pos_xs.append(position[0])
                    pos_ys.append(position[1])
                plt.scatter(pos_xs, pos_ys, alpha=0.5, edgecolor='red')
                    # print(f"{exp_idx}: {idx} - {position[0]} - {position[1]}")

        fig.colorbar(z1, label='Predicted $\eta$ (mV)')
        plt.title(f'Predicted $\eta$ in 2D UMAP Space of Alloy\nCompositions Based on {20*exp_idx} Experimental Data')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')

        plt.show()

    def draw_theo(self):
        fig = plt.figure(figsize=(7, 5), dpi=300)

        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=42)
        grid_size = 20  # 网格分辨率
        grid = np.linspace(0, 1, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        # 4. 预测性能值
        model = self.load_theo_model()
        predicted = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()  # 使用你的模型预测性能值
        predicted = np.exp(predicted)

        min_z = predicted.min()
        max_z = predicted.max()

        xi = np.linspace(x.min(), x.max(), grid_size)
        yi = np.linspace(y.min(), y.max(), grid_size)
        # z1 = plt.tricontourf(x, y, predicted, levels=100, cmap='viridis_r')
        z1 = plt.tricontourf(x, y, predicted, levels=100, cmap='gist_rainbow')
        plt.tricontour(x, y, predicted, levels=15, colors='k', alpha=0.2, linewidths=0.5)

        for idx, position in self.get_exp_candidate_points(scaler, tsne, 0):
            # ax1.text(position[0], position[1], str(int(idx)))
            plt.scatter(position[0], position[1], color='white', alpha=0.5, edgecolor='red')
            print(f"0: {idx} - {position[0]} - {position[1]}")

        fig.colorbar(z1, label='Predicted ΔG (kJ/mol)')
        plt.title('Predicted ΔG in 2D UMAP Space of Alloy\nCompositions Based on 1000 Theoretical Data')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')

        plt.show()

    def load_theo_data(self):
        # 读取数据
        data = pd.read_csv(self.config.theo_fp)
        X = data[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = data['ln_avg_value'].values
        return X, y

    def draw_theo_model_eval(self):
        model = self.load_theo_model()
        X, y = self.load_theo_data()
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train = torch.tensor(X_train, dtype=torch.float)
        X_val = torch.tensor(X_val, dtype=torch.float)
        pred_train = model(X_train).detach().numpy().flatten()
        pred_val = model(X_val).detach().numpy().flatten()

        train_r2 = r2_score(y_train, pred_train)
        val_r2 = r2_score(y_val, pred_val)

        pred_val = np.exp(pred_val)
        pred_train = np.exp(pred_train)
        y_train = np.exp(y_train)
        y_val = np.exp(y_val)

        plt.figure(figsize=(6, 6))
        plt.scatter(y_train, pred_train, alpha=0.5, label=f'Train $R^2 = {train_r2:.4f}$')
        plt.scatter(y_val, pred_val, alpha=0.5, label=f'Test $R^2 = {val_r2:.4f}$')
        max_x = max(max(pred_train), max(pred_val))
        min_x = min(min(pred_train), min(pred_val))

        plt.xlim(0.9, 2.0)
        plt.ylim(0.9, 2.0)

        plt.plot([0.9, 2.0], [0.9, 2.0])
        plt.legend()
        plt.title(f'Trained by 1000 Theoretical Data')
        plt.xlabel('Theoretical $\Delta$G (kj/mol)')
        plt.ylabel('Predicted $\Delta$G (kj/mol)')
        plt.show()

    def draw_exp_model_eval(self, exp_idx):
        model = self.load_exp_model_by_idx(exp_idx)
        X, y = self.load_tot_exp_data(exp_idx)
        # X, y = self.load_exp_data(exp_idx)
        y = y / 200
        X = torch.tensor(X, dtype=torch.float)
        pred = model(X).detach().numpy().flatten()

        r2 = r2_score(y, pred)

        pred = pred * 200
        y = y * 200

        plt.figure(figsize=(6, 6))
        labels = ['1st Experiments', '2nd Experiments', '3rd Experiments', '4th Experiments']
        for i in range(exp_idx):
            plt.scatter(y[i * 20: (i + 1) * 20], pred[i * 20: (i + 1) * 20], alpha=0.5, label=labels[i])
        # plt.scatter(y, pred, alpha=0.5, label=f'$R^2 = {r2:.4f}$')

        plt.xlim(20, 200)
        plt.ylim(20, 200)

        plt.plot([20, 200], [20, 200])
        plt.legend()
        # plt.text(20, 200, f'', fontsize=12)
        plt.title(f'Trained by {20*exp_idx} Experimental Data ($R^2 = {r2:.4f}$)')
        plt.xlabel('Experimental $\eta$ (mV)')
        plt.ylabel('Predicted $\eta$ (mV)')
        plt.show()


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    # Drawer(conf, is_exp=True).draw_violin()
    Drawer(conf, is_exp=True).draw_violin_for_each()
    # Drawer(conf, is_exp=True).draw_violin_with_text()
    Drawer(conf, is_exp=False).draw_heatmap()
    Drawer(conf, is_exp=True).draw_heatmap()
    # Drawer(conf, is_exp=True).draw_exps()
    # Drawer(conf, is_exp=False).draw_theo()
    # Drawer(conf, is_exp=False).draw_exp_by_idx_by_seaborn(1)
    # Drawer(conf, is_exp=False).draw_exp_by_idx(1)
    # Drawer(conf, is_exp=False).draw_exp_by_idx(2)
    # Drawer(conf, is_exp=False).draw_exp_by_idx(3)
    Drawer(conf, is_exp=False).draw_exp_by_idx(4)
    Drawer(conf, is_exp=False).draw_ratios_on_heatmap(0)
    # Drawer(conf, is_exp=False).draw_ratios_on_heatmap(1)
    # Drawer(conf, is_exp=False).draw_ratios_on_heatmap(2)
    # Drawer(conf, is_exp=False).draw_ratios_on_heatmap(3)
    # Drawer(conf, is_exp=False).draw_ratios_on_heatmap(4)
    Drawer(conf, is_exp=False).draw_theo_model_eval()
    # Drawer(conf, is_exp=False).draw_exp_model_eval(1)
    # Drawer(conf, is_exp=False).draw_exp_model_eval(2)
    # Drawer(conf, is_exp=False).draw_exp_model_eval(3)
    # Drawer(conf, is_exp=False).draw_exp_model_eval(4)
