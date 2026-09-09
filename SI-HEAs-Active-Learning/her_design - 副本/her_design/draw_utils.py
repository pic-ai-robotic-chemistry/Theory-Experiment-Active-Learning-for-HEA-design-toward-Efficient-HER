
import os

import pandas as pd
import torch
from cuspy import ConfigUtils
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from matplotlib import pyplot as plt, gridspec
# from adjustText import adjust_text
from umap import UMAP
from sklearn.preprocessing import MinMaxScaler
from cycler import cycler
import seaborn as sns
from scipy.ndimage import minimum_filter
import joblib
from scipy.signal import argrelmin
from scipy.interpolate import griddata
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import gaussian_kde
from matplotlib.colors import LinearSegmentedColormap
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

from her_design.data_model_utils import DataModelUtils

np.random.seed(32)

os.environ["LOKY_MAX_CPU_COUNT"] = "24"  # 将 "4" 替换为你的实际核心数

# =============== 全局样式设置 ===============
plt.style.use('default')  # 使用默认样式作为基础

# 1. 字体设置

plt.rcParams['font.family'] = ['Arial', 'sans-serif']
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
# plt.rcParams['font.sans-serif'] = ['PingFang SC']  # 中文显示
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


class DrawUtils:

    def __init__(self, config):
        self.config = config
        self.descriptions = {'theo-tra': 'Theoretical Experiment Iteration Comprehensive Sampling Algorithm',
                             'pure-tra': 'Pure Experiment Iteration Comprehensive Sampling Algorithm'}

    def draw_train_val_plot_tot(self):
        model = DataModelUtils.load_tot_model(self.config)
        with torch.no_grad():

            X, y = DataModelUtils.load_all_exp_data_ignore_proj(self.config)
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=32)
            X_train = torch.tensor(X_train, dtype=torch.float)
            X_val = torch.tensor(X_val, dtype=torch.float)
            pred_train = model(X_train).squeeze(1).numpy()
            pred_val = model(X_val).squeeze(1).numpy()
        pred_train = DataModelUtils.anti_normalize(self.config, 'tot', pred_train)
        pred_val = DataModelUtils.anti_normalize(self.config, 'tot', pred_val)
        real_train = y_train
        real_val = y_val
        train_r2 = r2_score(y_train, pred_train)
        val_r2 = r2_score(y_val, pred_val)
        plt.figure(figsize=(6, 6))
        plt.scatter(real_train, pred_train, alpha=0.5, label=r'Train $R^2$ = %.3f' % train_r2)
        plt.scatter(real_val, pred_val, alpha=0.5, label=r'Test $R^2$ = %.3f' % val_r2)

        min_v = min([real_train.min(), real_val.min(), pred_train.min(), pred_val.min()])
        max_v = max([real_train.max(), real_val.max(), pred_train.max(), pred_val.max()])
        # min_v = 20
        # max_v = 90

        plt.plot([min_v, max_v], [min_v, max_v])
        plt.legend()
        plt.xlabel('Experiment OverPotential (mV)')
        plt.ylabel('Predicted Overpotential (mV)')
        # plt.text(0, 0.98, r'Train $R^2$ = %.3f' % train_r2)
        # plt.text(0, 0.93, r'Test $R^2$ = %.3f' % val_r2)
        plt.savefig(os.path.join(self.config.fig_dp, 'train_val_all.jpg'))

    def draw_train_val_plot(self, idx):
        plt.figure(figsize=(4, 4), dpi=300)
        model = DataModelUtils.load_model(self.config, idx)
        with torch.no_grad():
            if idx == 0 and self.config.proj not in ['pure', 'pure-tra', 'theo-exp-tra']:
                X, y = DataModelUtils.load_data(self.config, idx)
            else:
                X, y = DataModelUtils.load_all_exp_data(self.config, idx)
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=32)
            X_train = torch.tensor(X_train, dtype=torch.float)
            X_val = torch.tensor(X_val, dtype=torch.float)
            pred_train = model(X_train).squeeze(1).numpy()
            pred_val = model(X_val).squeeze(1).numpy()
        pred_train = DataModelUtils.anti_normalize(self.config, idx, pred_train)
        pred_val = DataModelUtils.anti_normalize(self.config, idx, pred_val)
        real_train = y_train
        real_val = y_val
        train_r2 = r2_score(y_train, pred_train)
        val_r2 = r2_score(y_val, pred_val)
        # plt.figure(figsize=(6, 6))
        plt.scatter(real_train, pred_train, alpha=0.5, label=r'Train $R^2$ = %.3f' % train_r2)
        plt.scatter(real_val, pred_val, alpha=0.5, label=r'Test $R^2$ = %.3f' % val_r2)

        min_v = min([real_train.min(), real_val.min(), pred_train.min(), pred_val.min()])
        max_v = max([real_train.max(), real_val.max(), pred_train.max(), pred_val.max()])
        # min_v = 20
        # max_v = 90

        plt.plot([min_v, max_v], [min_v, max_v])
        plt.legend(fontsize=14, markerscale=2)
        plt.xlabel('Experiment OverPotential (mV)')
        plt.ylabel('Predicted Overpotential (mV)')
        # plt.text(0, 0.98, r'Train $R^2$ = %.3f' % train_r2)
        # plt.text(0, 0.93, r'Test $R^2$ = %.3f' % val_r2)
        plt.show()
        # plt.savefig(f"../fig/train_val_{self.config.proj}_{idx}.jpg")

    def draw_heatmap_full_ratio(self, idx):
        model = DataModelUtils.load_model(self.config, idx)
        scaler = MinMaxScaler()
        tsne = UMAP(n_components=2, random_state=32, n_jobs=-1)
        grid_size = 20 # 网格分辨率
        grid = np.linspace(0, 1, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        pred_perf = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()
        for i, ratios in enumerate(mesh):
            if not all([0.35 >= v >= 0.05 for v in ratios]):
                pred_perf[i] = 0.14

        mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]
        z = pred_perf
        xi = np.linspace(x.min(), x.max(), grid_size)
        yi = np.linspace(y.min(), y.max(), grid_size)
        zi = plt.tricontourf(x, y, z, levels=100, cmap='viridis_r')
        plt.colorbar(label='Predicted ΔG (kJ/mol)')
        # plt.colorbar(label=r'Predicted $\eta$ (mV)')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.title(r'Predicted ΔG Distribution in 2D UMAP Space of Alloy Compositions')
        # plt.title(r'Predicted $\eta$ in 2D UMAP Space of Alloy Compositions')
        # plt.title('Performance Potential Surface (UMAP) Based on 20 Experimental Data')
        # plt.title('Performance Potential Surface (UMAP) Based on 40 Experimental Data')
        plt.show()

    def draw_heatmap(self, idx, add_recommend = False, cmap='Spectral'):
        plt.figure(figsize=(4, 4), dpi=300)

        if add_recommend:
            recommend_df = pd.read_csv(self.config.recommend_perf_fp.replace('IDX', f"{(idx+1)}"))
            recommend_df['Au'] = recommend_df['Au'].map(lambda x: float(x.strip('ml')))
            recommend_df['Cu'] = recommend_df['Cu'].map(lambda x: float(x.strip('ml')))
            recommend_df['Pd'] = recommend_df['Pd'].map(lambda x: float(x.strip('ml')))
            recommend_df['Pt'] = recommend_df['Pt'].map(lambda x: float(x.strip('ml')))
            recommend_df['Ir'] = recommend_df['Ir'].map(lambda x: float(x.strip('ml')))

        heat_data_fp = self.config.heat_data_fp.replace('IDX', str(idx))
        heat_scaler_fp = self.config.heat_scaler_fp.replace('IDX', str(idx))
        heat_umap_fp = self.config.heat_umap_fp.replace('IDX', str(idx))
        if not os.path.exists(heat_data_fp) or not os.path.exists(heat_scaler_fp) or not os.path.exists(heat_umap_fp):
            print(f"Heatmap data not found for idx {idx}. Generating...")
            model = DataModelUtils.load_model(self.config, idx)
            scaler = MinMaxScaler()
            tsne = UMAP(n_components=2, random_state=32, n_jobs=-1)
            grid_size = 31  # 网格分辨率
            grid = np.linspace(0.05, 0.35, grid_size)
            mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
            mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

            r = 100 if idx > 0 or self.config.proj == 'pure' else 1
            pred_perf = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten() * r

            mesh_2d = tsne.fit_transform(scaler.fit_transform(mesh))
            x = mesh_2d[:, 0]
            y = mesh_2d[:, 1]
            z = pred_perf
            xi = np.linspace(x.min(), x.max(), grid_size)
            yi = np.linspace(y.min(), y.max(), grid_size)
            np.savez(heat_data_fp, x=x, y=y, z=z)
            joblib.dump(scaler, heat_scaler_fp)
            joblib.dump(tsne, heat_umap_fp)
        else:
            print(f"Heatmap data found for idx {idx}. Loading...")
            xyz = np.load(heat_data_fp)
            scaler = joblib.load(heat_scaler_fp)
            tsne = joblib.load(heat_umap_fp)
            x = xyz['x']
            y = xyz['y']
            z = xyz['z']
        if idx == 0 and self.config.proj not in ['pure', 'pure-tra']:
            vmin = 0.04
            vmax = 0.14
        else:
            vmin = 10
            vmax = 100
        # zi = plt.tricontourf(x, y, z, levels=100, cmap='viridis_r')
        # zi = plt.tricontourf(x, y, z, levels=100, cmap='gist_rainbow')
        z = DataModelUtils.anti_normalize(self.config, idx, z)
        # vmin = z.min()
        # vmax = z.max()
        # zi = plt.tricontourf(x, y, z, levels=100, cmap='gist_rainbow', vmin=vmin, vmax=vmax)
        zi = plt.tricontourf(x, y, z, levels=100, cmap=cmap)

        if add_recommend:
            # recommend_df = pd.read_csv(self.config.recommend_perf_fp.replace('IDX', str(idx+1)))
            texts = []
            positions = []
            rx = []
            rm = []
            rc = []
            for _, row in recommend_df.iterrows():
                i = row['序号']
                au_value = row['Au']
                cu_value = row['Cu']
                pd_value = row['Pd']
                pt_value = row['Pt']
                ir_value = row['Ir']
                x = [au_value, cu_value, pd_value, pt_value, ir_value]
                if isinstance(x[0], str):
                    x = [float(v.strip('ml')) for v in x]
                rx.append(x)
                # x = np.array([[au_value, cu_value, pd_value, pt_value, ir_value]])
                # x = tsne.transform(scaler.transform(x))[0]
                # labels.append(str(i))
                # positions.append(x)
                if i < 20:
                    marker = '^'
                    c = 'C1'
                elif i < 30:
                    marker = 's'
                    c = 'C2'
                else:
                    marker = 'p'
                    c = 'C3'
                rm.append(marker)
                rc.append(c)
                # plt.scatter([x[0]] + 0.1, gy - 0.1, s=20, c='gray', alpha=0.3, edgecolors='none')
                # plt.scatter(gx, gy, s=20, edgecolors='w', color=c, marker=marker, label=f"The {nums[j]} Iteration", linewidth=1)

                # plt.text(x[0], x[1], str(int(i)), color=(0, 0, 0, 0.5))
                # plt.scatter(x[0], x[0], color='white')
                # texts.append(plt.text(x[0], x[1], str(i), color='white'))
            rx = np.array(rx)
            rx = tsne.transform(scaler.transform(rx))
            size = 40
            plt.scatter(rx[:20,0] + 0.1, rx[:20,1] - 0.1, s=size, c='gray', alpha=0.3, edgecolors='none')
            plt.scatter(rx[:20,0], rx[:20,1], s=size, edgecolors='w', color='C1', marker='^', linewidth=1, label='Global Optimum')

            plt.scatter(rx[20:30,0] + 0.1, rx[20:30,1] - 0.1, s=size, c='gray', alpha=0.3, edgecolors='none')
            plt.scatter(rx[20:30,0], rx[20:30,1], s=size, edgecolors='w', color='C2', marker='s', linewidth=1, label='Local Optimum')

            plt.scatter(rx[30:,0] + 0.1, rx[30:,1] - 0.1, s=size, c='gray', alpha=0.3, edgecolors='none')
            plt.scatter(rx[30:,0], rx[30:,1], s=size, edgecolors='w', color='C3', marker='p', linewidth=1, label='Unfamiliar Area')

        # plt.colorbar(label='Predicted ΔG (kJ/mol)')
        # plt.colorbar(label=r'Predicted $\eta$ (mV)')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.xticks([])
        plt.yticks([])
        # if idx == 0 and self.config.proj != 'pure':
            # plt.title(r'Predicted ΔG Distribution in 2D UMAP Space of Alloy Compositions')
        # else:
            # plt.title(r'Predicted $\eta$ in 2D UMAP Space of Alloy Compositions')
        # plt.title('Performance Potential Surface (UMAP) Based on 20 Experimental Data')
        # plt.title('Performance Potential Surface (UMAP) Based on 40 Experimental Data')
        plt.savefig(f'../fig/heat_{self.config.proj}_{idx}.jpg')
        # plt.show()

    def draw_heatmap_and_recommend(self, idx, add_recommend = False):
        recommend_df = pd.read_csv(self.config.recommend_perf_fp.replace('IDX', str(idx)))
        model = DataModelUtils.load_model(self.config, idx)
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

        local_minima = (z == minimum_filter(z, size=3))
        minima_coords = np.argwhere(local_minima).flatten()
        minima_values = z[local_minima]

        sorted_indics = np.argsort(minima_values)
        sorted_coords = minima_coords[sorted_indics]
        sorted_values = minima_values[sorted_indics]
        sorted_ratios = mesh[sorted_coords]
        recommend_idxes = []
        recommend_ratios = []
        for idx, ratio in enumerate(sorted_ratios):
            if len(recommend_ratios) == 0:
                recommend_ratios.append(ratio)
                recommend_idxes.append(idx)
            elif all([np.sum(np.abs(ratio - previous)) >= 0.05 for previous in recommend_ratios]):
                recommend_ratios.append(ratio)
                recommend_idxes.append(idx)
            if len(recommend_ratios) >= 40:
                break
        recommend_values = sorted_values[recommend_idxes]
        recommend_2d = tsne.transform(scaler.transform(recommend_ratios))
        log_index = []
        log_Au = []
        log_Cu = []
        log_Pd = []
        log_Pt = []
        log_Ir = []
        log_ln_avg_value = []
        for i, recommend_5 in enumerate(recommend_ratios):
            log_index.append(i+1)
            log_Au.append(round(recommend_5[0], 2))
            log_Cu.append(round(recommend_5[1], 2))
            log_Pd.append(round(recommend_5[2], 2))
            log_Pt.append(round(recommend_5[3], 2))
            log_Ir.append(round(recommend_5[4], 2))
            log_ln_avg_value.append(recommend_values[i])
        recommend_df = pd.DataFrame({'序号': log_index, 'Au': log_Au, 'Cu': log_Cu, 'Pd': log_Pd, 'Pt': log_Pt,
                                     'Ir': log_Ir, 'ln_avg_value': log_ln_avg_value})
        recommend_df.to_csv(self.config.recommend_perf_by_traversal_fp.replace('IDX', str(idx)), index=False)

        # xi = np.linspace(x.min(), x.max(), grid_size)
        # yi = np.linspace(y.min(), y.max(), grid_size)

        if idx == 0:
            vmin = 0.04
            vmax = 0.14
        else:
            vmin = 10
            vmax = 330
        # zi = plt.tricontourf(x, y, z, levels=100, cmap='viridis_r', vmin=vmin, vmax=vmax)
        zi = plt.tricontourf(x, y, z, levels=100, cmap='viridis_r')

        if add_recommend:
            for i, recommend_xy in enumerate(recommend_2d):
                label = str(i+1)
                plt.text(recommend_xy[0], recommend_xy[1], label, color=[0, 0, 0, 0.5])


        plt.colorbar(label='Predicted ΔG (kJ/mol)')
        # plt.colorbar(label=r'Predicted $\eta$ (mV)')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.title(r'Predicted ΔG Distribution in 2D UMAP Space of Alloy Compositions')
        # plt.title(r'Predicted $\eta$ in 2D UMAP Space of Alloy Compositions')
        # plt.title('Performance Potential Surface (UMAP) Based on 20 Experimental Data')
        # plt.title('Performance Potential Surface (UMAP) Based on 40 Experimental Data')
        plt.show()

    def draw_init_exp_ratios_violin(self, idx):
        perf_fp = '../data/initial_experimental.csv'
        # perf_fp = self.config.initial_experimental_fp
        # perf_fp = self.config.theo_data_fp
        perf_df = pd.read_csv(perf_fp)
        # if len(perf_df) > 40:
        #     perf_df = perf_df[:40]
        Au = perf_df['Au'].tolist()
        Cu = perf_df['Cu'].tolist()
        Pd = perf_df['Pd'].tolist()
        Pt = perf_df['Pt'].tolist()
        Ir = perf_df['Ir'].tolist()
        # Au = [float(v.strip('ml')) for v in perf_df['Au'].tolist()]
        # Cu = [float(v.strip('ml')) for v in perf_df['Cu'].tolist()]
        # Pd = [float(v.strip('ml')) for v in perf_df['Pd'].tolist()]
        # Pt = [float(v.strip('ml')) for v in perf_df['Pt'].tolist()]
        # Ir = [float(v.strip('ml')) for v in perf_df['Ir'].tolist()]
        length = len(Au)
        df = pd.DataFrame({'Group': ['Au'] * length + ['Cu'] * length + ['Pd'] * length + ['Pt'] * length + ['Ir'] * length,
                           'Value': np.concatenate([Au, Cu, Pd, Pt, Ir])})
        plt.figure(figsize=(20, 6))
        sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
        # sns.violinplot(data=df, x='Group', y='Value')
        # plt.title(f'The {idx}th recommended ratio distribution, from file: recommend_perf_{0}.csv')
        plt.title(f'The random ratio distribution')
        plt.xlabel('Metal')
        plt.ylabel('Ratio')

        # 添加数据点
        sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)
        # plt.ylim(0, 0.4)

        plt.show()

    def draw_heatmap_and_recommend(self, idx, add_recommend = False):
        recommend_df = pd.read_csv(self.config.recommend_perf_fp.replace('IDX', str(idx)))
        model = DataModelUtils.load_model(self.config, idx)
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

        local_minima = (z == minimum_filter(z, size=3))
        minima_coords = np.argwhere(local_minima).flatten()
        minima_values = z[local_minima]

        sorted_indics = np.argsort(minima_values)
        sorted_coords = minima_coords[sorted_indics]
        sorted_values = minima_values[sorted_indics]
        sorted_ratios = mesh[sorted_coords]
        recommend_idxes = []
        recommend_ratios = []
        for idx, ratio in enumerate(sorted_ratios):
            if len(recommend_ratios) == 0:
                recommend_ratios.append(ratio)
                recommend_idxes.append(idx)
            elif all([np.sum(np.abs(ratio - previous)) >= 0.05 for previous in recommend_ratios]):
                recommend_ratios.append(ratio)
                recommend_idxes.append(idx)
            if len(recommend_ratios) >= 40:
                break
        recommend_values = sorted_values[recommend_idxes]
        recommend_2d = tsne.transform(scaler.transform(recommend_ratios))
        log_index = []
        log_Au = []
        log_Cu = []
        log_Pd = []
        log_Pt = []
        log_Ir = []
        log_ln_avg_value = []
        for i, recommend_5 in enumerate(recommend_ratios):
            log_index.append(i+1)
            log_Au.append(round(recommend_5[0], 2))
            log_Cu.append(round(recommend_5[1], 2))
            log_Pd.append(round(recommend_5[2], 2))
            log_Pt.append(round(recommend_5[3], 2))
            log_Ir.append(round(recommend_5[4], 2))
            log_ln_avg_value.append(recommend_values[i])
        recommend_df = pd.DataFrame({'序号': log_index, 'Au': log_Au, 'Cu': log_Cu, 'Pd': log_Pd, 'Pt': log_Pt,
                                     'Ir': log_Ir, 'ln_avg_value': log_ln_avg_value})
        recommend_df.to_csv(self.config.recommend_perf_by_traversal_fp.replace('IDX', str(idx)), index=False)

        # xi = np.linspace(x.min(), x.max(), grid_size)
        # yi = np.linspace(y.min(), y.max(), grid_size)

        if idx == 0:
            vmin = 0.04
            vmax = 0.14
        else:
            vmin = 10
            vmax = 330
        # zi = plt.tricontourf(x, y, z, levels=100, cmap='viridis_r', vmin=vmin, vmax=vmax)
        zi = plt.tricontourf(x, y, z, levels=100, cmap='viridis_r')

        if add_recommend:
            for i, recommend_xy in enumerate(recommend_2d):
                label = str(i+1)
                plt.text(recommend_xy[0], recommend_xy[1], label, color=[0, 0, 0, 0.5])


        plt.colorbar(label='Predicted ΔG (kJ/mol)')
        # plt.colorbar(label=r'Predicted $\eta$ (mV)')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.title(r'Predicted ΔG Distribution in 2D UMAP Space of Alloy Compositions')
        # plt.title(r'Predicted $\eta$ in 2D UMAP Space of Alloy Compositions')
        # plt.title('Performance Potential Surface (UMAP) Based on 20 Experimental Data')
        # plt.title('Performance Potential Surface (UMAP) Based on 40 Experimental Data')
        plt.show()

    def draw_recommend_ratios_violin(self, idx):
        perf_fp = self.config.recommend_perf_fp.replace('IDX', str(idx+1))
        # perf_fp = self.config.initial_experimental_fp
        # perf_fp = self.config.theo_data_fp
        perf_df = pd.read_csv(perf_fp)
        # if len(perf_df) > 40:
        #     perf_df = perf_df[:40]
        # Au = perf_df['Au'].tolist()
        # Cu = perf_df['Cu'].tolist()
        # Pd = perf_df['Pd'].tolist()
        # Pt = perf_df['Pt'].tolist()
        # Ir = perf_df['Ir'].tolist()
        Au = [float(v.strip('ml')) for v in perf_df['Au'].tolist()]
        Cu = [float(v.strip('ml')) for v in perf_df['Cu'].tolist()]
        Pd = [float(v.strip('ml')) for v in perf_df['Pd'].tolist()]
        Pt = [float(v.strip('ml')) for v in perf_df['Pt'].tolist()]
        Ir = [float(v.strip('ml')) for v in perf_df['Ir'].tolist()]
        length = len(Au)
        df = pd.DataFrame({'Group': ['Au'] * length + ['Cu'] * length + ['Pd'] * length + ['Pt'] * length + ['Ir'] * length,
                           'Value': np.concatenate([Au, Cu, Pd, Pt, Ir])})
        plt.figure(figsize=(20, 6))
        sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
        # sns.violinplot(data=df, x='Group', y='Value')
        # plt.title(f'The {idx}th recommended ratio distribution, from file: recommend_perf_{0}.csv')
        plt.title(f'The random ratio distribution')
        plt.xlabel('Metal')
        plt.ylabel('Ratio')

        # 添加数据点
        sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)
        # plt.ylim(0, 0.4)

        plt.show()

    def draw_violin_for_each(self, idx):
        fp = self.config.exp_data_fp.replace('IDX', str(idx))
        if idx == 0:
            _, y1 = DataModelUtils.load_theo_data(self.config.theo_data_fp)
        else:
            _, y1 = DataModelUtils.load_exp_data(fp)
        # y1 = [v*100 for v in y1]
        df = pd.DataFrame({
            'Group': [str(idx)] * len(y1),
            'Value': np.concatenate([y1])
        })

        # 创建violin图
        fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
        sns.violinplot(data=df, x='Group', y='Value', palette='Spectral')

        # sns.violinplot(data=df, x='Group', y='Value')
        # ax.set_title(f'1st theo-exp iteration (genetic algorithm)')
        # ax.set_xlabel('Experimental Batch')
        ax.set_xlabel(' ')
        ax.set_ylabel('Over Potential / mV')
        if idx > 0:
            ax.set_ylim(10, 80)
        ax.set_xticks([1], labels=[''])
        
        # ax.set_ylim(20, 80)
        # plt.ylim([0, 200])

        # 添加数据点
        sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)

        # mean = np.mean(y1)
        # median = np.median(y1)
        # max_val = np.max(y1)
        # min_val = np.min(y1)
        # 标记最大值和最小值
        x_pos = 0
        # ax.scatter(x_pos, max_val, color='green', alpha=0, s=1, label=f'Max = {round(max_val,1)}', zorder=3)  # 最大值
        # ax.scatter(x_pos, min_val, color='purple', alpha=0, s=1, label=f'Min = {round(min_val, 1)}', zorder=3)  # 最小值

        # 标记中位数和平均值
        # ax.scatter(x_pos, mean, color='red', alpha=0, s=1, label=f'Mean = {round(mean, 1)}', zorder=3)  # 平均值
        # ax.scatter(x_pos, median, color='blue', alpha=0, s=1, label=f'Median = {round(median, 1)}', zorder=3)  # 中位数

        # 添加水平线以增强可视化
        # ax.hlines(mean, x_pos - 0.2, x_pos + 0.2, colors='red', linestyles='--', linewidth=2, label='Mean Line')
        # ax.hlines(median, x_pos - 0.2, x_pos + 0.2, colors='blue', linestyles='-', linewidth=2, label='Median Line')
        
        # labels = [f'Max = {round(max_val,1)}', f'Min = {round(min_val, 1)}', f'Mean = {round(mean, 1)}', f'Median = {round(median, 1)}']
        # ax.legend(labels, handlelength=0, handletextpad=0)

        plt.savefig(f"../fig/violin_{self.config.proj}_{idx}.jpg")

    def draw_violin(self, max_idx):
        # df = pd.DataFrame(columns=['Group', 'Value'])
        groups = []
        values = []
        for i in range(max_idx+1):
            fp = self.config.exp_data_fp.replace('IDX', str(i))
            _, y1 = DataModelUtils.load_exp_data(fp)
            groups = groups + [f'{i}'] * len(y1)
            values = np.concatenate([values, y1])
            # df = df._append({
            #     'Group': [f'{i}'] * len(y1),
            #     'Value': y1
            # }, ignore_index=True)
        df = pd.DataFrame({'Group': groups, 'Value': values})

        # 创建violin图
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
        # sns.violinplot(data=df, x='Group', y='Value')
        ax.set_title('Violin Plot of Performance Data')
        ax.set_xlabel('Experimental Batch')
        ax.set_ylabel('Over Potential / mV')
        # plt.ylim([0, 200])

        # 添加数据点
        sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)

        for i in range(max_idx+1):
            y1 = df[df['Group'] == str(i)]['Value'].values
            mean = np.mean(y1)
            median = np.median(y1)
            max_val = np.max(y1)
            min_val = np.min(y1)
            # 标记最大值和最小值
            x_pos = i
            ax.scatter(x_pos, max_val, color='green', s=100, label=f'Max_{i}={round(max_val,1)}', zorder=3)  # 最大值
            ax.scatter(x_pos, min_val, color='purple', s=100, label=f'Min_{i}={round(min_val, 1)}', zorder=3)  # 最小值

            # 标记中位数和平均值
            ax.scatter(x_pos, mean, color='red', s=100, label=f'Mean_{i}={round(mean, 1)}', zorder=3)  # 平均值
            ax.scatter(x_pos, median, color='blue', s=100, label=f'Median_{i}={round(median, 1)}', zorder=3)  # 中位数

            # 添加水平线以增强可视化
            ax.hlines(mean, x_pos - 0.2, x_pos + 0.2, colors='red', linestyles='--', linewidth=2, label=f'Mean Line {i}')
            ax.hlines(median, x_pos - 0.2, x_pos + 0.2, colors='blue', linestyles='-', linewidth=2, label=f'Median Line {i}')
        ax.legend()

        plt.show()

    def draw_ration_and_performance(self, idx):
        fig, ax1 = plt.subplots()
        X, y = DataModelUtils.load_exp_data(self.config.exp_data_fp.replace('IDX', str(idx)))
        min_y = 25
        max_y = 26
        y = ((y - min_y) / (max_y - min_y)) * 0.3 + 0.05

        px = [1, 2, 3, 4, 5, 6]
        for ratio, perf in zip(X, y):
            if perf > ((26 - min_y) / (max_y - min_y)) * 0.3 + 0.05:
                continue
            py = ratio.tolist()
            py.append(perf)
            ax1.plot(px, py)
        for i in [2, 3, 4, 5]:
            ax1.plot([i, i], [0.05, 0.35], color='black')
        ax1.set_xlim(1,6)
        ax1.set_ylim(0.05, 0.35)
        ax1.set_xticks([1, 2, 3, 4, 5, 6])
        ax1.set_xticklabels(['Au', 'Cu', 'Pd', 'Pt', 'Ir', 'Overpotential/mV'])
        ax2 = ax1.twinx()
        # ax2.set_ylim(min_y, max_y)
        ax2.set_ylabel('Over Potential / mV')
        plt.title(f"{idx} Experimental Batch")
        plt.show()

    def distance_correlation(self, X, Y):
        """计算两个变量之间的距离相关性"""
        X = np.atleast_2d(X).T
        Y = np.atleast_2d(Y).T

        def distance_matrix(A):
            return squareform(pdist(A, metric='euclidean'))

        A = distance_matrix(X)
        B = distance_matrix(Y)

        A_mean = A.mean(axis=0, keepdims=True)
        B_mean = B.mean(axis=0, keepdims=True)

        A_centered = A - A_mean - A_mean.T + A.mean()
        B_centered = B - B_mean - B_mean.T + B.mean()

        dcov_xy = np.sqrt((A_centered * B_centered).mean())
        dcov_xx = np.sqrt((A_centered * A_centered).mean())
        dcov_yy = np.sqrt((B_centered * B_centered).mean())

        return dcov_xy / np.sqrt(dcov_xx * dcov_yy)

    def draw_elements_relation_exp_by_mutual(self):
        X, y = DataModelUtils.load_all_exp_data_ignore_proj(self.config)
        # 计算互信息
        mutual_info = mutual_info_regression(X, y, random_state=42)

        # 将结果转为DataFrame
        mutual_info_df = pd.DataFrame(mutual_info, index=['Au','Cu','Pd','Pt','Ir'], columns=["Mutual Information"])

        # 绘制条形图
        plt.figure(figsize=(8, 5))
        mutual_info_df["Mutual Information"].plot(kind="bar")
        # plt.title("金属比例与性能的互信息")
        plt.ylabel("Mutual Information")
        plt.xlabel("Metal")
        plt.xticks(rotation=0)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.show()

    def draw_elements_relation_theo_by_mutual(self):
        X, y = DataModelUtils.load_theo_data(self.config.theo_data_fp)
        # 计算互信息
        mutual_info = mutual_info_regression(X, y, random_state=42)

        # 将结果转为DataFrame
        mutual_info_df = pd.DataFrame(mutual_info, index=['Au','Cu','Pd','Pt','Ir'], columns=["Mutual Information"])

        # 绘制条形图
        plt.figure(figsize=(8, 5))
        mutual_info_df["Mutual Information"].plot(kind="bar")
        # plt.title("金属比例与性能的互信息")
        plt.ylabel("Mutual Information")
        plt.xlabel("Metal")
        plt.xticks(rotation=0)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.show()

    def draw_elements_relation_exp_by_distance(self):
        X, y = DataModelUtils.load_all_exp_data_ignore_proj(self.config)

        columns = ['Au','Cu','Pd','Pt','Ir']
        data = pd.DataFrame(X, columns=columns)
        data['Over Potential'] = y

        # 计算距离相关性矩阵
        variables = data.columns
        n = len(variables)
        distance_corr_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                distance_corr_matrix[i, j] = self.distance_correlation(data[variables[i]].values, data[variables[j]].values)

        # 绘制热力图
        plt.figure(figsize=(10, 8))
        sns.heatmap(distance_corr_matrix, annot=True, xticklabels=variables, yticklabels=variables, cmap="coolwarm",
                    fmt=".2f")
        plt.title("Proportion of Metals and Experimental Overpotential Correlation Heatmap")
        plt.show()

    def draw_elements_relation_theo_by_distance(self):
        X, y = DataModelUtils.load_theo_data(self.config.theo_data_fp)

        columns = ['Au','Cu','Pd','Pt','Ir']
        data = pd.DataFrame(X, columns=columns)
        data['$\Delta G$'] = y

        # 计算距离相关性矩阵
        variables = data.columns
        n = len(variables)
        distance_corr_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                distance_corr_matrix[i, j] = self.distance_correlation(data[variables[i]].values, data[variables[j]].values)

        # 绘制热力图
        plt.figure(figsize=(10, 8))
        sns.heatmap(distance_corr_matrix, annot=True, xticklabels=variables, yticklabels=variables, cmap="coolwarm",
                    fmt=".2f")
        plt.title("Proportion of Metals and Theoretical Free Energy Correlation Heatmap")
        plt.show()

    def draw_elements_relation(self):
        X, y = DataModelUtils.load_all_exp_data_ignore_proj(self.config)
        # print(len(y))

        # 将数据转为DataFrame
        columns = ['Au','Cu','Pd','Pt','Ir']
        data = pd.DataFrame(X, columns=columns)
        data['Over Potential'] = y

        # 计算相关系数
        correlation_matrix = data.corr(method='kendall')

        # 绘制热力图
        plt.figure(figsize=(8, 6))
        sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", cbar=True)
        plt.title("Proportion of Metals and Experimental Overpotential Correlation Heatmap")
        plt.tight_layout()
        plt.show()

    def draw_elements_relation_theoretical(self):
        X, y = DataModelUtils.load_theo_data(self.config.theo_data_fp)
        y = np.exp(y)

        # 将数据转为DataFrame
        columns = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']
        data = pd.DataFrame(X, columns=columns)
        data['$\Delta G$'] = y

        # 计算相关系数
        correlation_matrix = data.corr(method='kendall')

        # 绘制热力图
        plt.figure(figsize=(8, 6))
        sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", cbar=True)
        plt.title("Proportion of Metals and Theoretical Free Energy Correlation Heatmap")
        plt.show()

    def filter_y(self, x, y):
        mask = y < 30
        x_filtered = x[mask,:]
        y_filtered = y[mask]
        return x_filtered, y_filtered

    def draw_perf_and_ratio(self, idxes):
        iters = ['1st', '2nd', '3rd']
        desc = self.descriptions[self.config.proj]

        fig = plt.figure(figsize=(25, 5), dpi=300)
        gs = gridspec.GridSpec(1, 5, figure=fig)

        for i, el in enumerate(self.config.elements):
            # plt.figure(figsize=(5, 5), dpi=300)
            ax = fig.add_subplot(gs[i])
            for idx in idxes:
                x, y = DataModelUtils.load_exp_data(self.config.exp_data_fp.replace('IDX', str(idx)))
                x, y = self.filter_y(x, y)
                if len(y) == 0:
                    continue
                xi = x[:,i]
                ax.scatter(xi, y, label=f"{iters[idx-1]} Experiments", alpha=0.5)
                ax.set_xlabel(f"Ratio of {el}")
                if i == 0:
                    ax.set_ylabel("Performance")
            # ax.set_title(desc)
            ax.legend()
        plt.suptitle(desc)
        plt.tight_layout()
        plt.show()

    def get_predict_data(self, idx):
        if idx == 'tot':
            model = DataModelUtils.load_tot_model(self.config)
        else:
            model = DataModelUtils.load_model(self.config, idx)
        grid_size = 31  # 网格分辨率
        grid = np.linspace(0.05, 0.35, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        # r = 100 if idx > 0 or self.config.proj == 'pure' else 1
        pred_perf = model(torch.tensor(mesh, dtype=torch.float)).detach().numpy().flatten()
        pred_perf = DataModelUtils.anti_normalize(self.config, idx, pred_perf)
        return mesh, pred_perf

    def get_predict_gaussian_data(self):
        x, y = DataModelUtils.load_all_exp_data_ignore_proj(self.config)
        x = DataModelUtils.normalize_x(x)
        y = DataModelUtils.normalize(self.config, 'tot', y)
        X_train, X_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=32)

        kernel = C(1.0, (1e-3, 1e3)) * RBF([1.0, 1.0, 1.0, 1.0, 1.0], (1e-2, 1e2))
        model = KNeighborsRegressor(n_neighbors=5)
        # model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42, alpha=1e-6)
        model.fit(X_train, y_train)

        p_train = model.predict(X_train)
        p_val = model.predict(X_val)

        p_train = DataModelUtils.anti_normalize(self.config, 'tot', p_train)
        p_val = DataModelUtils.anti_normalize(self.config, 'tot', p_val)
        y_train = DataModelUtils.anti_normalize(self.config, 'tot', y_train)
        y_val = DataModelUtils.anti_normalize(self.config, 'tot', y_val)

        train_r2 = r2_score(y_train, p_train)
        val_r2 = r2_score(y_val, p_val)

        # plt.figure(figsize=(6, 6))
        # plt.scatter(y_train, p_train, alpha=0.5, label=r'Train $R^2$ = %.3f' % train_r2)
        # plt.scatter(y_val, p_val, alpha=0.5, label=r'Test $R^2$ = %.3f' % val_r2)
        # min_v = min([y_train.min(), y_val.min(), p_train.min(), p_val.min()])
        # max_v = max([y_train.max(), y_val.max(), p_train.max(), p_val.max()])
        # plt.plot([min_v, max_v], [min_v, max_v])
        # plt.legend()
        # plt.xlabel('Experiment OverPotential (mV)')
        # plt.ylabel('Predicted Overpotential (mV)')
        # plt.savefig(os.path.join(self.config.fig_dp, 'train_val_knn_r2.jpg'))

        grid_size = 31  # 网格分辨率
        grid = np.linspace(0.05, 0.35, grid_size)
        mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
        mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

        pred_perf = model.predict(DataModelUtils.normalize_x(mesh))
        pred_perf = DataModelUtils.anti_normalize(self.config, 'tot', pred_perf)
        return mesh, pred_perf


    def draw_perf_and_ratio_all_data(self, model_idx):
        iters = ['1st', '2nd', '3rd']
        desc = self.descriptions[self.config.proj]

        fig = plt.figure(figsize=(25, 5), dpi=300)
        gs = gridspec.GridSpec(1, 5, figure=fig)
        # px, py = self.get_predict_data(model_idx)
        px, py = self.get_predict_gaussian_data()
        
        print(f"px: {px.shape}")
        print(f"py: {py.shape}")

        for i, el in enumerate(self.config.elements):
            ax = fig.add_subplot(gs[i])

            pxi = px[:,i]
            pxy = np.vstack([pxi, py])
            kde = gaussian_kde(pxy)
            # 创建网格
            xi = np.linspace(pxi.min() - 0.05, pxi.max() + 0.05, 50)
            yi = np.linspace(py.min() - 1, py.max() + 1, 50)
            Xi, Yi = np.meshgrid(xi, yi)
            zi = kde(np.vstack([Xi.ravel(), Yi.ravel()]))
            Zi = zi.reshape(Xi.shape)

            contour2 = ax.contour(Xi, Yi, Zi, levels=10, colors='purple', linewidths=1.5)
            ax.clabel(contour2, inline=True, fontsize=8)

            # plt.figure(figsize=(5, 5), dpi=300)

            # x, y = DataModelUtils.load_theo_data(self.config.theo_data_fp)
            x, y = DataModelUtils.load_all_exp_data_ignore_proj(self.config)
            # x, y = self.filter_y(x, y)
            # y = np.exp(y)
            if len(y) == 0:
                continue
            xi = x[:,i]
            ax.scatter(xi, y, alpha=0.5)
            ax.set_xlabel(f"Ratio of {el}")
            if i == 0:
                ax.set_ylabel("Performance")
            ax.set_ylim(15, 40)
            ax.legend()
            # break
        # plt.suptitle(f"All Theoretical Data")
        plt.suptitle(f"All Experimental Data")
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.fig_dp, 'perf_and_ratio_all_data_knn.jpg'))


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    du = DrawUtils(conf)
    # du.draw_perf_and_ratio([1, 2, 3])
    # du.draw_train_val_plot(0)
    # du.draw_perf_and_ratio_all_data('tot')
    # du.draw_ration_and_performance(2)
    # du.draw_ration_and_performance(3)
    # du.draw_train_val_plot_tot()
    du.draw_train_val_plot(0)
    # du.draw_train_val_plot(1)
    # du.draw_train_val_plot(2)
    # du.draw_train_val_plot(3)
    # du.draw_heatmap(0, add_recommend=True, cmap='GnBu')
    # du.draw_heatmap(1, add_recommend=True)
    # du.draw_heatmap(2, add_recommend=True)
    # du.draw_heatmap(3, add_recommend=True)
    # du.draw_heatmap_and_recommend(1, add_recommend=True)
    # du.draw_heatmap_full_ratio(0)
    # du.draw_heatmap_full_ratio(1)
    # du.draw_init_exp_ratios_violin(0)
    # du.draw_recommend_ratios_violin(0)
    # du.draw_recommend_ratios_violin(1)
    # du.draw_violin_for_each(0)
    # du.draw_violin_for_each(1)
    # du.draw_violin_for_each(2)
    # du.draw_violin_for_each(3)
    # du.draw_violin(0)
    # du.draw_violin(1)
    # du.draw_violin(2)
    # du.draw_elements_relation()
    # du.draw_elements_relation_theoretical()
    # du.draw_elements_relation_exp_by_distance()
    # du.draw_elements_relation_theo_by_distance()
    # du.draw_elements_relation_exp_by_mutual()
    # du.draw_elements_relation_theo_by_mutual()
