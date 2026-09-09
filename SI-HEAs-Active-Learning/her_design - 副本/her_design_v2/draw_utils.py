import os

import joblib

import numpy as np
from umap import UMAP
from cuspy import ConfigUtils
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from mpl_toolkits.axes_grid1 import make_axes_locatable


from her_design_v2.data_model_utils import DataModelUtils


random_state = 42
S = 100


class DrawUtils:

    @classmethod
    def draw_r2_scatter(cls, config, idx, target, model_name):
        nn_model = DataModelUtils.load_theo_model(config, idx)
        theo_df = DataModelUtils.load_prev_theo_data_as_df(config, idx)
        X = theo_df[config.elements].to_numpy(dtype=np.float32)
        y = theo_df[target].to_numpy(dtype=np.float32).flatten()
        nn_y = nn_model.predict(X)[:,0]
        r2 = r2_score(y, nn_y)
        plt.scatter(y, nn_y, c='r', s=S, alpha=0.6, edgecolors='w', label=f"R2 = {r2:.2f}")
        plt.xlabel(f'Actual {target} Adsorption Energy (mV)')
        plt.ylabel(f'Predicted {target} Adsorption Energy (mV)')
        plt.xlim(min(y), max(y))
        plt.ylim(min(nn_y), max(nn_y))
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    @classmethod
    def draw_previous_exp(cls, config, idx, umap):
        prev_x, _ = DataModelUtils.load_previous_exp_data(config, idx)
        prev_x = np.array(prev_x)
        x_xy = umap.transform(prev_x)
        plt.scatter(x_xy[:, 1], x_xy[:, 0], c='w', s=S, alpha=0.6, edgecolors='grey', label="Previous Experiments")

    @classmethod
    def draw_recommend(cls, config, idx, umap):
        global_X, global_y, local_X, local_y, strange_X, strange_y = DataModelUtils.load_recommend_data(config, idx+1)
        global_xy = umap.transform(np.array(global_X))
        local_xy = umap.transform(np.array(local_X))
        strange_xy = umap.transform(np.array(strange_X))
        plt.scatter(global_xy[:, 1], global_xy[:, 0], c='r', s=S, marker='p', edgecolors='w', label="Optimum")
        plt.scatter(local_xy[:, 1], local_xy[:, 0], c='b', s=S, marker='D', edgecolors='w', label="Potential")
        plt.scatter(strange_xy[:, 1], strange_xy[:, 0], c='g', s=S, marker='X', edgecolors='w', label="Exploration")

    @classmethod
    def draw_genetic_recommend(cls, config, idx, umap):
        X = DataModelUtils.load_recommend_data_by_genetic(config, idx+1)
        xy = umap.transform(np.array(X))
        plt.scatter(xy[:, 1], xy[:, 0], c='g', s=S, marker='p', edgecolors='w',)

    @classmethod
    def draw_exp_recommend_history_on_heat(cls, config, max_exp_idx, max_theo_idx, process):

        numbers = ["1st", "2nd", "3rd", "4th", "5th"]
        if process == 'pure_exp':
            model = DataModelUtils.load_pure_exp_model(config, max_exp_idx-1)
        else:
            model = DataModelUtils.load_theo_exp_model(config, max_exp_idx-1, max_theo_idx-1)

        heat_umap_fp = config.heat_umap_fp
        heat_mesh_fp = config.heat_mesh_fp
        heat_mesh_2d_fp = config.heat_mesh_2d_fp
        umap = joblib.load(heat_umap_fp)
        mesh = np.load(heat_mesh_fp)
        mesh_2d = np.load(heat_mesh_2d_fp)
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]
        z = model.predict(mesh)

        plt.figure(figsize=(10, 8), dpi=300)
        zi = plt.tricontourf(y, x, z, levels=100, cmap='Spectral', vmax=89.4, vmin=35.4)

        for idx in range(1, max_exp_idx+1):
            exp_ratio = DataModelUtils.load_exp_ratios_by_idx(config, idx)
            exp_xy = umap.transform(exp_ratio)

            plt.scatter(exp_xy[:, 1], exp_xy[:, 0], s=S, c=f"C{idx}", marker='p', edgecolors='w', label=f"The {numbers[idx-1]} Experimental Ratios")

            # plt.scatter(exp_xy[:4, 1], exp_xy[:4, 0], s=S, c=f"C{idx}", marker='p', edgecolors='w', label=f"The {numbers[idx-1]} Experimental Ratios - Global")
            # plt.scatter(exp_xy[4:6, 1], exp_xy[4:6, 0], s=S, c=f"C{idx}", marker='D', edgecolors='w', label=f"The {numbers[idx-1]} Experimental Ratios - Local")
            # plt.scatter(exp_xy[6:8, 1], exp_xy[6:8, 0], s=S, c=f"C{idx}", marker='X', edgecolors='w', label=f"The {numbers[idx-1]} Experimental Ratios - Strange (by Delta)")

        plt.ylim(min(x), max(x))
        plt.xlim(min(y), max(y))
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.xticks([])
        plt.yticks([])
        plt.colorbar(zi, label='Predicted Overpotential (mV)')

        plt.legend(loc="lower right")
        plt.tight_layout()

        plt.show()

    @classmethod
    def draw_theo_recommend_history_on_heat(cls, config, max_idx):

        numbers = ["1st", "2nd", "3rd", "4th", "5th"]

        model = DataModelUtils.load_theo_exp_model(config, max_idx, max_idx - 1)

        heat_umap_fp = config.heat_umap_fp
        heat_mesh_fp = config.heat_mesh_fp
        heat_mesh_2d_fp = config.heat_mesh_2d_fp
        umap = joblib.load(heat_umap_fp)
        mesh = np.load(heat_mesh_fp)
        mesh_2d = np.load(heat_mesh_2d_fp)
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]
        z = model.predict(mesh)

        plt.figure(figsize=(10, 8), dpi=300)
        zi = plt.tricontourf(y, x, z, levels=100, cmap='Spectral', vmax=89.4, vmin=35.4)

        for idx in range(1, max_idx+1):
            theo_ratio = DataModelUtils.load_theo_ratios_by_idx(config, idx)
            theo_xy = umap.transform(theo_ratio)

            plt.scatter(theo_xy[:, 1], theo_xy[:, 0], s=S, edgecolors='w', label=f"The {numbers[idx-1]} Calculation Ratios")

        plt.ylim(min(x), max(x))
        plt.xlim(min(y), max(y))
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.xticks([])
        plt.yticks([])
        plt.colorbar(zi, label='Predicted Overpotential (mV)')

        plt.legend(loc="lower right")
        plt.tight_layout()

        plt.show()

    @classmethod
    def draw_delta_heat(cls, config, exp_idx, theo_idx, process_name):
        heat_umap_fp = config.heat_umap_fp
        heat_mesh_fp = config.heat_mesh_fp
        heat_mesh_2d_fp = config.heat_mesh_2d_fp
        print(f"heat_mesh_fp: {heat_mesh_fp}, \nheat_mesh_2d_fp: {heat_mesh_2d_fp}, \nheat_umap_fp: {heat_umap_fp}")

        umap = joblib.load(heat_umap_fp)
        mesh = np.load(heat_mesh_fp)
        mesh_2d = np.load(heat_mesh_2d_fp)
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        if process_name == 'pure_exp':
            model = DataModelUtils.load_pure_exp_model(config, exp_idx)
            last_model = DataModelUtils.load_pure_exp_model(config, exp_idx - 1)
        else:
            model = DataModelUtils.load_theo_exp_model(config, exp_idx, theo_idx)
            last_model = DataModelUtils.load_theo_exp_model(config, exp_idx, theo_idx - 1)

        z = model.predict(mesh)
        last_z = last_model.predict(mesh)
        delta_z = np.abs(z - last_z)
        relative_z = delta_z / (np.abs(z + last_z))

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].tricontourf(y, x, z, levels=100, cmap='Spectral', vmax=102, vmin=32)
        contour1 = axes[1].tricontourf(y, x, last_z, levels=100, cmap='Spectral', vmax=102, vmin=32)
        contour2 = axes[2].tricontourf(y, x, delta_z, levels=100, cmap='Blues')
        contour3 = axes[3].tricontourf(y, x, relative_z, levels=100, cmap='Blues')
        if process_name == 'pure_exp':
            axes[0].set_title(f'Exp({exp_idx})')
            axes[1].set_title(f'Exp({exp_idx-1})')
        else:
            axes[0].set_title(f'Exp({exp_idx}) Theo({theo_idx})')
            axes[1].set_title(f'Exp({exp_idx}) Theo({theo_idx-1})')
        axes[2].set_title(f'Absolute Delta')
        axes[3].set_title(f'Relative Delta')

        for i in range(4):
            axes[i].set_xticks([])
            axes[i].set_yticks([])
            axes[i].set_xticklabels([])
            axes[i].set_yticklabels([])

        # fig.colorbar(contour1, ax=axes[1])  # 添加 colorbar
        # fig.colorbar(contour2, ax=axes[2])  # 添加 colorbar
        # fig.colorbar(contour3, ax=axes[3])  # 添加 colorbar

        plt.tight_layout()

        plt.show()

    @classmethod
    def draw_all_heat(cls, config, exp_idx, theo_idx):

        heat_umap_fp = config.heat_umap_fp
        heat_mesh_fp = config.heat_mesh_fp
        heat_mesh_2d_fp = config.heat_mesh_2d_fp

        print(f"heat_mesh_fp: {heat_mesh_fp}, \nheat_mesh_2d_fp: {heat_mesh_2d_fp}, \nheat_umap_fp: {heat_umap_fp}")

        print(f"UMAP and mesh data is available.")
        umap = joblib.load(heat_umap_fp)
        mesh = np.load(heat_mesh_fp)
        mesh_2d = np.load(heat_mesh_2d_fp)
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        model = DataModelUtils.load_theo_exp_model(config, exp_idx, theo_idx)

        z = model.predict(mesh)

        plt.figure(figsize=(4, 4), dpi=300)
        # zi = plt.tricontourf(y, x, z, levels=100, cmap='Spectral', vmax=102, vmin=32)
        zi = plt.tricontourf(y, x, z, levels=100, cmap='Spectral')

        plt.ylim(min(x), max(x))
        plt.xlim(min(y), max(y))
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.xticks([])
        plt.yticks([])
        # plt.colorbar(zi, label='Predicted Overpotential (mV)')

        # plt.legend(loc="lower right")
        plt.tight_layout()

        plt.show()

        # plt.savefig(config.heatmap_fp.replace('[ITER]', str(idx)))


    @classmethod
    def draw_heat(cls, config, idx, process_name):

        # heat_data_fp = config.heat_data_fp.replace('[ITER]', str(idx))
        # heat_umap_fp = config.heat_umap_fp.replace('[ITER]', str(idx))
        heat_umap_fp = config.heat_umap_fp
        heat_mesh_fp = config.heat_mesh_fp
        heat_mesh_2d_fp = config.heat_mesh_2d_fp

        print(f"heat_mesh_fp: {heat_mesh_fp}, \nheat_mesh_2d_fp: {heat_mesh_2d_fp}, \nheat_umap_fp: {heat_umap_fp}")

        if not os.path.exists(heat_mesh_fp) or not os.path.exists(heat_umap_fp) or not os.path.exists(heat_mesh_2d_fp):
            print(f"UMAP and mesh data is not available.")

            umap = UMAP(n_components=2, n_jobs=20)
            # umap = UMAP(n_components=2, random_state=random_state, n_jobs=20)
            # umap = UMAP(n_components=2, n_neighbors=30, init='pca', random_state=random_state, n_jobs=-1, low_memory=False)
            grid_size = 31  # 网格分辨率
            grid = np.linspace(0.05, 0.35, grid_size)
            mesh = np.array(np.meshgrid(grid, grid, grid, grid, grid)).T.reshape(-1, 5)
            mesh = mesh[np.isclose(mesh.sum(axis=1), 1)]  # 只保留总和为1的点

            mesh_2d = umap.fit_transform(mesh)
            x = mesh_2d[:, 0]
            y = mesh_2d[:, 1]

            joblib.dump(umap, heat_umap_fp)
            np.save(heat_mesh_2d_fp, mesh_2d)
            np.save(heat_mesh_fp, mesh)
        else:
            print(f"UMAP and mesh data is available.")
            umap = joblib.load(heat_umap_fp)
            mesh = np.load(heat_mesh_fp)
            mesh_2d = np.load(heat_mesh_2d_fp)
            x = mesh_2d[:, 0]
            y = mesh_2d[:, 1]

        if process_name == 'pure_exp':
            model = DataModelUtils.load_pure_exp_model(config, idx)
        else:
            model = DataModelUtils.load_theo_exp_model(config, idx)
        z = model.predict(mesh)

        plt.figure(figsize=(10, 8), dpi=300)
        zi = plt.tricontourf(y, x, z, levels=100, cmap='Spectral', vmax=89.4, vmin=35.4)
        cls.draw_previous_exp(config, idx, umap)
        # cls.draw_recommend(config, idx, umap)
        cls.draw_genetic_recommend(config, idx, umap)

        plt.ylim(min(x), max(x))
        plt.xlim(min(y), max(y))
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.xticks([])
        plt.yticks([])
        plt.colorbar(zi, label='Predicted Overpotential (mV)')

        plt.legend(loc="lower right")
        plt.tight_layout()

        plt.savefig(config.heatmap_fp.replace('[ITER]', str(idx)))

    @classmethod
    def draw_distance(cls, config, idx):
        prev_X, prev_y = DataModelUtils.load_previous_exp_data(config, idx)
        prev_X = np.array(prev_X)

        umap = joblib.load(config.heat_umap_fp)
        mesh = np.load(config.heat_mesh_fp)
        mesh_2d = np.load(config.heat_mesh_2d_fp)
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        diff = mesh[:, None, :] - prev_X[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)
        nearest_dist = dist_matrix.min(axis=1)
        plt.figure(figsize=(8, 8), dpi=300)
        zi = plt.tricontourf(y, x, nearest_dist, levels=100, cmap='Spectral')

        prev_2d = umap.transform(prev_X)
        plt.scatter(prev_2d[:, 1], prev_2d[:, 0], marker='o', c='r')
        plt.show()

    @classmethod
    def draw_ratio_distribution(cls, ratios_fp, el_names):
        ratios_df = pd.read_csv(ratios_fp, encoding='utf-8')

        el_values = []
        group = []
        for el_name in el_names:
            values = ratios_df[el_name].to_list()
            if isinstance(values[0], str) and values[0].endswith('ml'):
                values = [float(v[:-2]) for v in values]
            el_values.extend(values)
            group.extend([el_name] * len(values))

        draw_df = pd.DataFrame({"Group": group, "Value": el_values})

        plt.figure(figsize=(10, 4), dpi=300)
        sns.violinplot(data=draw_df, x='Group', y='Value', palette='Set3')
        sns.stripplot(data=draw_df, x='Group', y='Value', color='red', alpha=0.3)
        plt.tight_layout()
        plt.show()

    @classmethod
    def draw_performance_change(cls, config, max_idx):
        groups = []
        values = []
        for idx in range(1, max_idx + 1):
            perform = DataModelUtils.load_exp_perform_by_idx(config, idx)
            if 'genetic' not in config.prefix:
                perform = perform[:4]
            groups += [str(idx)] * len(perform)
            values = np.concatenate([values, perform])
        df = pd.DataFrame({"Group": groups, "Value": values})

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
        ax.set_title('Violin Plot of Performance Data')
        ax.set_xlabel('Experimental Batch')
        ax.set_ylabel('Over Potential / mV')
        plt.ylim([0, 200])

        # 添加数据点
        sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)

        for i in range(1, max_idx+1):
            y1 = df[df['Group'] == str(i)]['Value'].values
        #     mean = np.mean(y1)
        #     median = np.median(y1)
        #     max_val = np.max(y1)
            min_val = np.min(y1)
            # 标记最大值和最小值
            x_pos = i-1
        #     ax.scatter(x_pos, max_val, color='green', s=100, label=f'Max_{i}={round(max_val,1)}', zorder=3)  # 最大值
            ax.scatter(x_pos, min_val, color=f'C{i-1}', s=100, label=f'Min_{i}={round(min_val, 1)}', zorder=3)  # 最小值
        #
        #     # 标记中位数和平均值
        #     ax.scatter(x_pos, mean, color='red', s=100, label=f'Mean_{i}={round(mean, 1)}', zorder=3)  # 平均值
        #     ax.scatter(x_pos, median, color='blue', s=100, label=f'Median_{i}={round(median, 1)}', zorder=3)  # 中位数
        #
        #     # 添加水平线以增强可视化
        #     ax.hlines(mean, x_pos - 0.2, x_pos + 0.2, colors='red', linestyles='--', linewidth=2, label=f'Mean Line {i}')
        #     ax.hlines(median, x_pos - 0.2, x_pos + 0.2, colors='blue', linestyles='-', linewidth=2, label=f'Median Line {i}')
        ax.legend()

        plt.show()

    @classmethod
    def _draw_result_distribution(cls, config, idx, ax):
        exp_performance = DataModelUtils.load_exp_perform_by_idx(config, idx)
        data_df = pd.DataFrame({'Value': exp_performance, 'Group': [f'Iter-{idx-1}'] * len(exp_performance)})
        sns.violinplot(data=data_df, ax=ax, x='Group', y='Value', palette='Set3')
        sns.stripplot(data=data_df, ax=ax, x='Group', y='Value', color='C0', alpha=0.3)

        ax.set_ylim(-10, 200)
        ax.set_xlabel(None)
        ax.text(0.1, 0, r"$\eta_{Min}$="+str(round(np.min(exp_performance), 1))+"mV")

    @classmethod
    def _draw_result_distribution_gloss(cls, config, idx, ax):
        exp_performance = DataModelUtils.load_exp_perform_by_idx(config, idx)

        exp_global = exp_performance[:4]
        global_data_df = pd.DataFrame({'Value': exp_global, 'Group': [f"Iter-{idx-1}"]*len(exp_global)})
        if idx == 3:
            sns.violinplot(data=global_data_df, ax=ax, x='Group', y='Value', palette='Set1', alpha=1, label='Global Optima')
        else:
            sns.violinplot(data=global_data_df, ax=ax, x='Group', y='Value', palette='Set1', alpha=1)
        # sns.stripplot(data=global_data_df, ax=ax, x='Group', y='Value', color='C0', alpha=0.3)

        all_data_df = pd.DataFrame({'Value': exp_performance, 'Group': [f"Iter-{idx-1}"] * len(exp_performance)})
        if idx == 3:
            sns.violinplot(data=all_data_df, ax=ax, x='Group', y='Value', palette='Set3', alpha=0.4, label="All Data")
        else:
            sns.violinplot(data=all_data_df, ax=ax, x='Group', y='Value', palette='Set3', alpha=0.4)
        sns.stripplot(data=all_data_df, ax=ax, x='Group', y='Value', color='C0', alpha=0.3)

        # exp_local = exp_performance[4:6]
        # local_data_df = pd.DataFrame({'Value': exp_local, 'Group': [str(idx)] * len(exp_local)})
        # sns.violinplot(data=local_data_df, ax=ax, x='Group', y='Value', palette='Set2', alpha=0.6)
        # sns.stripplot(data=local_data_df, ax=ax, x='Group', y='Value', color='C0', alpha=0.3)
        #
        # exp_strange = exp_performance[6:]
        # strange_data_df = pd.DataFrame({'Value': exp_strange, 'Group': [str(idx)] * len(exp_strange)})
        # sns.violinplot(data=strange_data_df, ax=ax, x='Group', y='Value', palette='Set1', alpha=0.6)
        # sns.stripplot(data=strange_data_df, ax=ax, x='Group', y='Value', color='C0', alpha=0.3)

        ax.set_ylim(-10, 200)
        ax.set_xlabel(None)
        ax.text(0.1, 0, r"$\eta_{Min}$=" + str(round(np.min(exp_performance), 1)) + "mV")
        # if idx == 3:
        #     ax.legend(loc='upper left')

    @classmethod
    def _draw_r2(cls, config, idx, ax):
        if 'pure' in config.prefix:
            model = DataModelUtils.load_pure_exp_model(config, idx)
        else:
            if idx == 3:
                model = DataModelUtils.load_theo_exp_model(config, idx, idx-1)
            else:
                model = DataModelUtils.load_theo_exp_model(config, idx, idx)
        ratios, real = DataModelUtils.load_previous_exp_data(config, idx)
        ratios = np.array(ratios)
        pred = model.predict(ratios)

        r2 = r2_score(real, pred)
        if idx != 3:
            for i in range(idx):
                ax.scatter(x=real[i*8:(i+1)*8], y=pred[i*8:(i+1)*8])
        elif idx == 3:
            for i in range(idx):
                ax.scatter(x=real[i * 8:(i + 1) * 8], y=pred[i * 8:(i + 1) * 8], label=f"Iter-{i}")
            # ax.legend()
        ax.plot([25, 120], [25, 120], c='C1', ls='--')
        ax.text(95, 30, r"R2="+str(round(r2, 2)))

        ax.set_ylim(25, 120)
        ax.set_xlim(25, 120)

        ax.set_xlabel(r"Experiment $\eta$ (mV)")

    @classmethod
    def _draw_recommend(cls, config, idx, umap, ax):
        exp_ratio = DataModelUtils.load_exp_ratios_by_idx(config, idx+1)
        exp_xy = umap.transform(exp_ratio)
        if 'genetic' in config.prefix:
            ax.scatter(exp_xy[:,1], exp_xy[:,0], s=S, c=f'C{idx}', marker='p', edgecolors='w')
        else:
            ax.scatter(exp_xy[:4, 1], exp_xy[:4, 0], s=S, c=f"C{idx}", marker='p', edgecolors='w', label=f"Global Optima")
            ax.scatter(exp_xy[4:6, 1], exp_xy[4:6, 0], s=S, c=f"C{idx}", marker='D', edgecolors='w', label=f"Local Optima")
            ax.scatter(exp_xy[6:8, 1], exp_xy[6:8, 0], s=S, c=f"C{idx}", marker='^', edgecolors='w', label=f"Unexplored Region")

    @classmethod
    def _draw_heat(cls, config, idx, ax):
        heat_umap_fp = config.heat_umap_fp
        heat_mesh_fp = config.heat_mesh_fp
        heat_mesh_2d_fp = config.heat_mesh_2d_fp

        umap = joblib.load(heat_umap_fp)
        mesh = np.load(heat_mesh_fp)
        mesh_2d = np.load(heat_mesh_2d_fp)
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]

        if config.prefix == 'pure_exp':
            model = DataModelUtils.load_pure_exp_model(config, idx)
        else:
            model = DataModelUtils.load_theo_exp_model(config, idx, min(idx, 2))
        z = model.predict(mesh)

        print(f"min: {np.min(z)}\nmax: {np.max(z)}")

        zi = ax.tricontourf(y, x, z, levels=100, cmap='Spectral', vmax=102, vmin=32)

        cls._draw_recommend(config, idx, umap, ax)

        return zi

    @classmethod
    def draw_results(cls, config):
        fig, axes = plt.subplots(3, 4, figsize=(12, 9), dpi=300)

        for i in range(1, 4):
            ax = axes[0, i-1]

            if i == 1 or 'genetic' in config.prefix:
                cls._draw_result_distribution(config, i, ax)
            else:
                cls._draw_result_distribution_gloss(config, i, ax)

            if i == 1:
                ax.set_ylabel(r"$\eta$ (mV)")
            else:
                ax.set_ylabel(None)
                ax.set_yticklabels([])
                ax.set_yticks([])
        handles, labels = axes[0, 2].get_legend_handles_labels()
        axes[0, 2].legend().remove()
        axes[0, 3].legend(handles, labels, loc='upper left')
        axes[0, 3].set_axis_off()

        for i in range(1, 4):
            ax = axes[1, i-1]
            cls._draw_r2(config, i, ax)

            if i == 1:
                ax.set_ylabel(r"Predicted $\eta$ (mV)")
            else:
                ax.set_ylabel(None)
                ax.set_yticklabels([])
                ax.set_yticks([])
        handles, labels = axes[1, 2].get_legend_handles_labels()
        axes[1, 3].legend(handles, labels, loc='upper left')
        axes[1, 3].set_axis_off()

        zi = None
        for i in range(1, 4):
            ax = axes[2, i-1]
            ax.set_xticks([])
            ax.set_xticklabels([])
            ax.set_yticks([])
            ax.set_yticklabels([])

            zi = cls._draw_heat(config, i, ax)

            if i == 1:
                ax.set_ylabel("UMAP 2")
            ax.set_xlabel("UMAP 1")
        handles, labels = axes[2, 2].get_legend_handles_labels()
        axes[2, 3].legend(handles, labels, loc='upper left')
        axes[2, 3].set_axis_off()
        divider = make_axes_locatable(axes[2, 3])
        cax = divider.append_axes("right", size="5%", pad=0.1)
        fig.colorbar(zi, cax=cax, label=r"Predicted $\eta$ (mV)")

        # plt.legend()
        plt.tight_layout()
        plt.show()

    @classmethod
    def draw_genetic_with_gloss(cls):
        genetic_config = ConfigUtils.load_config('../config_v2.json').her_genetic_config
        gloss_config = ConfigUtils.load_config('../config_v2.json').her_config

        genetic_model = DataModelUtils.load_theo_exp_model(genetic_config, 3, 2)
        gloss_model = DataModelUtils.load_theo_exp_model(gloss_config, 3, 2)

        genetic_x, generic_y = DataModelUtils.load_previous_exp_data(genetic_config, 3)
        genetic_x = np.array(genetic_x)

        gloss_x, gloss_y = DataModelUtils.load_previous_exp_data(gloss_config, 3)
        gloss_x = np.array(gloss_x)

        gloss_pred_by_genetic = genetic_model.predict(gloss_x)
        genetic_pred_by_gloss = gloss_model.predict(genetic_x)

        plt.figure(figsize=(4, 4), dpi=300)
        r2 = r2_score(gloss_y, gloss_pred_by_genetic)
        plt.scatter(gloss_y, gloss_pred_by_genetic, label=f"R2 = {round(r2, 2)}", alpha=0.6)
        plt.plot([25, 120], [25, 120], c='C1', ls='--')
        plt.xlabel(f"Experiment $\eta$ from GLOSS")
        plt.ylabel(f"Predicted $\eta$ by model from Genetic")
        plt.legend()
        plt.tight_layout()
        plt.show()

        plt.close()
        plt.figure(figsize=(4, 4), dpi=300)
        r2 = r2_score(generic_y, genetic_pred_by_gloss)
        plt.scatter(generic_y, genetic_pred_by_gloss, label=f"R2 = {round(r2, 2)}", alpha=0.6)
        plt.plot([25, 120], [25, 120], c='C1', ls='--')
        plt.xlabel(f"Experiment $\eta$ from Genetic")
        plt.ylabel(f"Predicted $\eta$ by model from GLOSS")
        plt.tight_layout()
        plt.legend()
        plt.show()

    @classmethod
    def draw_genetic_and_gloss_with_all_data(cls, max_idx):

        genetic_config = ConfigUtils.load_config('../config_v2.json').her_genetic_config
        gloss_config = ConfigUtils.load_config('../config_v2.json').her_config

        genetic_model = DataModelUtils.load_theo_exp_model(genetic_config, 3, 2)
        gloss_model = DataModelUtils.load_theo_exp_model(gloss_config, 3, 2)

        dict_exp_data = {}
        dict_pred_gloss_data = {}
        dict_pred_genetic_data = {}
        all_exp_data = None
        all_gloss_data = None
        all_genetic_data = None
        configs = [ConfigUtils.load_config('../config_v2.json').her_config,
                   ConfigUtils.load_config('../config_v2.json').her_genetic_config,
                   ConfigUtils.load_config('../config_v2.json').her_pure_exp_config]
        labels = ['Theo-Exp & GLOSS', 'Theo-Exp & Genetic', 'Pure-Exp & GLOSS']
        for i, (label, config) in enumerate(zip(labels, configs)):
            if i == 0:
                min_idx = 1
            else:
                min_idx = 2
            x, y = DataModelUtils.load_previous_exp_data(config, 3, min_idx=min_idx)
            x = np.array(x)
            dict_exp_data[label] = y
            dict_pred_gloss_data[label] = gloss_model.predict(x)
            dict_pred_genetic_data[label] = genetic_model.predict(x)
            if i == 0:
                all_exp_data = y
                all_gloss_data = dict_pred_gloss_data[label]
                all_genetic_data = dict_pred_genetic_data[label]
            else:
                all_exp_data = np.concatenate((all_exp_data, y), axis=0)
                all_gloss_data = np.concatenate((all_gloss_data, dict_pred_gloss_data[label]), axis=0)
                all_genetic_data = np.concatenate((all_genetic_data, dict_pred_genetic_data[label]), axis=0)

        plt.figure(figsize=(4, 4), dpi=300)
        r2 = r2_score(all_exp_data, all_genetic_data)
        mae = mean_absolute_error(all_exp_data, all_genetic_data)
        rmse = root_mean_squared_error(all_exp_data, all_genetic_data)
        for label, pred in dict_pred_genetic_data.items():
            exp = dict_exp_data[label]
            plt.scatter(exp, pred, label=label, alpha=0.6)
        plt.plot([25, 140], [25, 140], c='C1', ls='--')
        plt.text(100, 40, f"R2 = {round(r2, 2)}\nMAE = {round(mae, 2)}\nRMSE = {round(rmse, 2)}",
                 verticalalignment='top')
        plt.legend()
        plt.xlabel(f"Experimental $\eta$")
        plt.ylabel(f"Predicted $\eta$ by Model from Genetic")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(4, 4), dpi=300)
        r2 = r2_score(all_exp_data, all_gloss_data)
        mae = mean_absolute_error(all_exp_data, all_gloss_data)
        rmse = root_mean_squared_error(all_exp_data, all_gloss_data)
        for label, pred in dict_pred_gloss_data.items():
            exp = dict_exp_data[label]
            plt.scatter(exp, pred, label=label, alpha=0.6)
        plt.plot([25, 140], [25, 140], c='C1', ls='--')
        plt.text(100, 40, f"R2 = {round(r2, 2)}\nMAE = {round(mae, 2)}\nRMSE = {round(rmse, 2)}",
                 verticalalignment='top')
        plt.legend()
        plt.xlabel(f"Experimental $\eta$")
        plt.ylabel(f"Predicted $\eta$ by Model from GLOSS")
        plt.tight_layout()
        plt.show()

        # genetic_x, generic_y = DataModelUtils.load_previous_exp_data(genetic_config, 3)
        # genetic_x = np.array(genetic_x)

        # gloss_x, gloss_y = DataModelUtils.load_previous_exp_data(gloss_config, 3)
        # gloss_x = np.array(gloss_x)

        # gloss_pred_by_genetic = genetic_model.predict(gloss_x)
        # genetic_pred_by_gloss = gloss_model.predict(genetic_x)
        #
        # plt.figure(figsize=(4, 4), dpi=300)
        # r2 = r2_score(gloss_y, gloss_pred_by_genetic)
        # plt.scatter(gloss_y, gloss_pred_by_genetic, label=f"R2 = {round(r2, 2)}", alpha=0.6)
        # plt.plot([25, 120], [25, 120], c='C1', ls='--')
        # plt.xlabel(f"Experiment $\eta$ from GLOSS")
        # plt.ylabel(f"Predicted $\eta$ by model from Genetic")
        # plt.legend()
        # plt.tight_layout()
        # plt.show()
        #
        # plt.close()
        # plt.figure(figsize=(4, 4), dpi=300)
        # r2 = r2_score(generic_y, genetic_pred_by_gloss)
        # plt.scatter(generic_y, genetic_pred_by_gloss, label=f"R2 = {round(r2, 2)}", alpha=0.6)
        # plt.plot([25, 120], [25, 120], c='C1', ls='--')
        # plt.xlabel(f"Experiment $\eta$ from Genetic")
        # plt.ylabel(f"Predicted $\eta$ by model from GLOSS")
        # plt.tight_layout()
        # plt.legend()
        # plt.show()


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config_v2.json')
    # DrawUtils.draw_ratio_distribution(conf.ratios_for_exp_fp.replace("[ITER]", "1"), conf.her_config.elements)
    # DrawUtils.draw_ratio_distribution(conf.ratios_for_theo_fp.replace("[ITER]", "1"), conf.her_config.elements)
    # DrawUtils.draw_ratio_distribution(conf.her_config.ratios_for_theo_fp.replace("[ITER]", "2"), conf.her_config.elements)
    # DrawUtils.draw_ratio_distribution(conf.her_genetic_config.ratios_for_theo_fp.replace("[ITER]", "2"), conf.her_config.elements)
    # DrawUtils.draw_heat(conf.her_pure_exp_config, 1)
    # DrawUtils.draw_heat(conf.her_genetic_config, 2, 'theo_exp')
    # DrawUtils.draw_distance(conf.her_pure_exp_config, 1)
    # DrawUtils.draw_distance(conf.her_genetic_config, 2)
    # DrawUtils.draw_r2_scatter(conf.her_config, 1, "H", "highway")
    # DrawUtils.draw_theo_recommend_history_on_heat(conf.her_config, 2)
    # DrawUtils.draw_theo_recommend_history_on_heat(conf.her_genetic_config, 2)
    # DrawUtils.draw_delta_heat(conf.her_config, 2, 2, "theo_exp")
    # DrawUtils.draw_exp_recommend_history_on_heat(conf.her_genetic_config, 3, 3, "theo_exp")
    # DrawUtils.draw_performance_change(conf.her_pure_exp_config, 3)
    # DrawUtils.draw_performance_change(conf.her_config, 3)
    # DrawUtils.draw_performance_change(conf.her_genetic_config, 3)
    DrawUtils.draw_results(conf.her_config)
    # DrawUtils.draw_results(conf.her_genetic_config)
    # DrawUtils.draw_results(conf.her_pure_exp_config)
    # DrawUtils.draw_genetic_with_gloss()
    # DrawUtils.draw_genetic_and_gloss_with_all_data(3)
    # DrawUtils.draw_all_heat(conf.her_all_config, 3, 2)
