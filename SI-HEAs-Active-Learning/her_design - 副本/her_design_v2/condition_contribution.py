import pandas as pd
from cuspy import ConfigUtils
from jupyter_client.session import new_id
from tqdm import tqdm
import numpy as np
from matplotlib import pyplot as plt
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

from her_design_v2.data_model_utils import DataModelUtils


S = 60


class ConditionContribution:

    def __init__(self, config, exp_idx, theo_idx):
        self.config = config
        self.exp_idx = exp_idx
        self.theo_idx = theo_idx
        self.model = DataModelUtils.load_theo_exp_model(config, exp_idx, theo_idx)

    def calculate_local_adsorption_contribution(self, sample, adsorption_mean):
        """
        计算单个样本中吸附能的局部贡献度
        """
        # 获取基准预测（所有特征）
        baseline_pred = self.model.predict_by_exp(sample.reshape(1, -1))[0]

        # 创建一个副本，将吸附能设为0（或均值）
        modified_sample = sample.copy()

        contributions = []

        # 计算每个吸附能的边际贡献
        temp_sample = sample.copy()
        temp_sample[5:] = adsorption_mean
        pred_without_i = self.model.predict_by_exp(temp_sample.reshape(1, -1))[0]
        contribution = pred_without_i - baseline_pred
        # for i in range(5):  # 5个吸附能
        #     temp_sample = sample.copy()
        #     temp_sample[5 + i] = adsorption_mean[i]  # 将第i个吸附能设为均值
        #     pred_without_i = self.model.predict_by_exp(temp_sample.reshape(1, -1))[0]
        #     contributions.append(baseline_pred - pred_without_i)

        return baseline_pred, contribution

    @staticmethod
    def is_fraction_less_than_1_over_256(number):
        """
        判断输入的小数乘以256后的小数部分是否小于1/256

        参数:
            number (float): 输入的小数

        返回:
            bool: 如果小数部分小于1/256，返回True；否则返回False
        """
        # 计算乘以256后的结果
        result = number * 256

        # 提取小数部分
        fractional_part = result - int(result)

        # 判断小数部分是否小于1/256
        return abs(fractional_part) < 0.3

    def draw_heat(self, contributions, recommend_indices):

        # contributions[np.abs(contributions) >= 20] *= 2
        contributions = np.exp(np.exp(contributions)) / 16.5

        heat_mesh_2d_fp = self.config.heat_mesh_2d_fp
        mesh_2d = np.load(heat_mesh_2d_fp)
        x = mesh_2d[:, 0]
        y = mesh_2d[:, 1]
        z = contributions
        plt.figure(figsize=(10, 8), dpi=300)
        zi = plt.tricontourf(y, x, z, levels=10, cmap='Blues')
        # zi = plt.tricontourf(y, x, z, levels=[0, 5, 10, 20, 40], cmap='Blues')
        # contour = plt.tricontour(x, y, z, levels=5, colors='black', linewidths=0.5)
        # contour = plt.tricontour(y, x, z, levels=[20], colors='red', linewidths=1.5)  # 指定 levels 为 [20]

        for n, idx in enumerate(recommend_indices):
            xy = mesh_2d[idx]
            if n == 0:
                plt.scatter(xy[1], xy[0], c='r', s=S, edgecolors='w', label="Recommendation for Calculation")
            else:
                plt.scatter(xy[1], xy[0], c='r', s=S, edgecolors='w')

        plt.ylim(min(x), max(x))
        plt.xlim(min(y), max(y))
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.xticks([])
        plt.yticks([])
        plt.colorbar(zi, label='Theoretical Contribution')

        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    def contribution_calculation(self, exp_theo_mesh, mean_theo, mean_exp):
        baseline_pred = self.model.predict_by_exp(exp_theo_mesh)

        theo_mesh = exp_theo_mesh.copy()
        theo_mesh[:, -5:] = mean_theo

        exp_mesh = exp_theo_mesh.copy()
        exp_mesh[:, :5] = mean_exp

        theo_pred = self.model.predict_by_exp(theo_mesh)
        exp_pred = self.model.predict_by_exp(exp_mesh)

        theo_contribution = theo_pred - baseline_pred
        exp_contribution = exp_pred - baseline_pred

        relative_theo_contribution = theo_contribution / (np.abs(theo_contribution) + np.abs(exp_contribution))

        return relative_theo_contribution


    def condition_contribution_analysis(self, n_scenarios=50):
        prev_theo = DataModelUtils.load_prev_theo_data_as_df(self.config, self.theo_idx)
        prev_ratios = prev_theo[self.config.elements].values

        heat_mesh_fp = self.config.heat_mesh_fp
        mesh = np.load(heat_mesh_fp)
        theo_mesh = self.model.predict_by_theo(mesh)
        mean_theo = np.mean(theo_mesh, axis=0)
        mean_exp = np.mean(mesh, axis=0)
        new_mesh = np.concatenate([mesh, theo_mesh], axis=1)

        # baseline_pred = self.model.predict_by_exp(new_mesh)
        # new_mesh[:, -5:] = mean_theo
        # pred_without_theo = self.model.predict_by_exp(new_mesh)
        # contributions = pred_without_theo - baseline_pred

        contributions = self.contribution_calculation(new_mesh, mean_theo, mean_exp)
        abs_contributions = np.abs(contributions)

        contributions = np.array(contributions)
        tot_contribution = np.mean(abs_contributions)
        mean_contribution = np.mean(abs_contributions)
        print("tot_contribution", tot_contribution)
        print("max contribution", np.max(abs_contributions))
        print()
        np.save(self.config.theo_contributions_fp.replace('[ITER]', str(self.exp_idx)).replace('[TI]', str(self.theo_idx)), contributions)

        indices = np.where(abs_contributions >= 20)[0]

        # np.random.shuffle(indices)
        recommend_ratios = []
        recommend_indices = []

        # indices = np.argpartition(abs_contributions, -10000)[-10000:]
        # sorted_indices = indices[np.argsort(abs_contributions[indices])[::-1]]
        sorted_indices = np.argsort(abs_contributions)[::-1]
        # sorted_conditions = abs_contributions[sorted_indices]
        for i in sorted_indices:
            ratio = mesh[i]
            contri = abs_contributions[i]
            if contri < 0.8:
                break
            if any([np.sum(np.abs(ratio - prev_ratio)) < 0.04 for prev_ratio in prev_ratios]):
                print(f"[skip prev]")
                continue
            if any([np.sum(np.abs(ratio - rec_ratio)) < 0.08 for rec_ratio in recommend_ratios]):
                print(f"skip reco")
                continue
            recommend_ratios.append(ratio)
            recommend_indices.append(i)
            # if all([self.is_fraction_less_than_1_over_256(r) for r in ratio]):
                # ns = [int(256 * r) for r in ratio]

                # recommend_ratios.append(ratio)
            if len(recommend_ratios) >= 100:
                break
            # else:
            #     print("skip fraction")
        recommend_ratios = np.array(recommend_ratios)
        df = pd.DataFrame(recommend_ratios, columns=self.config.elements)
        df.to_csv(self.config.ratios_for_theo_fp.replace('[ITER]', str(self.exp_idx+1)), encoding='utf-8', index=False, float_format='%.2f')

        self.draw_heat(abs_contributions, recommend_indices=recommend_indices)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config_v2.json').her_config
    # conf = ConfigUtils.load_config('../config_v2.json').her_genetic_config
    cc = ConditionContribution(conf, 3, 2)
    cc.condition_contribution_analysis()
