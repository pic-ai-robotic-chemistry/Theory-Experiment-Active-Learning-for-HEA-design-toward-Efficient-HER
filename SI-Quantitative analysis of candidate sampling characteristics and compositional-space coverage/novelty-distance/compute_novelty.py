"""
Novelty distance 计算（GA vs GLOSS）
====================================

对第 t 批的每个新推荐配比 x_i，计算它到该路线此前所有已测试配比 D_{t-1} 的最近距离：

    d_novelty(x_i) = min_{x_j in D_{t-1}} d(x_i, x_j)

D_{t-1} = 第 1 到 t-1 批的全部配比（本项目中每批推荐配比即当批实际测试配比）。
第 1 批来自理论模型，此前没有实验配比，因此从第 2 批开始计算。

两种距离 d：
  euclidean : 五元素配比归一化到总和 = 1 后的欧氏距离
  aitchison : 成分数据的 Aitchison 距离。先做中心对数比变换
              clr(x) = ln x - mean(ln x)，再取欧氏距离。要求所有分量 > 0，
              本数据所有配比都在 [0.05, 0.35] 内，满足条件。

统计：每批、每策略给出 n、中位数、均值、四分位数、最小、最大；
      GA 与 GLOSS 之间做单侧 Mann-Whitney U 检验（备择假设 GLOSS > GA），
      并给出 Cliff's delta 作为效应量（P(GLOSS > GA) - P(GLOSS < GA)，取值 -1 到 1）。

输出：novelty_per_point.csv（逐点）、novelty_summary.csv（汇总）
依赖：numpy, pandas, scipy
用法：python compute_novelty.py
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
ELEMENTS = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']
N_BATCH = 4
STRATEGIES = [('theo-gen', 'GA'), ('theo-tra', 'GLOSS')]


def load_batches(key):
    batches = []
    for k in range(1, N_BATCH + 1):
        df = pd.read_csv(os.path.join(DATA_DIR, f'recommend_perf_highway_nn-{key}_{k}.csv'))
        for el in ELEMENTS:
            if df[el].dtype == object:
                df[el] = df[el].str.strip('ml').astype(float)
        X = df[ELEMENTS].values.astype(float)
        batches.append(X / X.sum(axis=1, keepdims=True))
    return batches


def clr(X):
    L = np.log(X)
    return L - L.mean(axis=1, keepdims=True)


def cliffs_delta(a, b):
    """P(a > b) - P(a < b)。"""
    diff = a[:, None] - b[None, :]
    return ((diff > 0).mean() - (diff < 0).mean())


def main():
    data = {name: load_batches(key) for key, name in STRATEGIES}
    per_point = []
    for name, batches in data.items():
        for t in range(1, N_BATCH):                    # t 是 0-based 批索引，对应第 t+1 批
            prior = np.vstack(batches[:t])
            new = batches[t]
            d_euc = cdist(new, prior).min(axis=1)
            d_ait = cdist(clr(new), clr(prior)).min(axis=1)
            for i in range(len(new)):
                per_point.append([name, t + 1, i + 1, *np.round(new[i], 4),
                                  round(d_euc[i], 5), round(d_ait[i], 5)])
    pp = pd.DataFrame(per_point, columns=['strategy', 'batch', 'point', *ELEMENTS,
                                          'novelty_euclidean', 'novelty_aitchison'])
    pp.to_csv(os.path.join(HERE, 'novelty_per_point.csv'), index=False)

    rows = []
    for metric in ['novelty_euclidean', 'novelty_aitchison']:
        for batch in list(range(2, N_BATCH + 1)) + ['2-4 pooled']:
            sel = pp if batch == '2-4 pooled' else pp[pp['batch'] == batch]
            ga = sel[sel['strategy'] == 'GA'][metric].values
            gl = sel[sel['strategy'] == 'GLOSS'][metric].values
            p = mannwhitneyu(gl, ga, alternative='greater').pvalue
            delta = cliffs_delta(gl, ga)
            for name, v in [('GA', ga), ('GLOSS', gl)]:
                rows.append(dict(metric=metric.replace('novelty_', ''), batch=batch, strategy=name,
                                 n=len(v), median=np.median(v), mean=v.mean(),
                                 q25=np.percentile(v, 25), q75=np.percentile(v, 75),
                                 min=v.min(), max=v.max(),
                                 mannwhitney_p_gloss_gt_ga=p, cliffs_delta_gloss_vs_ga=delta))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(HERE, 'novelty_summary.csv'), index=False, float_format='%.5g')
    pd.set_option('display.width', 220)
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4g}'))


if __name__ == '__main__':
    main()
