"""
推荐点分散度计算（GA vs GLOSS）
================================

读取 data/ 下 8 个推荐配比 csv，在五维成分空间 (Au, Cu, Pd, Pt, Ir) 中计算
每轮推荐点的分散度指标，输出 results.csv 并在终端打印。

指标（均为欧氏距离，成分先归一化到总和 = 1）：
  pairwise : pairwise dispersion，40 个点两两距离的平均值（主指标）
  nn       : 每个点到最近邻点的距离，取平均（检测扎堆）
  centroid : 每个点到质心的距离，取平均
  uniq     : 四舍五入到 0.001 后不重复的配比个数

依赖：numpy, pandas, scipy
用法：python compute_dispersion.py
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
OUT_FP = os.path.join(HERE, 'results.csv')

ELEMENTS = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']
STRATEGIES = [('theo-gen', 'GA'), ('theo-tra', 'GLOSS')]
GLOSS_LABELS = ['global', 'local', 'strange']


def load(key, rec_idx):
    """读取 recommend_perf_highway_nn-{key}_{rec_idx}.csv，返回归一化成分矩阵和 label。"""
    fp = os.path.join(DATA_DIR, f'recommend_perf_highway_nn-{key}_{rec_idx}.csv')
    df = pd.read_csv(fp)
    for el in ELEMENTS:
        if df[el].dtype == object:                      # 原始文件带 'ml' 后缀
            df[el] = df[el].str.strip('ml').astype(float)
    X = df[ELEMENTS].values.astype(float)
    X = X / X.sum(axis=1, keepdims=True)                # 总和归一化到 1
    labels = df['label'].values if 'label' in df.columns else None
    return X, labels


def metrics(X):
    n = len(X)
    if n < 2:
        return dict(n=n, uniq=n, pairwise=np.nan, nn=np.nan, centroid=np.nan)
    d = pdist(X)                                        # 两两距离，长度 n(n-1)/2
    M = squareform(d)
    np.fill_diagonal(M, np.inf)
    return dict(
        n=n,
        uniq=len(np.unique(np.round(X, 3), axis=0)),
        pairwise=d.mean(),
        nn=M.min(axis=1).mean(),
        centroid=np.linalg.norm(X - X.mean(axis=0), axis=1).mean(),
    )


def main():
    rows = []
    for key, name in STRATEGIES:
        for rec_idx in range(1, 5):
            X, labels = load(key, rec_idx)
            model_iter = rec_idx - 1                    # 第 idx 轮模型的推荐存在 idx+1 文件中
            m = metrics(X)
            m.update(strategy=name, model_iter=model_iter, subset='all')
            rows.append(m)
            if labels is not None:
                for lab in GLOSS_LABELS:
                    m = metrics(X[labels == lab])
                    m.update(strategy=name, model_iter=model_iter, subset=lab)
                    rows.append(m)

    cols = ['strategy', 'model_iter', 'subset', 'n', 'uniq', 'pairwise', 'nn', 'centroid']
    df = pd.DataFrame(rows)[cols]
    df.to_csv(OUT_FP, index=False, float_format='%.4f')
    pd.set_option('display.width', 200)
    print(df.round(4).to_string(index=False))
    print(f'\nSaved {OUT_FP}')


if __name__ == '__main__':
    main()
