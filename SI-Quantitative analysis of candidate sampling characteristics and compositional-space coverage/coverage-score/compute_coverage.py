"""
Coverage score：已有实验点覆盖了多少可行设计空间（GA vs GLOSS）
=================================================================

步骤：
  1. 在允许的组成约束内（五元素之和 = 1，每个元素在 [0.05, 0.35]）均匀生成
     M = 100,000 个参考组成 z_k。方法：Dirichlet(1) 在单纯形上均匀采样，
     再按约束筛选，筛选后的样本在可行区内仍是均匀的。随机种子固定为 42。
  2. 对每个参考点，计算它到最近实验样品的距离
         d_k = min_{x_i in D} d(z_k, x_i)
     D 是该路线已测试的配比集合（累计 1 到 4 批，40 / 80 / 120 / 160 个）。
     d 是归一化配比的五维欧氏距离。
  3. 覆盖率
         C(r) = (1/M) * sum_k 1(d_k < r)
     r 从 0 到 0.30，步长 0.0025。
  4. 单一数字：曲线下面积 AUC = ∫_0^{r_max} C(r) dr / r_max，取值 0 到 1，
     梯形积分。另给出 r = 0.05 / 0.10 / 0.15 处的 C(r)，以及 C 达到 0.5 和 0.9 的最小 r。

输出：
  coverage_curves.csv   每种策略、每个累计预算下的 C(r)
  coverage_summary.csv  AUC 和关键点
  coverage_score.pdf / .svg / .png   图：a 相同预算（160）下两条曲线；b AUC 随预算变化
依赖：numpy, pandas, scipy, matplotlib
用法：python compute_coverage.py
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib as mpl
import matplotlib.pyplot as plt

trapz = getattr(np, 'trapezoid', None) or np.trapz     # numpy 2.x 改名为 trapezoid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
ELEMENTS = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']
LO, HI = 0.05, 0.35
N_BATCH = 4
BATCH_SIZE = 40
M_REF = 100_000
SEED = 42
R_MAX = 0.30
RADII = np.round(np.arange(0, R_MAX + 1e-9, 0.0025), 4)
KEY_RADII = [0.05, 0.10, 0.15]

STRATEGIES = {
    'GA':    {'key': 'theo-gen', 'label': 'TEA & GA',    'color': '#2a78d6'},
    'GLOSS': {'key': 'theo-tra', 'label': 'TEA & GLOSS', 'color': '#eb6834'},
}
RAMP = {
    'GA':    ['#9ec5f4', '#6da7ec', '#3987e5', '#184f95'],
    'GLOSS': ['#f7c0aa', '#f29a78', '#ee7d50', '#b8461e'],
}


def load_batches(key):
    out = []
    for k in range(1, N_BATCH + 1):
        df = pd.read_csv(os.path.join(DATA_DIR, f'recommend_perf_highway_nn-{key}_{k}.csv'))
        for el in ELEMENTS:
            if df[el].dtype == object:
                df[el] = df[el].str.strip('ml').astype(float)
        X = df[ELEMENTS].values.astype(float)
        out.append(X / X.sum(axis=1, keepdims=True))
    return out


def sample_feasible(n, seed):
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n:
        b = rng.dirichlet(np.ones(5), size=n * 4)
        out.extend(b[np.all((b >= LO) & (b <= HI), axis=1)].tolist())
    return np.array(out[:n])


def coverage_curve(tested, ref):
    d = cKDTree(tested).query(ref, k=1)[0]
    return np.array([(d < r).mean() for r in RADII])


def first_radius(curve, level):
    idx = np.argmax(curve >= level)
    return RADII[idx] if curve[idx] >= level else np.nan


def main():
    data = {s: load_batches(cfg['key']) for s, cfg in STRATEGIES.items()}
    ref = sample_feasible(M_REF, SEED)
    print(f'reference compositions: {len(ref)} (uniform in feasible space, seed {SEED})')

    curves = {s: [] for s in STRATEGIES}
    rows_curve, rows_sum = [], []
    for s in STRATEGIES:
        for k in range(1, N_BATCH + 1):
            tested = np.vstack(data[s][:k])
            c = coverage_curve(tested, ref)
            curves[s].append(c)
            auc = trapz(c, RADII) / R_MAX
            row = dict(strategy=STRATEGIES[s]['label'], batches=k, n_tested=len(tested), auc=auc)
            for r in KEY_RADII:
                row[f'C_at_r{r:.2f}'] = c[np.argmin(np.abs(RADII - r))]
            row['r_at_C0.5'] = first_radius(c, 0.5)
            row['r_at_C0.9'] = first_radius(c, 0.9)
            rows_sum.append(row)
            for r, v in zip(RADII, c):
                rows_curve.append([STRATEGIES[s]['label'], k, len(tested), r, v])

    pd.DataFrame(rows_curve, columns=['strategy', 'batches', 'n_tested', 'radius', 'coverage']).to_csv(
        os.path.join(HERE, 'coverage_curves.csv'), index=False, float_format='%.5f')
    summary = pd.DataFrame(rows_sum)
    summary.to_csv(os.path.join(HERE, 'coverage_summary.csv'), index=False, float_format='%.4f')
    pd.set_option('display.width', 200)
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    # ---------------------------------------------------------------- figure
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'legend.fontsize': 6.5, 'axes.spines.right': False, 'axes.spines.top': False,
        'axes.linewidth': 0.6, 'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'mathtext.fontset': 'dejavusans',
    })
    MM = 1 / 25.4
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(150 * MM, 60 * MM),
                                   gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.4,
                                                    left=0.09, right=0.98, top=0.9, bottom=0.2))
    # a: matched budget, two curves, shaded gap
    cg, cl = curves['GA'][-1], curves['GLOSS'][-1]
    ax1.fill_between(RADII, cg, cl, where=cl >= cg, color='#eb6834', alpha=0.12, lw=0)
    for s, c in [('GA', cg), ('GLOSS', cl)]:
        ax1.plot(RADII, c, color=STRATEGIES[s]['color'], lw=1.6, solid_capstyle='round',
                 label=f'{STRATEGIES[s]["label"]}  (AUC = {trapz(c, RADII) / R_MAX:.3f})')
    ax1.set_xlim(0, R_MAX)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax1.set_xlabel('Neighbourhood radius $r$ (Euclidean, atomic fraction)')
    ax1.set_ylabel('Coverage $C(r)$\n(fraction of feasible space within $r$)')
    ax1.legend(loc='lower right', title=f'Matched budget: {BATCH_SIZE * N_BATCH} tested compositions',
               title_fontsize=6.5, handlelength=1.6)
    ax1.text(-0.16, 1.04, 'a', transform=ax1.transAxes, fontsize=9, fontweight='bold')

    # b: AUC vs cumulative budget
    budgets = [BATCH_SIZE * k for k in range(1, N_BATCH + 1)]
    for s in STRATEGIES:
        aucs = [trapz(c, RADII) / R_MAX for c in curves[s]]
        ax2.plot(budgets, aucs, color=STRATEGIES[s]['color'], lw=1.4, marker='o', ms=4,
                 mfc='white', mew=1.2, label=STRATEGIES[s]['label'])
        ax2.annotate(f'{aucs[-1]:.3f}', (budgets[-1], aucs[-1]), xytext=(4, 0),
                     textcoords='offset points', va='center', fontsize=6.5, color=STRATEGIES[s]['color'])
    ax2.set_xticks(budgets)
    ax2.set_xlim(25, 185)
    ax2.set_xlabel('Cumulative tested compositions')
    ax2.set_ylabel('Area under coverage curve\n(0 to $r$ = 0.30, normalised)')
    ax2.legend(loc='lower right', handlelength=1.6)
    ax2.text(-0.25, 1.04, 'b', transform=ax2.transAxes, fontsize=9, fontweight='bold')

    for ext in ('pdf', 'svg'):
        fig.savefig(os.path.join(HERE, f'coverage_score.{ext}'))
    fig.savefig(os.path.join(HERE, 'coverage_score.png'), dpi=400)
    print('\nSaved coverage_curves.csv, coverage_summary.csv, coverage_score.pdf/.svg/.png')


if __name__ == '__main__':
    main()
