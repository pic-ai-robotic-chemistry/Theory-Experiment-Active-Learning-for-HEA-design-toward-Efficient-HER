"""
Figure S2: 成分空间探索行为的定量验证（GA vs GLOSS）
=====================================================

四个 panel：
  a  五维成分分布：每个推荐配比画成一条平行坐标折线（Au, Cu, Pd, Pt, Ir）
  b  新颖性距离：每轮推荐点到「该路线此前已测试配比」的最小欧氏距离，箱线图
  c  批内两两距离：每轮 40 个推荐点两两欧氏距离的分布，箱线图
  d  成分空间覆盖曲线：横轴邻域半径 r，纵轴可行成分空间中落在任一已测试配比
     r 邻域内的比例；按累计实验批次（1 到 4 批）分别画

数据：data/recommend_perf_highway_nn-{theo-gen|theo-tra}_{1..4}.csv（复制自 heat_draw/data/）
  theo-gen = TEA & GA，theo-tra = TEA & GLOSS。
  文件编号 k 是第 k-1 轮模型给出的推荐，也是第 k 批实际测试的配比
  （已与实验记录逐行核对，40/40 一致）。

可行成分空间：五元素之和 = 1，每个元素在 [0.05, 0.35] 内。
  用 Dirichlet(1) 在单纯形上均匀采样后按约束筛选，得到均匀样本。

输出：figure_S2.pdf / .svg / .png，以及每个 panel 的 source data csv。
依赖：numpy, pandas, scipy, matplotlib
用法：python draw_figure_S2.py
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, cdist
from scipy.stats import mannwhitneyu
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')                       # 本目录自带的 8 个推荐 csv
if not os.path.isdir(DATA_DIR):
    DATA_DIR = os.path.join(HERE, '..', 'data')               # 兜底：heat_draw/data
OUT_STEM = os.path.join(HERE, 'figure_S2')
SRC_DIR = os.path.join(HERE, 'source_data')
os.makedirs(SRC_DIR, exist_ok=True)

ELEMENTS = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']
LO, HI = 0.05, 0.35
N_BATCH = 4
N_FEASIBLE = 20000
SEED = 42
RADII = np.linspace(0, 0.30, 61)

STRATEGIES = {
    'GA':    {'key': 'theo-gen', 'label': 'TEA & GA',    'color': '#2a78d6'},
    'GLOSS': {'key': 'theo-tra', 'label': 'TEA & GLOSS', 'color': '#eb6834'},
}
# panel d 的累计批次用同一色相由浅到深
RAMP = {
    'GA':    ['#9ec5f4', '#6da7ec', '#3987e5', '#184f95'],
    'GLOSS': ['#f7c0aa', '#f29a78', '#ee7d50', '#b8461e'],
}

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7,
    'axes.labelsize': 7,
    'axes.titlesize': 7,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'legend.frameon': False,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'mathtext.fontset': 'dejavusans',
})
MM = 1 / 25.4


# ------------------------------------------------------------------ data
def load_batches(key):
    """返回 4 个 (40, 5) 成分矩阵，按批次顺序。"""
    batches = []
    for k in range(1, N_BATCH + 1):
        df = pd.read_csv(os.path.join(DATA_DIR, f'recommend_perf_highway_nn-{key}_{k}.csv'))
        for el in ELEMENTS:
            if df[el].dtype == object:
                df[el] = df[el].str.strip('ml').astype(float)
        X = df[ELEMENTS].values.astype(float)
        batches.append(X / X.sum(axis=1, keepdims=True))
    return batches


def sample_feasible(n, seed):
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n:
        b = rng.dirichlet(np.ones(5), size=n * 4)
        out.extend(b[np.all((b >= LO) & (b <= HI), axis=1)].tolist())
    return np.array(out[:n])


data = {s: load_batches(cfg['key']) for s, cfg in STRATEGIES.items()}
feasible = sample_feasible(N_FEASIBLE, SEED)

# panel b: novelty distance（第 k 批推荐相对于前 k-1 批已测试配比）
novelty = {s: [] for s in STRATEGIES}          # index 0 -> 第 2 批
for s in STRATEGIES:
    for k in range(1, N_BATCH):
        prior = np.vstack(data[s][:k])
        novelty[s].append(cdist(data[s][k], prior).min(axis=1))

# panel c: within-batch pairwise distance
pairwise = {s: [pdist(X) for X in data[s]] for s in STRATEGIES}

# panel d: coverage curve
coverage = {s: [] for s in STRATEGIES}
for s in STRATEGIES:
    for k in range(1, N_BATCH + 1):
        tested = np.vstack(data[s][:k])
        dmin = cdist(feasible, tested).min(axis=1)
        coverage[s].append(np.array([(dmin <= r).mean() for r in RADII]))

# ------------------------------------------------------------------ source data
rows = []
for s in STRATEGIES:
    for k, X in enumerate(data[s], 1):
        for i, x in enumerate(X, 1):
            rows.append([STRATEGIES[s]['label'], k, i, *np.round(x, 4)])
pd.DataFrame(rows, columns=['strategy', 'batch', 'point', *ELEMENTS]).to_csv(
    os.path.join(SRC_DIR, 'S2a_compositions.csv'), index=False)

rows = []
for s in STRATEGIES:
    for j, v in enumerate(novelty[s]):
        rows += [[STRATEGIES[s]['label'], j + 2, i + 1, round(d, 5)] for i, d in enumerate(v)]
pd.DataFrame(rows, columns=['strategy', 'batch', 'point', 'min_distance_to_prior']).to_csv(
    os.path.join(SRC_DIR, 'S2b_novelty_distance.csv'), index=False)

rows = []
for s in STRATEGIES:
    for k, v in enumerate(pairwise[s], 1):
        rows += [[STRATEGIES[s]['label'], k, round(d, 5)] for d in v]
pd.DataFrame(rows, columns=['strategy', 'batch', 'pairwise_distance']).to_csv(
    os.path.join(SRC_DIR, 'S2c_pairwise_distance.csv'), index=False)

cov = pd.DataFrame({'radius': RADII})
for s in STRATEGIES:
    for k in range(N_BATCH):
        cov[f'{STRATEGIES[s]["label"]}_batches{k + 1}'] = np.round(coverage[s][k], 5)
cov.to_csv(os.path.join(SRC_DIR, 'S2d_coverage_curve.csv'), index=False)

# ------------------------------------------------------------------ summary printout
print('panel b  novelty distance (median) per batch:')
for j in range(N_BATCH - 1):
    ga, gl = novelty['GA'][j], novelty['GLOSS'][j]
    p = mannwhitneyu(gl, ga, alternative='greater').pvalue
    print(f'  batch {j + 2}: GA {np.median(ga):.4f}  GLOSS {np.median(gl):.4f}  '
          f'Mann-Whitney one-sided p = {p:.2e}')
print('panel c  pairwise distance (mean) per batch:')
for k in range(N_BATCH):
    print(f'  batch {k + 1}: GA {pairwise["GA"][k].mean():.4f}  GLOSS {pairwise["GLOSS"][k].mean():.4f}')
print('panel d  coverage at r = 0.10 after 4 batches:')
i10 = np.argmin(np.abs(RADII - 0.10))
for s in STRATEGIES:
    print(f'  {STRATEGIES[s]["label"]}: {coverage[s][-1][i10]:.3f}')

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(180 * MM, 150 * MM))
gs = fig.add_gridspec(2, 2, left=0.09, right=0.98, top=0.93, bottom=0.08,
                      hspace=0.45, wspace=0.28)
gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.12)
ax_a = [fig.add_subplot(gs_a[0, i]) for i in range(2)]
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])


PANEL_LABELS = []


def panel_label(ax, letter, dx=0.055):
    """字母放在坐标轴左上角外侧，按 figure 坐标定位，避免被裁切。"""
    PANEL_LABELS.append((ax, letter, dx))


# --- a: parallel coordinates ---
xs = np.arange(5)
for ax, s in zip(ax_a, STRATEGIES):
    allX = np.vstack(data[s])
    for x in allX:
        ax.plot(xs, x, color=STRATEGIES[s]['color'], lw=0.5, alpha=0.25, solid_capstyle='round')
    ax.axhline(LO, color='#9a9a9a', lw=0.5, ls=(0, (2, 2)))
    ax.axhline(HI, color='#9a9a9a', lw=0.5, ls=(0, (2, 2)))
    ax.set_xticks(xs)
    ax.set_xticklabels(ELEMENTS)
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(0.0, 0.40)
    ax.set_title(f'{STRATEGIES[s]["label"]}  (n = {len(allX)})', pad=3)
    ax.tick_params(axis='x', length=0)
ax_a[0].set_ylabel('Atomic fraction')
ax_a[1].set_yticklabels([])
ax_a[1].tick_params(axis='y', length=0)
ax_a[1].spines['left'].set_visible(False)
panel_label(ax_a[0], 'a')

# --- b, c: paired box plots ---
def paired_box(ax, series, batch_ids, ylabel, show_points):
    width = 0.32
    pos = {'GA': -0.19, 'GLOSS': 0.19}
    for s in STRATEGIES:
        vals = series[s]
        positions = [i + pos[s] for i in range(len(vals))]
        bp = ax.boxplot(vals, positions=positions, widths=width, patch_artist=True,
                        showfliers=not show_points, whis=(5, 95),
                        medianprops=dict(color='white', lw=1.0),
                        boxprops=dict(facecolor=STRATEGIES[s]['color'], edgecolor='none', alpha=0.85),
                        whiskerprops=dict(color=STRATEGIES[s]['color'], lw=0.7),
                        capprops=dict(color=STRATEGIES[s]['color'], lw=0.7),
                        flierprops=dict(marker='o', markersize=1.2, markerfacecolor=STRATEGIES[s]['color'],
                                        markeredgecolor='none', alpha=0.5))
        if show_points:
            rng = np.random.RandomState(0)
            for p, v in zip(positions, vals):
                ax.scatter(p + rng.uniform(-0.09, 0.09, len(v)), v, s=4, color='white',
                           edgecolor=STRATEGIES[s]['color'], linewidths=0.4, zorder=3, alpha=0.9)
    ax.set_xticks(range(len(batch_ids)))
    ax.set_xticklabels([f'Batch {b}' for b in batch_ids])
    ax.set_ylabel(ylabel)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(batch_ids) - 0.4)


paired_box(ax_b, novelty, [2, 3, 4],
           'Min. distance to previously\ntested compositions', show_points=True)
ax_b.set_ylim(0, None)
# 单侧 Mann-Whitney：GLOSS > GA
ytop = ax_b.get_ylim()[1]
for j in range(N_BATCH - 1):
    p = mannwhitneyu(novelty['GLOSS'][j], novelty['GA'][j], alternative='greater').pvalue
    txt = f'P = {p:.1e}' if p >= 1e-4 else f'P < 10$^{{{int(np.floor(np.log10(p)))}}}$'
    ax_b.text(j, ytop * 0.98, txt, ha='center', va='top', fontsize=6, color='#52514e')
ax_b.set_ylim(0, ytop * 1.02)
panel_label(ax_b, 'b')

paired_box(ax_c, pairwise, [1, 2, 3, 4], 'Within-batch pairwise\ncompositional distance', show_points=False)
for k in range(N_BATCH):
    for s in STRATEGIES:
        ax_c.scatter(k + (-0.19 if s == 'GA' else 0.19), pairwise[s][k].mean(), marker='D', s=7,
                     color='white', edgecolor='black', linewidths=0.5, zorder=4)
ax_c.set_ylim(0, None)
panel_label(ax_c, 'c')

# --- d: coverage curves ---
for s in STRATEGIES:
    for k in range(N_BATCH):
        ax_d.plot(RADII, coverage[s][k], color=RAMP[s][k], lw=1.6 if k == N_BATCH - 1 else 0.9,
                  solid_capstyle='round')
ax_d.set_xlabel('Neighbourhood radius $r$ (Euclidean, atomic fraction)')
ax_d.set_ylabel('Fraction of feasible\ncomposition space covered')
ax_d.set_xlim(0, RADII[-1])
ax_d.set_ylim(0, 1.0)
ax_d.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
# 两列图例：每列首行是策略名（无线条），其下四行是累计测试样品数
handles = []
for s_ in STRATEGIES:
    handles.append(Line2D([], [], color='none', label=STRATEGIES[s_]['label']))
    for k in range(N_BATCH):
        handles.append(Line2D([], [], color=RAMP[s_][k], lw=1.6 if k == N_BATCH - 1 else 0.9,
                              label=f'{40 * (k + 1)}'))
leg = ax_d.legend(handles=handles, loc='lower right', ncol=2, columnspacing=1.2,
                  title='Cumulative budget\n(compositions tested)', title_fontsize=6.5,
                  handlelength=1.6, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.3)
leg._legend_box.align = 'left'
panel_label(ax_d, 'd')

# --- b, c 的策略图例：放在坐标轴上方右侧，不压数据 ---
strat_handles = [Patch(facecolor=cfg['color'], label=cfg['label']) for cfg in STRATEGIES.values()]
ax_b.legend(handles=strat_handles, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2,
            handlelength=1.0, borderaxespad=0.0, columnspacing=1.0)
ax_c.legend(handles=strat_handles + [Line2D([], [], marker='D', ls='none', markersize=2.6,
                                            markerfacecolor='white', markeredgecolor='black',
                                            markeredgewidth=0.5, label='Mean')],
            loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=3,
            handlelength=1.0, borderaxespad=0.0, columnspacing=1.0)

# --- 面板字母 ---
for ax, letter, dx in PANEL_LABELS:
    bb = ax.get_position()
    fig.text(bb.x0 - dx, bb.y1 + 0.012, letter, fontsize=9, fontweight='bold', va='bottom', ha='left')

for ext in ('pdf', 'svg'):
    fig.savefig(f'{OUT_STEM}.{ext}')
fig.savefig(f'{OUT_STEM}.png', dpi=400)
print(f'\nSaved {OUT_STEM}.pdf / .svg / .png and source_data/')
