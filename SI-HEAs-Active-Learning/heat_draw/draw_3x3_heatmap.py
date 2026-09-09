"""
3×4 热力图绘制脚本
=================

绘制 HER 催化剂设计中三种迭代策略 × 四轮迭代的 UMAP 性能景观热力图。

行（3 种策略）：
  - Pure Exp + Genetic    : 纯实验迭代 + 遗传算法推荐
  - Theo-Exp + Genetic    : 理论-实验迭代 + 遗传算法推荐
  - Theo-Exp + GLOSS      : 理论-实验迭代 + GLOSS 综合采样推荐

列（4 轮迭代）：
  - Iter 0 : 初始模型（pure 为实验模型，其余为理论 DFT 模型）
  - Iter 1 : 第 1 轮实验后更新的模型
  - Iter 2 : 第 2 轮实验后更新的模型
  - Iter 3 : 第 3 轮实验后更新的模型

每个子图叠加了该轮模型产出的推荐配比点。
若某个子图的数据文件不存在，该子图留空。

运行时会自动对 recommend 文件中的预测性能进行反归一化，
生成 *_anti_normalized.csv 文件。

依赖环境：
  pip install numpy pandas matplotlib joblib scikit-learn umap-learn

用法：
  python draw_3x3_heatmap.py
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from matplotlib import pyplot as plt

# =====================================================================
#                        可调参数区（修改这里即可）
# =====================================================================

# --- 数据目录 ---
DATA_DIR = 'data'  # 数据文件所在目录，相对于本脚本的路径

# --- 输出设置 ---
OUTPUT_PATH = 'heatmap_3x4.png'  # 输出图片路径
OUTPUT_DPI = 300                  # 输出分辨率

# --- 图像尺寸 ---
FIG_WIDTH = 16    # 整张图宽度（英寸）
FIG_HEIGHT = 12   # 整张图高度（英寸）

# --- 迭代列数 ---
NUM_ITERS = 4     # 列数（迭代轮次：0, 1, 2, 3）

# --- 实验热力图配色 ---
EXP_CMAP = 'Spectral'   # 实验热力图配色方案，可选：'Spectral', 'viridis_r', 'RdYlBu', 'coolwarm' 等
EXP_VMIN = 10            # 实验热力图 colorbar 最小值（mV）
EXP_VMAX = 100           # 实验热力图 colorbar 最大值（mV）
EXP_LEVELS = 100         # 等高面细分层数，越大越平滑

# --- 理论热力图配色 ---
THEO_CMAP = 'Blues'      # 理论热力图配色方案，可选：'Blues', 'GnBu', 'YlGnBu', 'viridis' 等
THEO_LEVELS = 100        # 等高面细分层数

# --- 推荐点样式 ---
SCATTER_SIZE = 60         # 推荐点散点大小
SCATTER_ALPHA = 0.85      # 推荐点透明度
SCATTER_LINEWIDTH = 0.6   # 推荐点边线宽度
SCATTER_COLOR = 'white'   # 推荐点填充色
SCATTER_EDGE = 'black'    # 推荐点边线色

# 非 GLOSS（pure / theo-gen）的推荐点形状
DEFAULT_MARKER = 'o'      # 圆形。可选：'o', 's', 'D', '^', 'v', 'p', '*', 'X', 'P' 等

# GLOSS（theo-tra）三种推荐策略的形状和图例文字
# marker 参考：https://matplotlib.org/stable/api/markers_api.html
GLOSS_MARKERS = {
    'global':  {'marker': 's',  'label': 'Global Optima'},    # 正方形
    'local':   {'marker': '^',  'label': 'Local Optima'},     # 三角形
    'strange': {'marker': 'P',  'label': 'Exploration'},      # 粗+号
}

# --- 三行配置 ---
# 每行对应一条迭代策略路径
# key  : 数据文件名中的项目标识符
# label: 左侧 y 轴显示的行标签
ROWS = [
    {'key': 'pure',     'label': 'Pure Exp + Genetic'},
    {'key': 'theo-gen', 'label': 'Theo-Exp + Genetic'},
    {'key': 'theo-tra', 'label': 'Theo-Exp + GLOSS'},
]

# --- 字体设置 ---
FONT_FAMILY = 'Calibri'   # 主字体（若系统不存在会 fallback 到 DejaVu Sans）
TITLE_SIZE = 12            # 列标题字体大小
LABEL_SIZE = 13            # 行标签字体大小
CBAR_LABEL_SIZE = 12       # colorbar 标签字体大小
LEGEND_SIZE = 10           # legend 字体大小

# =====================================================================
#                  反归一化逻辑（处理 recommend 预测性能）
# =====================================================================

def load_normalize_params(key, model_idx):
    """
    加载归一化参数文件 normalize-{key}-{model_idx}.json。

    返回：
      dict {'max': float, 'min': float} 或 None（文件不存在时）
    """
    fp = os.path.join(DATA_DIR, f'normalize-{key}-{model_idx}.json')
    if os.path.exists(fp):
        with open(fp) as f:
            return json.load(f)
    return None


def anti_normalize_performance(key, model_idx, y_raw):
    """
    将 recommend 文件中的「预测性能」列反归一化为真实物理量。

    反归一化规则（与原始代码 DataModelUtils.anti_normalize 一致）：

    1. pure idx=0:
       - 模型直接输出归一化值，遗传算法存储 raw * 1
       - 没有 normalize 文件 → 乘 100 近似还原为 mV
    2. theo-gen idx=0:
       - 理论模型输出 ΔG，遗传算法存储 raw * 1
       - 没有 normalize 文件 → 直接返回（已是 ΔG 量纲）
    3. theo-tra idx=0:
       - 理论模型输出归一化后的 ΔG，traversal 存储 raw
       - 有 normalize 文件 → y * (max - min) + min 还原
    4. 所有策略 idx > 0（实验模型）:
       - pure/theo-gen: 遗传算法存储 predict_performance * 100
         → 需先 /100 得到归一化值，再 y*(max-min)+min
       - theo-tra: traversal 存储模型原始输出（归一化值）
         → 直接 y*(max-min)+min

    参数：
      key       : str   — 'pure', 'theo-gen', 'theo-tra'
      model_idx : int   — 产出推荐的模型迭代轮次（0, 1, 2, 3）
      y_raw     : array — recommend 文件中的「预测性能」列

    返回：
      y_real    : array — 反归一化后的性能值
      unit      : str   — 性能单位（'ΔG (eV)' 或 'η (mV)'）
    """
    is_theo = (model_idx == 0 and key != 'pure')
    nml = load_normalize_params(key, model_idx)

    if model_idx == 0:
        if key == 'pure':
            # pure idx=0: 无 normalize 文件，粗略 *100 → mV
            return y_raw * 100, 'η (mV)'
        elif key == 'theo-gen':
            # theo-gen idx=0: 无 normalize 文件，raw 即 ΔG
            return y_raw, 'ΔG (eV)'
        elif key == 'theo-tra' and nml:
            # theo-tra idx=0: 有 normalize 文件，还原 ΔG
            y_real = y_raw * (nml['max'] - nml['min']) + nml['min']
            return y_real, 'ΔG (eV)'
        else:
            return y_raw, 'ΔG (eV)'
    else:
        # idx > 0: 实验模型
        if nml is None:
            return y_raw, 'η (mV)'
        if key in ['pure', 'theo-gen']:
            # 遗传算法存储的是 raw * 100，需先 /100 再反归一化
            y_norm = y_raw / 100.0
        else:
            # theo-tra (traversal): 存储模型原始输出
            y_norm = y_raw
        y_real = y_norm * (nml['max'] - nml['min']) + nml['min']
        return y_real, 'η (mV)'


def process_anti_normalize():
    """
    遍历 data/ 下所有 recommend CSV，执行反归一化，
    生成同名 + _anti_normalized.csv 后缀的文件。
    """
    elements = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']

    for row_info in ROWS:
        key = row_info['key']
        for model_idx in range(NUM_ITERS):
            rec_idx = model_idx + 1
            rec_fp = os.path.join(DATA_DIR,
                                  f'recommend_perf_highway_nn-{key}_{rec_idx}.csv')
            if not os.path.exists(rec_fp):
                continue

            df = pd.read_csv(rec_fp)

            # 解析配比（去掉 'ml' 后缀）
            for el in elements:
                if isinstance(df[el].iloc[0], str):
                    df[el] = df[el].map(lambda x: float(x.strip('ml')))

            # 反归一化预测性能
            raw_perf = df['预测性能'].values
            real_perf, unit = anti_normalize_performance(key, model_idx, raw_perf)

            # 构造输出 DataFrame
            out_df = df.copy()
            # 将配比统一为数值（去掉可能残留的 ml 后缀）
            for el in elements:
                out_df[el] = out_df[el].round(4)
            out_df['预测性能(反归一化)'] = np.round(real_perf, 4)
            out_df['单位'] = unit

            # 保存
            out_fp = rec_fp.replace('.csv', '_anti_normalized.csv')
            out_df.to_csv(out_fp, index=False, encoding='utf-8-sig')
            print(f"  [{key} Iter {model_idx}] "
                  f"perf range [{real_perf.min():.2f}, {real_perf.max():.2f}] {unit} "
                  f"-> {os.path.basename(out_fp)}")


# =====================================================================
#                        绘图逻辑
# =====================================================================

# --- 全局 matplotlib 样式 ---
plt.style.use('default')
plt.rcParams['font.family'] = [FONT_FAMILY]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['figure.dpi'] = OUTPUT_DPI
plt.rcParams['savefig.dpi'] = OUTPUT_DPI
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['savefig.pad_inches'] = 0.1
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = TITLE_SIZE
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = LEGEND_SIZE


def check_data_exists(key, idx):
    """检查指定子图所需的三个热力图数据文件是否存在。"""
    files = [
        f'{DATA_DIR}/heat_data-{key}-{idx}.npz',
        f'{DATA_DIR}/heat_scaler-{key}-{idx}.pkl',
        f'{DATA_DIR}/heat_umap-{key}-{idx}.pkl',
    ]
    return all(os.path.exists(f) for f in files)


def load_recommend_points(key, idx):
    """
    加载推荐配比数据。

    参数：
      key : str  — 项目标识符（'pure', 'theo-gen', 'theo-tra'）
      idx : int  — 当前迭代轮次（0, 1, 2, 3）

    返回：
      ratios : ndarray, shape (N, 5) — N 个推荐配比（Au, Cu, Pd, Pt, Ir）
      labels : ndarray or None      — GLOSS 策略标签（仅 theo-tra 有）

    注意：第 idx 轮模型的推荐存储在 recommend_*_{idx+1}.csv 中，
    因为推荐是「从第 idx 轮模型产出，给第 idx+1 轮实验用」。
    若文件不存在返回 None, None。
    """
    fp = f'{DATA_DIR}/recommend_perf_highway_nn-{key}_{idx + 1}.csv'
    if not os.path.exists(fp):
        return None, None
    df = pd.read_csv(fp)
    elements = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']
    # 处理带 'ml' 后缀的数值（如 '0.35ml' → 0.35）
    for el in elements:
        if isinstance(df[el].iloc[0], str):
            df[el] = df[el].map(lambda x: float(x.strip('ml')))
    labels = df['label'].values if 'label' in df.columns else None
    return df[elements].values, labels


def draw_heatmap_on_ax(ax, key, idx):
    """
    在指定的 matplotlib Axes 上绘制热力图 + 推荐散点。

    参数：
      ax  : matplotlib.axes.Axes — 目标子图
      key : str  — 项目标识符
      idx : int  — 迭代轮次

    返回：
      im      : QuadContourSet — tricontourf 返回的对象（用于创建 colorbar）
      is_theo : bool           — 是否为理论模型（决定 colorbar 类型）

    绘图流程：
      1. 加载预计算的 UMAP 热力图数据（x, y 坐标 + z 预测值）
      2. 加载对应的 MinMaxScaler 和 UMAP 模型（用于 transform 推荐点）
      3. tricontourf 绘制等高面填充图
      4. 加载推荐点，transform 到同一 UMAP 空间后叠加散点
    """
    # --- 1. 加载热力图数据 ---
    # heat_data-{key}-{idx}.npz 包含：
    #   x, y : UMAP 降维后的 2D 坐标
    #   z    : 模型在对应 mesh 点上的预测值
    xyz = np.load(f'{DATA_DIR}/heat_data-{key}-{idx}.npz')
    scaler = joblib.load(f'{DATA_DIR}/heat_scaler-{key}-{idx}.pkl')
    # UMAP 模型可能因版本不兼容无法加载，此时仅跳过推荐点 transform
    try:
        umap_model = joblib.load(f'{DATA_DIR}/heat_umap-{key}-{idx}.pkl')
    except Exception as e:
        print(f"  Warning: cannot load UMAP for {key}-{idx} ({e.__class__.__name__}), "
              f"recommend points will be skipped.")
        umap_model = None
    x, y, z = xyz['x'], xyz['y'], xyz['z']

    # --- 2. 判断是否为理论模型 ---
    # 理论模型条件：idx==0 且非 pure 策略
    # 理论模型的 z 存储的是 ln(ΔG)，需要 exp 还原
    is_theo = (idx == 0 and key != 'pure')
    if is_theo:
        z = np.exp(z)

    # --- 3. 绘制等高面填充图 ---
    if is_theo:
        # 理论热力图：使用 THEO_CMAP 配色，不设 vmin/vmax（自适应范围）
        im = ax.tricontourf(x, y, z, levels=THEO_LEVELS, cmap=THEO_CMAP)
    else:
        # 实验热力图：使用 EXP_CMAP 配色，固定 vmin/vmax
        im = ax.tricontourf(x, y, z, levels=EXP_LEVELS, cmap=EXP_CMAP,
                            vmin=EXP_VMIN, vmax=EXP_VMAX)

    # --- 4. 加载推荐点并叠加散点 ---
    rec_ratios, labels = load_recommend_points(key, idx)
    if rec_ratios is not None and umap_model is not None:
        # 将 5D 配比 → MinMaxScaler 归一化 → UMAP transform 到 2D
        rec_2d = umap_model.transform(scaler.transform(rec_ratios))

        if key == 'theo-tra' and labels is not None:
            # GLOSS 策略：按 global/local/strange 使用不同 marker
            labels_arr = np.array(labels)
            for label_name, style in GLOSS_MARKERS.items():
                mask = labels_arr == label_name
                if np.any(mask):
                    ax.scatter(rec_2d[mask, 0], rec_2d[mask, 1],
                               s=SCATTER_SIZE, marker=style['marker'],
                               color=SCATTER_COLOR, edgecolors=SCATTER_EDGE,
                               linewidths=SCATTER_LINEWIDTH, alpha=SCATTER_ALPHA,
                               zorder=5, label=style['label'])
        else:
            # 非 GLOSS（pure / theo-gen）：统一圆形 marker
            ax.scatter(rec_2d[:, 0], rec_2d[:, 1],
                       s=SCATTER_SIZE, marker=DEFAULT_MARKER,
                       color=SCATTER_COLOR, edgecolors=SCATTER_EDGE,
                       linewidths=SCATTER_LINEWIDTH, alpha=SCATTER_ALPHA,
                       zorder=5)

    # 隐藏刻度（UMAP 坐标无物理意义）
    ax.set_xticks([])
    ax.set_yticks([])

    return im, is_theo


def main():
    """主绘图函数：创建 3×4 子图，逐格绘制热力图，添加 colorbar 和 legend。"""

    # --- Step 1: 反归一化 recommend 文件 ---
    print("=== 反归一化 recommend 预测性能 ===")
    process_anti_normalize()
    print()

    # --- Step 2: 绘制 3×4 热力图 ---
    print("=== 绘制热力图 ===")
    fig, axes = plt.subplots(len(ROWS), NUM_ITERS,
                             figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=OUTPUT_DPI)

    theo_im = None   # 保存一个理论热力图对象，用于创建理论 colorbar
    exp_im = None    # 保存一个实验热力图对象，用于创建实验 colorbar

    # --- 逐行逐列绘制 ---
    for row_idx, row_info in enumerate(ROWS):
        key = row_info['key']
        for col_idx in range(NUM_ITERS):
            ax = axes[row_idx][col_idx]

            # 检查数据文件是否存在（如 pure 没有 idx=3）
            if not check_data_exists(key, col_idx):
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes,
                        ha='center', va='center', fontsize=16, color='gray')
                ax.set_facecolor('#f5f5f5')
                # 仍然需要设置列标题和行标签
            else:
                im, is_theo = draw_heatmap_on_ax(ax, key, col_idx)
                if is_theo:
                    theo_im = im
                else:
                    exp_im = im

            # --- 列标题（仅第一行显示）---
            if row_idx == 0:
                ax.set_title(f'Iter {col_idx}\n(Exp Model)', fontsize=TITLE_SIZE)

            # 理论列特殊标注（覆盖上面的标题）
            is_theo_cell = (col_idx == 0 and key != 'pure')
            if is_theo_cell:
                ax.set_title(f'Iter 0\n(Theo Model)', fontsize=TITLE_SIZE)

        # --- 行标签（左侧 y 轴）---
        axes[row_idx][0].set_ylabel(row_info['label'], fontsize=LABEL_SIZE,
                                     fontweight='bold')

    # --- 所有子图设为等比例，保证正方形 ---
    for row in axes:
        for ax in row:
            ax.set_aspect('equal')

    # --- 实验 colorbar（右侧，覆盖全图高度）---
    if exp_im is not None:
        cbar_ax = fig.add_axes((0.92, 0.11, 0.012, 0.77))
        cbar = fig.colorbar(exp_im, cax=cbar_ax)
        cbar.set_label(r'Predicted $\eta$ / mV', fontsize=CBAR_LABEL_SIZE)

    # --- 理论 colorbar（左下角，仅覆盖理论行高度）---
    if theo_im is not None:
        cbar_ax2 = fig.add_axes((0.02, 0.11, 0.012, 0.25))
        cbar2 = fig.colorbar(theo_im, cax=cbar_ax2)
        cbar2.set_label(r'Predicted $\Delta G$ / eV', fontsize=10)
        cbar2.ax.yaxis.set_ticks_position('left')
        cbar2.ax.yaxis.set_label_position('left')

    # --- GLOSS legend（图外底部居中）---
    # 从最后一行最后一列获取 GLOSS 的 legend handles
    gloss_row_idx = next((i for i, r in enumerate(ROWS) if r['key'] == 'theo-tra'), None)
    if gloss_row_idx is not None:
        # 从该行最后一个有数据的子图取 handles
        for ci in range(NUM_ITERS - 1, -1, -1):
            handles, labels = axes[gloss_row_idx][ci].get_legend_handles_labels()
            if handles:
                break
        if handles:
            fig.legend(handles, labels, loc='lower center', ncol=3,
                       fontsize=LEGEND_SIZE, frameon=True, framealpha=0.8,
                       edgecolor='0.7', markerscale=1.5,
                       bbox_to_anchor=(0.5, -0.02))

    # --- 布局与保存 ---
    plt.subplots_adjust(wspace=0.08, hspace=0.15, left=0.08, right=0.90, bottom=0.05)
    plt.savefig(OUTPUT_PATH, dpi=OUTPUT_DPI, bbox_inches='tight')
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
