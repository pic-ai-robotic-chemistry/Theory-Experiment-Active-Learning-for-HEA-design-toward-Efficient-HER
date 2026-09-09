# HER 催化剂设计 — 3×4 UMAP 热力图绘制工具

## 项目背景

本工具用于绘制 **HER (析氢反应) 五元合金催化剂 (Au-Cu-Pd-Pt-Ir)** 机器学习辅助设计过程中的性能景观对比图。

图表为 3×4 结构：
- **3 行** = 3 种迭代策略
- **4 列** = 4 轮迭代（Iter 0 / 1 / 2 / 3）

每个子图展示：
- **热力图底图**：模型在 5D 合金成分空间的预测性能，经 UMAP 降维到 2D 后用 `tricontourf` 绘制
- **推荐散点**：该轮模型产出的推荐配比，叠加在热力图上

若某个子图的数据文件不存在（如 pure 无 Iter 3），该子图显示 N/A。

### 三种迭代策略

| 行 | 策略 | 说明 |
|----|------|------|
| 第 1 行 | **Pure Exp + Genetic** | 无理论数据，纯实验迭代 + 遗传算法推荐 |
| 第 2 行 | **Theo-Exp + Genetic** | Iter 0 用 DFT 理论数据训练，后续迁移学习 + 遗传算法推荐 |
| 第 3 行 | **Theo-Exp + GLOSS** | Iter 0 用 DFT 理论数据训练，后续迁移学习 + GLOSS 综合采样推荐 |

### 理论 vs 实验热力图

- **理论热力图**（第 2、3 行的 Iter 0）：预测吸附自由能 ΔG (eV)，使用蓝色系配色
- **实验热力图**（其余所有子图）：预测过电位 η (mV)，使用 Spectral 配色

### GLOSS 推荐策略

GLOSS (Global-Local-Strange Sampling) 使用三种策略推荐配比：
- **Global Optima** (正方形)：全局最优区域的推荐（20 个）
- **Local Optima** (三角形)：局部极小值区域的推荐（10 个）
- **Exploration** (粗+号)：远离已知数据的陌生区域探索（10 个）

---

## 快速开始

### 1. 环境要求

Python >= 3.8，需要以下包：

```bash
pip install numpy pandas matplotlib joblib scikit-learn umap-learn
```

> **注意**：`heat_umap-*.pkl` 和 `heat_scaler-*.pkl` 是序列化的 UMAP/sklearn 对象，
> 可能对版本敏感。如果遇到反序列化错误，脚本会自动跳过该子图的推荐点（热力图底图仍正常绘制）。
> 推荐匹配版本：scikit-learn ~= 1.5, umap-learn ~= 0.5

### 2. 运行

```bash
cd heat_draw
python draw_3x3_heatmap.py
```

运行后会：
1. **生成反归一化 CSV**：对每个 `recommend_*.csv` 生成同名 `*_anti_normalized.csv`，追加 `预测性能(反归一化)` 和 `单位` 列
2. **输出热力图**：`heatmap_3x4.png`

---

## 自定义参数

所有可调参数集中在 `draw_3x3_heatmap.py` 顶部的 **「可调参数区」** 中，无需修改绘图逻辑即可调整样式。

### 迭代列数

```python
NUM_ITERS = 4     # 列数（改为 3 即回到 3×3 布局）
```

### 配色

```python
EXP_CMAP = 'Spectral'   # 实验热力图。推荐：'Spectral', 'RdYlBu', 'coolwarm', 'viridis_r'
THEO_CMAP = 'Blues'      # 理论热力图。推荐：'Blues', 'GnBu', 'YlGnBu', 'Purples'
```

### Colorbar 范围

```python
EXP_VMIN = 20    # 实验热力图最小值 (mV)
EXP_VMAX = 80    # 实验热力图最大值 (mV)
```

### 推荐点样式

```python
SCATTER_SIZE = 60          # 散点大小
SCATTER_COLOR = 'white'    # 填充色
SCATTER_EDGE = 'black'     # 边线色
DEFAULT_MARKER = 'o'       # 非 GLOSS 推荐点形状
```

### GLOSS 推荐点形状

```python
GLOSS_MARKERS = {
    'global':  {'marker': 's',  'label': 'Global Optima'},
    'local':   {'marker': '^',  'label': 'Local Optima'},
    'strange': {'marker': 'P',  'label': 'Exploration'},
}
```

marker 参考：https://matplotlib.org/stable/api/markers_api.html

### 图像尺寸与输出

```python
FIG_WIDTH = 16       # 图宽（英寸）
FIG_HEIGHT = 12      # 图高（英寸）
OUTPUT_DPI = 300     # 分辨率
OUTPUT_PATH = 'heatmap_3x4.png'  # 输出路径（也可改为 .pdf）
```

### 行配置

如果只想画部分策略，修改 `ROWS` 列表：

```python
# 例：只画 theo-tra
ROWS = [
    {'key': 'theo-tra', 'label': 'Theo-Exp + GLOSS'},
]
```

---

## 文件结构

```
heat_draw/
├── README.md                          # 本文件
├── draw_3x3_heatmap.py                # 绘图脚本（含详细注释 + 反归一化逻辑）
├── heatmap_3x3_data_files.md          # 各子图对应的数据文件清单
├── heatmap_3x4.png                    # 生成的示例图
└── data/                              # 数据文件目录
    ├── heat_data-{key}-{idx}.npz      # 热力图数据（x, y, z 数组）
    ├── heat_scaler-{key}-{idx}.pkl    # MinMaxScaler
    ├── heat_umap-{key}-{idx}.pkl      # UMAP 模型
    ├── normalize-{key}-{idx}.json     # 归一化参数（min, max）
    ├── recommend_perf_highway_nn-{key}_{idx+1}.csv            # 推荐配比（原始）
    └── recommend_perf_highway_nn-{key}_{idx+1}_anti_normalized.csv  # 推荐配比（反归一化，运行后生成）
```

其中 `{key}` 为 `pure` / `theo-gen` / `theo-tra`，`{idx}` 为 `0` / `1` / `2` / `3`。

详细的文件-子图对应关系和反归一化逻辑见 `heatmap_3x3_data_files.md`。
