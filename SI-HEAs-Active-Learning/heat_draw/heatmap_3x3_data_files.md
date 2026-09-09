# 3×4 热力图各子图使用的数据文件清单

所有文件路径相对于 `data/` 目录。

每个子图加载 3 类文件：
- **热力图数据** (`heat_data-*.npz`)：包含 UMAP 降维后的 x, y 坐标和模型预测值 z
- **Scaler + UMAP 模型** (`heat_scaler-*.pkl`, `heat_umap-*.pkl`)：用于将推荐点的 5D 配比 transform 到同一 2D UMAP 空间
- **推荐点** (`recommend_perf_highway_nn-*_*.csv`)：第 idx 轮模型产出的推荐配比（存储在 idx+1 文件中）
- **归一化参数** (`normalize-*-*.json`)：反归一化时使用的 min/max 参数

运行脚本后还会生成：
- **反归一化推荐** (`*_anti_normalized.csv`)：在原始 recommend CSV 基础上追加 `预测性能(反归一化)` 和 `单位` 列

---

## 第一行：Pure Exp + Genetic

| 位置 | 模型类型 | 热力图数据 | Scaler | UMAP 模型 | 推荐点 | 归一化参数 |
|------|----------|-----------|--------|-----------|--------|-----------|
| (0,0) Iter 0 | 实验模型 | `heat_data-pure-0.npz` | `heat_scaler-pure-0.pkl` | `heat_umap-pure-0.pkl` | `recommend_*-pure_1.csv` | 无（×100 近似） |
| (0,1) Iter 1 | 实验模型 | `heat_data-pure-1.npz` | `heat_scaler-pure-1.pkl` | `heat_umap-pure-1.pkl` | `recommend_*-pure_2.csv` | `normalize-pure-1.json` |
| (0,2) Iter 2 | 实验模型 | `heat_data-pure-2.npz` | `heat_scaler-pure-2.pkl` | `heat_umap-pure-2.pkl` | `recommend_*-pure_3.csv` | `normalize-pure-2.json` |
| (0,3) Iter 3 | **N/A** | 无数据 | — | — | — | — |

---

## 第二行：Theo-Exp + Genetic

| 位置 | 模型类型 | 热力图数据 | Scaler | UMAP 模型 | 推荐点 | 归一化参数 |
|------|----------|-----------|--------|-----------|--------|-----------|
| (1,0) Iter 0 | **理论模型** | `heat_data-theo-gen-0.npz` | `heat_scaler-theo-gen-0.pkl` | `heat_umap-theo-gen-0.pkl` | `recommend_*-theo-gen_1.csv` | 无（ΔG 原始量纲） |
| (1,1) Iter 1 | 实验模型 | `heat_data-theo-gen-1.npz` | `heat_scaler-theo-gen-1.pkl` | `heat_umap-theo-gen-1.pkl` | `recommend_*-theo-gen_2.csv` | `normalize-theo-gen-1.json` |
| (1,2) Iter 2 | 实验模型 | `heat_data-theo-gen-2.npz` | `heat_scaler-theo-gen-2.pkl` | `heat_umap-theo-gen-2.pkl` | `recommend_*-theo-gen_3.csv` | `normalize-theo-gen-2.json` |
| (1,3) Iter 3 | 实验模型 | `heat_data-theo-gen-3.npz` | `heat_scaler-theo-gen-3.pkl` | `heat_umap-theo-gen-3.pkl`* | `recommend_*-theo-gen_4.csv` | `normalize-theo-gen-3.json` |

> *注：`heat_umap-theo-gen-3.pkl` 可能因 numpy/numba 版本不兼容无法加载，此时热力图底图正常绘制但推荐点不显示。

---

## 第三行：Theo-Exp + GLOSS

| 位置 | 模型类型 | 热力图数据 | Scaler | UMAP 模型 | 推荐点 | 归一化参数 |
|------|----------|-----------|--------|-----------|--------|-----------|
| (2,0) Iter 0 | **理论模型** | `heat_data-theo-tra-0.npz` | `heat_scaler-theo-tra-0.pkl` | `heat_umap-theo-tra-0.pkl` | `recommend_*-theo-tra_1.csv` | `normalize-theo-tra-0.json` |
| (2,1) Iter 1 | 实验模型 | `heat_data-theo-tra-1.npz` | `heat_scaler-theo-tra-1.pkl` | `heat_umap-theo-tra-1.pkl` | `recommend_*-theo-tra_2.csv` | `normalize-theo-tra-1.json` |
| (2,2) Iter 2 | 实验模型 | `heat_data-theo-tra-2.npz` | `heat_scaler-theo-tra-2.pkl` | `heat_umap-theo-tra-2.pkl` | `recommend_*-theo-tra_3.csv` | `normalize-theo-tra-2.json` |
| (2,3) Iter 3 | 实验模型 | `heat_data-theo-tra-3.npz` | `heat_scaler-theo-tra-3.pkl` | `heat_umap-theo-tra-3.pkl` | `recommend_*-theo-tra_4.csv` | `normalize-theo-tra-3.json` |

---

## 反归一化逻辑

| 场景 | 输入值 | 反归一化方式 | 输出单位 |
|------|--------|-------------|---------|
| pure idx=0 | 遗传算法原始输出 | × 100 | η (mV) |
| theo-gen idx=0 | 遗传算法原始输出 | 直接返回 | ΔG (eV) |
| theo-tra idx=0 | traversal 原始输出 | y × (max-min) + min | ΔG (eV) |
| pure/theo-gen idx>0 | 遗传算法输出 × 100 | ÷ 100 → y × (max-min) + min | η (mV) |
| theo-tra idx>0 | traversal 原始输出 | y × (max-min) + min | η (mV) |

## 推荐点文件的 idx 映射

| 热力图 idx | 推荐点文件 | 含义 |
|-----------|-----------|------|
| 0 | `recommend_*_1.csv` | 第 0 轮模型产出 → 第 1 轮实验用 |
| 1 | `recommend_*_2.csv` | 第 1 轮模型产出 → 第 2 轮实验用 |
| 2 | `recommend_*_3.csv` | 第 2 轮模型产出 → 第 3 轮实验用 |
| 3 | `recommend_*_4.csv` | 第 3 轮模型产出 → 第 4 轮实验用 |
