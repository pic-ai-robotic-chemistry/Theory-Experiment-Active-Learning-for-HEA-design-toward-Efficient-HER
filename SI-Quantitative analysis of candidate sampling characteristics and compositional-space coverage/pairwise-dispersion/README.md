# 推荐点分散度计算：GA 与 GLOSS 对比

本目录自带数据、脚本和结果，只依赖本目录即可完整复现。

## 1. 问题

HER 催化剂 Au-Cu-Pd-Pt-Ir 五元体系的理论-实验迭代闭环中，有两条推荐策略：

| 文件前缀 | 策略 | 说明 |
|---|---|---|
| `theo-gen` | GA | DFT 理论模型起步，之后每轮用遗传算法推荐配比 |
| `theo-tra` | GLOSS | 同一 DFT 理论模型起步，之后每轮用 GLOSS 采样推荐配比 |

两条线每轮各推荐 40 个配比。本计算回答的问题是：每一轮推荐出的 40 个配比在成分空间里彼此有多分散，GA 和 GLOSS 谁的推荐更铺得开、谁的推荐更扎堆。

## 2. 数据

`data/` 下 8 个 csv，直接复制自 `heat_draw/data/`，未做任何修改：

```
recommend_perf_highway_nn-theo-gen_1.csv   GA    第 0 轮模型（理论）的推荐
recommend_perf_highway_nn-theo-gen_2.csv   GA    第 1 轮模型的推荐
recommend_perf_highway_nn-theo-gen_3.csv   GA    第 2 轮模型的推荐
recommend_perf_highway_nn-theo-gen_4.csv   GA    第 3 轮模型的推荐
recommend_perf_highway_nn-theo-tra_1.csv   GLOSS 第 0 轮模型（理论）的推荐
recommend_perf_highway_nn-theo-tra_2.csv   GLOSS 第 1 轮模型的推荐
recommend_perf_highway_nn-theo-tra_3.csv   GLOSS 第 2 轮模型的推荐
recommend_perf_highway_nn-theo-tra_4.csv   GLOSS 第 3 轮模型的推荐
```

文件名末尾的编号比模型轮次大 1，因为第 idx 轮模型的推荐用于第 idx+1 轮实验。

列说明：

| 列 | 含义 |
|---|---|
| `序号` | 行号 |
| `Au, Cu, Pd, Pt, Ir` | 五元素配比，原始文件带 `ml` 后缀字符串，如 `0.305ml` |
| `预测性能` | 模型预测值（归一化），本计算不使用 |
| `label` | 仅 GLOSS 文件有，取值 `global` / `local` / `strange`，每轮固定 20 / 10 / 10 个 |

## 3. 计算方法

### 3.1 预处理

1. 去掉元素列的 `ml` 后缀，转成浮点数。
2. 每行五个配比除以它们的和，归一化到总和 = 1。
3. 得到 40 × 5 的成分矩阵 X，每行是一个推荐配比在五维成分空间里的坐标。

### 3.2 指标

所有距离都是五维成分空间里的欧氏距离。设 n 个点为 x₁ … xₙ，d(xᵢ, xⱼ) = ‖xᵢ − xⱼ‖₂。

**pairwise dispersion（主指标）**：所有点对的距离取平均。

    pairwise = 2 / (n(n−1)) · Σ_{i<j} d(xᵢ, xⱼ)

值越大，这批推荐点整体铺得越开。

**最近邻距离 nn（辅助）**：每个点到离它最近的另一个点的距离，再对所有点取平均。

    nn = (1/n) · Σᵢ min_{j≠i} d(xᵢ, xⱼ)

pairwise 只反映整体范围，对局部扎堆不敏感。nn 小说明推荐点大量成对成簇，即使整体范围不小。两者一起看才能区分"范围小"和"重复度高"。

**到质心距离 centroid（辅助）**：每个点到 40 个点均值的距离，取平均。与 pairwise 趋势一致，作为交叉检验。

**uniq**：配比四舍五入到 0.001 后不重复的个数，用来确认没有完全重复的推荐。

### 3.3 分组

- 每一轮的 40 个点算一次（`subset = all`）。
- GLOSS 文件另外按 `label` 分成 global（20 个）、local（10 个）、strange（10 个）各算一次，看三类采样各自的分散程度。

## 4. 运行

依赖：Python 3，`numpy`、`pandas`、`scipy`。本次运行版本为 numpy 1.26.4、pandas 2.3.3、scipy 1.13.1。

```bash
cd pairwise-dispersion
python compute_dispersion.py
```

脚本读取 `data/` 下 8 个 csv，在终端打印结果表，并写出 `results.csv`。计算是确定性的，没有随机数，重复运行结果完全一致。

## 5. 结果

### 5.1 全部 40 个推荐点

| 推荐来自第几轮模型 | GA pairwise | GLOSS pairwise | GA nn | GLOSS nn | GA centroid | GLOSS centroid |
|---|---|---|---|---|---|---|
| 第 0 轮（理论模型） | 0.1818 | 0.1637 | 0.0336 | 0.0320 | 0.1273 | 0.1220 |
| 第 1 轮 | 0.1831 | 0.2410 | 0.0340 | 0.0818 | 0.1285 | 0.1689 |
| 第 2 轮 | 0.2252 | 0.2563 | 0.0277 | 0.0985 | 0.1647 | 0.1823 |
| 第 3 轮 | 0.1845 | 0.2356 | 0.0355 | 0.0669 | 0.1293 | 0.1670 |

每轮 40 个推荐配比全部不重复（uniq = 40）。

### 5.2 GLOSS 按采样类别拆分

| 推荐来自第几轮模型 | 类别 | n | pairwise | nn | centroid |
|---|---|---|---|---|---|
| 第 0 轮 | global | 20 | 0.0581 | 0.0273 | 0.0409 |
| 第 0 轮 | local | 10 | 0.1886 | 0.0735 | 0.1247 |
| 第 0 轮 | strange | 10 | 0.0670 | 0.0254 | 0.0456 |
| 第 1 轮 | global | 20 | 0.1246 | 0.0516 | 0.0878 |
| 第 1 轮 | local | 10 | 0.3576 | 0.1935 | 0.2465 |
| 第 1 轮 | strange | 10 | 0.1835 | 0.0788 | 0.1245 |
| 第 2 轮 | global | 20 | 0.1162 | 0.0575 | 0.0815 |
| 第 2 轮 | local | 10 | 0.3771 | 0.2657 | 0.2577 |
| 第 2 轮 | strange | 10 | 0.0565 | 0.0337 | 0.0374 |
| 第 3 轮 | global | 20 | 0.1068 | 0.0528 | 0.0747 |
| 第 3 轮 | local | 10 | 0.3364 | 0.1616 | 0.2341 |
| 第 3 轮 | strange | 10 | 0.1416 | 0.0286 | 0.1043 |

完整数值见 `results.csv`。

## 6. 结论

- **实验迭代阶段 GLOSS 的推荐明显比 GA 分散。** 第 1、2、3 轮 GLOSS 的 pairwise 分别比 GA 高 32%、14%、28%。
- **GA 的推荐扎堆严重。** GA 四轮的最近邻距离都在 0.03 左右，GLOSS 实验轮在 0.07 到 0.10，是 GA 的两到三倍。GA 的问题不只是范围小，而是推荐点大量成对成簇。这与 UMAP 热力图上 GA 圆点堆在边缘的观感一致。
- **第 0 轮两者接近，GLOSS 略低。** 这一轮两条线用的是同一个理论模型。GLOSS 的 20 个 global 点在理论景观上集中在一个很小的区域（pairwise 仅 0.058），把整体拉低。
- **GLOSS 的分散度主要来自 local 类。** local 类 pairwise 在 0.34 到 0.38，global 类在 0.11 到 0.12，strange 类波动较大。三类采样在成分空间里的角色分工清楚：global 集中在最优区，local 分布最广。

## 7. 目录内容

```
pairwise-dispersion/
├── README.md                # 本文件
├── compute_dispersion.py    # 计算脚本
├── results.csv              # 脚本输出
└── data/                    # 8 个推荐配比 csv，复制自 heat_draw/data/
```
