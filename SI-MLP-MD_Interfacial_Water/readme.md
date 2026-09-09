# final_MD_DFT_mechanism_package
本文件夹用于统一保存当前 HER 界面水机制分析的定稿数据、代表结构和绘图源文件。  
核心目标是支持以下机制主线：
✅1. **MD 统计层面**：OPT 相比 EA 更容易形成 Volmer-relevant interfacial water。
✅2. **元素选择性层面**：OPT 中 Cu/Ir/Pt-related environment 对 Volmer 前态水具有更强选择性。
✅3. **局域结构层面**：OPT 中 Cu/Ir 位点周围更多由 Pt/Pd/Au 等非 Cu/Ir 元素配位，形成相对 isolated Cu/Ir local motifs。
▶️ 4. **DFT-DCD 层面**：选取 O-Cu/H-Pt 与 O-Ir/H-Pt 代表前态水构型，用差分电荷密度解释其局域电子重排。[未完成]
---
## 目录结构
```text
final_MD_DFT_mechanism_package/
├── 1_MD_statistics/
├── 2_element_selectivity/
├── 3_DFT_representative_structures/
├── 4_CuIr_local_environment/
├── 5_plot_source_tables/
├── manifest.json
├── FILE_TREE.txt
└── README_final_MD_DFT_mechanism_package.md

⸻

1_MD_statistics

用于保存 MD 水结构统计的基础数据，对应最终汇报图中的：

* O–metal 最近距离分布；
* R2 区域中 free-like / network water 数量；
* Volmer-relevant free-like water 随 M–H cutoff 的变化。

主要文件

edl_water_frame_records.csv

原始逐水逐帧统计表。
每一行对应某一帧中的一个水分子，包含：

* system, system_label：EA / OPT；
* k_num, seed, frame；
* region：例如 R1_contact / R2_interface / R3_outer / R4_bulk_like；
* nHB：氢键数；
* is_1H_down, is_2H_down；
* nearest_MH_A：最近 metal-H 距离；
* nearest_MO_A：最近 metal-O 距离；
* nearest_KO_A, is_K_associated 等。

用途：

重画 MD 主图：
(a) nearest O–metal distance distribution
(b) free-like / network water count in R2
(c) Volmer-relevant water vs M–H cutoff

⸻

annotated_R2_water_frame_records.csv

只针对 R2_interface 水分子的增强版逐水记录。
在原始水结构指标基础上，加入最近金属元素归属：

* O_nearest_M_element
* H_nearest_M_element
* OH_pair
* is_volmer_relevant_by_geom

用途：

分析 R2 中哪些水是 Volmer-relevant；
分析 O/H 端分别靠近哪个金属元素；
后续元素选择性和代表帧提取都基于该文件。

⸻

frame_level_fraction.csv

逐帧元素归属比例。
用于统计每一帧中不同元素环境下 R2_all / R2_volmer_relevant 的比例。

用途：

元素选择性图的底层数据；
可以重新计算 frame-level error 或 bootstrap。

⸻

run_timeavg_fraction.csv

对每个 run 做时间平均后的元素归属比例。
这是最终元素选择性图更常用的数据。

用途：

计算：
P(M | R2_all)
P(M | R2_volmer_relevant)
S(M) = P(M | R2_volmer_relevant) - P(M | R2_all)
ΔS = S_OPT - S_EA

⸻

class_counts.csv

不同水类别的计数汇总，例如：

* R2_all；
* R2_free_like_nHB_le2；
* R2_network_nHB_ge4；
* R2_volmer_relevant。

用途：

确认样本量；
检查每类统计是否充分。

⸻

run_info.csv

每个 run 的基本信息。

用途：

追踪 system / k_num / seed / 文件来源。

⸻

2_element_selectivity

用于保存元素选择性分析和对应图的源数据。
对应你当前第二张汇报图：

(a) R2_all environment shift
(b) EA Volmer-relevant selectivity
(c) OPT Volmer-relevant selectivity
(d) Selectivity enhancement

⸻

核心定义

元素选择性

S(M) = P(M | R2_volmer_relevant) - P(M | R2_all)

含义：

如果 S(M) > 0：
说明 Volmer-relevant water 相比 R2_all 更倾向于出现在元素 M 附近。
如果 S(M) < 0：
说明元素 M 附近的水不容易进入 Volmer-relevant 状态。

⸻

OPT 相对 EA 的选择性增强

ΔS = S_OPT - S_EA

含义：

ΔS > 0：
OPT 相比 EA 增强了元素 M 对 Volmer-relevant water 的选择性。
ΔS < 0：
OPT 相比 EA 降低了元素 M 对 Volmer-relevant water 的选择性。

⸻

主要文件

run_timeavg_fraction.csv

元素选择性分析的主要输入表。

用途：

重新计算 P(M | R2_all)、P(M | R2_volmer_relevant)、S(M)、ΔS。

⸻

frame_level_fraction.csv

逐帧版本元素比例。

用途：

做 frame-level 分布；
做误差估计；
检查某些帧是否异常。

⸻

element_selectivity_vs_R2_all_per_run.csv

每个 run 的元素选择性。

用途：

查看不同 seed/run 的一致性；
计算误差棒。

⸻

element_selectivity_vs_R2_all_summary.csv

元素选择性的汇总结果。

用途：

直接重画选择性 summary 图。

⸻

element_selectivity_OPT_minus_EA.csv

OPT 相对 EA 的选择性增强。

用途：

重画 ΔS = S_OPT - S_EA 图。

⸻

figures_JACS_element_selectivity/

已生成的 JACS 风格元素选择性图和 panel 源数据。

主要图文件

* fig_JACS_element_environment_selectivity_story_4panel.pdf
* fig_JACS_element_environment_selectivity_story_4panel.png
* fig_JACS_element_environment_selectivity_story_4panel.svg

用途：

当前元素选择性汇报图；
可直接用于论文初稿或继续美化。

⸻

panel CSV 文件

例如：

* panel_A_raw_R2_all_O_delta.csv
* panel_A_raw_R2_all_H_delta.csv
* panel_B_EA_O_selectivity.csv
* panel_B_EA_H_selectivity.csv
* panel_C_OPT_O_selectivity.csv
* panel_C_OPT_H_selectivity.csv
* panel_D_O_delta_selectivity.csv
* panel_D_H_delta_selectivity.csv

用途：

每个 panel 的独立绘图源数据；
方便后续用 Illustrator / Python 重新统一作图。

⸻

3_DFT_representative_structures

用于保存 DFT-DCD 代表结构。

核心用途：

从 MD 统计中提取代表性的 Volmer 前态水局域 motif，
用于后续 VASP 单点计算和差分电荷密度分析。

⸻

主 DCD 代表结构

CuPt 组

EA_CuPt_rank001_seed33_frame6020
OPT_CuPt_rank001_seed11_frame2550

最终 DCD 选择：

非 K-associated water
OH_pair = O-Cu/H-Pt
nearest_MH_A 最短

用于比较：

同样 O-Cu/H-Pt 前态水构型下，
OPT 的局域环境是否诱导更强电荷重排。

⸻

IrPt 组

EA_IrPt_rank001_seed22_frame3370
OPT_IrPt_rank001_seed11_frame6820

最终 DCD 选择：

非 K-associated water
OH_pair = O-Ir/H-Pt
nearest_MH_A 最短

用于比较：

同样 O-Ir/H-Pt 前态水构型下，
OPT 的局域环境是否诱导更强电荷重排。

⸻

其他控制结构

EA_PtPt_rank001_seed22_frame6480
OPT_PtPt_rank001_seed33_frame1380
EA_PdPt_rank001_seed22_frame7410
OPT_PdPt_rank001_seed22_frame3460

用途：

PtPt：同 motif 控制变量；
PdPt：传统 Pt/Pd motif 对照，可放 SI。

⸻

每个结构目录中的文件

POSCAR

正式 DFT 输入结构。
用于 VASP single-point DCD 计算。

注意：

正式 DFT 只用 POSCAR 或原始 .vasp；
不要用 highlight 文件。

⸻

*.vasp

原始导出的结构文件，和 POSCAR 内容一致或接近。
主要用于备份和可视化。

⸻

target_volmer_water_records.csv

该代表帧中所有候选 target Volmer water 的信息。

包含：

* water_id
* O_index, H1_index, H2_index
* VESTA_O_label, VESTA_H1_label, VESTA_H2_label
* OH_pair
* nearest_MH_A
* nearest_MO_A
* nHB
* is_K_associated

用途：

确认 DCD 到底选了哪个水；
VESTA 中定位目标水；
判断是否 K-associated；
筛选 O-Cu/H-Pt 或 O-Ir/H-Pt。

⸻

final_DCD_selected_water_summary.csv

最终 DCD 选中水的汇总表。

这是最关键的 DFT 结构索引文件。

用途：

确认最终 DCD 分片中：
adsorbate-only = 哪一个目标水；
substrate-only = 删除哪一个目标水；
full = 哪个完整结构。

⸻

当前最终 DCD 定义

Δρ = ρ(full interface)
   - ρ(interface without selected water)
   - ρ(selected water)

其中：

full interface:
完整三明治 metal + 多水 + K 结构。
interface without selected water:
只删除目标 Volmer 水，其它水/K/金属全部保留。
selected water:
只保留目标 Volmer 水，cell 和坐标保持一致。

⸻

4_CuIr_local_environment

用于保存 Cu/Ir 局域环境分析数据和图。

核心问题：

OPT 中 Cu/Ir 位点周围是否主要由非 Cu/Ir 元素配位？

当前结论：

在代表性三明治结构中，OPT 中 Cu/Ir key sites 周围非 Cu/Ir 近邻比例显著增加，
说明 Cu/Ir 更倾向于被 Pt/Pd/Au-rich 局域环境隔离。

⸻

主要文件

CuIr_water_facing_surface_metrics.csv

上下两个 water-facing surface 上 Cu–Ir / Ir–Cu 配位统计。

包含：

* lower_water_face / upper_water_face；
* Cu_to_Ir / Ir_to_Cu；
* Cu/Ir surface count；
* CN_mean；
* nearest_target_dist_mean_A；
* pair_dist_mean_within_cutoff_A。

用途：

判断 OPT 中 Cu-Ir / Ir-Cu 局域配位是否降低。

⸻

CuIr_water_facing_surface_OPT_minus_EA_check.csv

OPT - EA 差值表。

重点列：

* delta_CN_OPT_minus_EA
* delta_nearest_dist_OPT_minus_EA_A
* CN_decreases_in_OPT
* nearest_distance_increases_in_OPT

用途：

判断上下水接触面是否满足：
OPT 中 Cu-Ir / Ir-Cu 配位降低；
OPT 中最近 Cu-Ir / Ir-Cu 距离增大。

⸻

figures_CuIr_neighbor_environment/

Cu/Ir key-site 近邻组成分析与图。

CuIr_keysite_9NN_neighbor_composition.csv

每个 Cu/Ir key site 的最近 9 个金属近邻元素组成。

用途：

逐位点分析 Cu/Ir 周围到底是 Cu/Ir-rich 还是 Pt/Pd/Au-rich。

⸻

CuIr_keysite_9NN_summary_for_plot.csv

对 key sites 做平均后的绘图数据。

重点列：

* system
* motif
* center_elem
* n_sites
* frac_nonCuIr_neighbors
* n_Cu, n_Ir, n_Pd, n_Pt, n_Au

当前主结论数值：

Cu-centered CuPt motifs:
EA  non-Cu/Ir fraction = 55.6%
OPT non-Cu/Ir fraction = 77.8%
Ir-centered IrPt motifs:
EA  non-Cu/Ir fraction = 51.4%
OPT non-Cu/Ir fraction = 86.7%

用途：

证明 OPT 中 Cu/Ir 周围更多是 Pd/Pt/Au 等非 Cu/Ir 元素。

⸻

CuIr_keysite_9NN_local_maps.csv

每个 key site 周围近邻的二维投影坐标和距离。

用途：

绘制 local metal-neighbor map；
类似“中心 Cu/Ir 位点 + 周围最近邻元素分布”的示意图。

⸻

CuIr_keysite_representative_sites.csv

用于 local map 的代表 key site。

用途：

复现 Fig_CuIr_representative_local_neighbor_maps。

⸻

已生成图

Fig_CuIr_9NN_stacked_composition.pdf/png

最近 9 个金属近邻元素组成堆叠柱图。

用途：

展示 EA vs OPT 中 Cu/Ir key sites 周围的 Cu/Ir/Pd/Pt/Au 配位组成。

⸻

Fig_nonCuIr_fraction_around_CuIr_sites.pdf/png

非 Cu/Ir 近邻比例图。

用途：

主图推荐使用；
最直接证明 OPT 中 Cu/Ir 位点更多被 Pt/Pd/Au 等非 Cu/Ir 元素包围。

⸻

Fig_CuIr_representative_local_neighbor_maps.pdf/png

局域近邻二维分布图。

用途：

作为结构直观图；
可以放主图或 SI。

⸻

5_plot_source_tables

这里是后续统一绘图最推荐读取的 compact source tables。

⸻

Table_final_DCD_selected_waters.csv

最终 DCD 选中的目标水表。

用途：

画 DFT-DCD 机制图时标注：
每个 case 算的是哪个 water；
对应 O/H index；
VESTA label；
OH_pair；
nearest_MH_A；
是否 K-associated。

⸻

Table_CuIr_nonCuIr_neighbor_fraction_main.csv

Cu/Ir key site 非 Cu/Ir 近邻比例主表。

用途：

重画 non-Cu/Ir fraction bar plot；
写论文中的定量结果。

核心结果：

EA-CuPt Cu sites: 55.6%
OPT-CuPt Cu sites: 77.8%
EA-IrPt Ir sites: 51.4%
OPT-IrPt Ir sites: 86.7%

⸻

Table_CuIr_surface_OPT_minus_EA_compact.csv

Cu–Ir / Ir–Cu 表面配位变化 compact 表。

用途：

证明 OPT 中 Cu-Ir / Ir-Cu 配位数降低；
最近 Cu-Ir / Ir-Cu 距离增大。

⸻

manifest.json

机器可读的文件清单。
包含：

* package 路径；
* 所有文件路径；
* 文件大小；
* 当前机制主线摘要。

用途：

自动检查文件是否齐全；
后续脚本读取 package 内容。

⸻

FILE_TREE.txt

当前 package 的完整文件树。

用途：

快速查看这个 package 里到底有哪些文件；
方便拷贝、同步和检查。

⸻

推荐最终作图顺序

Fig. 1: MD water descriptor

数据来源：

1_MD_statistics/edl_water_frame_records.csv
1_MD_statistics/annotated_R2_water_frame_records.csv

图内容：

(a) nearest O–metal distance distribution
(b) free-like / network water count in R2
(c) Volmer-relevant water vs M–H cutoff

⸻

Fig. 2: Element selectivity

数据来源：

2_element_selectivity/run_timeavg_fraction.csv
2_element_selectivity/figures_JACS_element_selectivity/panel_*.csv

图内容：

(a) R2_all environment shift
(b) EA Volmer-relevant selectivity
(c) OPT Volmer-relevant selectivity
(d) OPT − EA selectivity enhancement

⸻

Fig. 3: Cu/Ir local environment

数据来源：

5_plot_source_tables/Table_CuIr_nonCuIr_neighbor_fraction_main.csv
4_CuIr_local_environment/figures_CuIr_neighbor_environment/

图内容：

(a) 9NN stacked neighbor composition
(b) non-Cu/Ir neighbor fraction
(c) representative local neighbor maps

⸻

Fig. 4: DFT-DCD mechanism

数据来源：

3_DFT_representative_structures/
5_plot_source_tables/Table_final_DCD_selected_waters.csv

图内容：

(a) EA-CuPt DCD: O-Cu/H-Pt
(b) OPT-CuPt DCD: O-Cu/H-Pt
(c) EA-IrPt DCD: O-Ir/H-Pt
(d) OPT-IrPt DCD: O-Ir/H-Pt

DCD 定义：

Δρ = ρ(full interface)
   - ρ(interface without selected Volmer water)
   - ρ(selected Volmer water)

⸻

推荐论文机制表述

MD statistics show that OPT enriches Volmer-relevant interfacial waters and enhances Cu/Ir/Pt-related environment selectivity. Local-neighbor analysis of representative sandwich structures further shows that Cu/Ir key sites in OPT are mainly coordinated by non-Cu/Ir metals, especially Pt/Pd/Au, indicating spatially isolated Cu/Ir motifs within a Pt/Pd/Au-rich local environment. These isolated Cu/Ir motifs provide structural environments for O-Cu/H-Pt and O-Ir/H-Pt Volmer precursor waters. DFT charge-density-difference calculations on the selected representative waters are then used to reveal how these motifs electronically stabilize the H-down Volmer precursor configuration.

中文：

MD 统计表明，OPT 更容易富集 Volmer-relevant 界面水，并增强 Cu/Ir/Pt-related environment 对前态水的选择性。代表性三明治结构的局域近邻分析进一步表明，OPT 中 Cu/Ir 关键位点主要由 Pt/Pd/Au 等非 Cu/Ir 元素配位，说明 Cu/Ir 在 Pt/Pd/Au-rich 局域环境中呈现空间隔离特征。这种 isolated Cu/Ir motif 为 O-Cu/H-Pt 和 O-Ir/H-Pt 类型 Volmer 前态水提供了结构环境。随后通过 DFT 差分电荷密度分析这些代表性目标水，解释这些局域 motif 如何从电子结构上稳定 H-down Volmer 前态构型。

EOF

然后确认：
```bash
ls -lh README_final_MD_DFT_mechanism_package.md
sed -n '1,80p' README_final_MD_DFT_mechanism_package.md
