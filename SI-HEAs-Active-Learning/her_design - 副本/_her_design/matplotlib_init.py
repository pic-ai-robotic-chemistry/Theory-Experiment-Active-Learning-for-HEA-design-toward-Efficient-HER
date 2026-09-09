import matplotlib.pyplot as plt
import matplotlib as mpl
from cycler import cycler

# =============== 全局样式设置 ===============
plt.style.use('default')  # 使用默认样式作为基础

# 1. 字体设置
plt.rcParams['font.family'] = ['Arial', 'sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False    # 负号显示
plt.rcParams['mathtext.fontset'] = 'stix'     # 数学公式字体

# 2. 图像基础设置
plt.rcParams['figure.dpi'] = 300              # 图像分辨率
plt.rcParams['figure.figsize'] = [8, 6]       # 默认图像大小
plt.rcParams['savefig.dpi'] = 300            # 保存图像的分辨率
plt.rcParams['savefig.bbox'] = 'tight'        # 保存图像时裁剪空白边缘
plt.rcParams['savefig.pad_inches'] = 0.1      # 保存图像时的边距

# 3. 字体大小设置
plt.rcParams['font.size'] = 12                # 默认字体大小
plt.rcParams['axes.titlesize'] = 14           # 标题字体大小
plt.rcParams['axes.labelsize'] = 12           # 轴标签字体大小
plt.rcParams['xtick.labelsize'] = 10          # x轴刻度标签字体大小
plt.rcParams['ytick.labelsize'] = 10          # y轴刻度标签字体大小
plt.rcParams['legend.fontsize'] = 10          # 图例字体大小

# 4. 线条样式设置
plt.rcParams['lines.linewidth'] = 1.5         # 线条宽度
plt.rcParams['lines.markersize'] = 6          # 标记大小
plt.rcParams['lines.markeredgewidth'] = 1     # 标记边缘宽度

# 5. 坐标轴样式设置
plt.rcParams['axes.linewidth'] = 1.0          # 轴线宽度
plt.rcParams['axes.grid'] = False             # 关闭网格
plt.rcParams['axes.facecolor'] = 'white'      # 坐标轴区域背景色设为白色
plt.rcParams['figure.facecolor'] = 'white'    # 图像背景色设为白色

# 6. 配色方案设置
# 使用科学绘图友好的配色方案
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
plt.rcParams['axes.prop_cycle'] = cycler(color=colors)

# 7. 图例设置
plt.rcParams['legend.frameon'] = True         # 图例边框
plt.rcParams['legend.framealpha'] = 0.8       # 图例透明度
plt.rcParams['legend.edgecolor'] = '0.8'      # 图例边框颜色
plt.rcParams['legend.fancybox'] = True        # 圆角图例

# 8. 边框设置
plt.rcParams['axes.spines.top'] = True        # 显示顶部边框
plt.rcParams['axes.spines.right'] = True      # 显示右侧边框