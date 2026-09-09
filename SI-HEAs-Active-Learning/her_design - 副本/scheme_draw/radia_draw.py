import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as patches

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


if __name__ == '__main__':

    def create_radar_gif():
        # 五个维度的标签
        categories = ['性能', '稳定性', '易用性', '安全性', '扩展性']

        # 设置角度（五角形）
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形

        # 创建图形和轴
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        fig.patch.set_facecolor('#0f0f0f')
        ax.set_facecolor('#0f0f0f')

        # 设置雷达图的基本样式
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles[:-1]), categories, color='white', fontsize=14, fontweight='bold')

        # 设置径向网格
        max_value = 50000
        ax.set_ylim(0, max_value)
        ax.set_yticks([10000, 20000, 30000, 40000, 50000])
        ax.set_yticklabels(['1万', '2万', '3万', '4万', '5万'], color='#cccccc', fontsize=11)
        ax.grid(True, color='#333333', alpha=0.8, linewidth=1)

        # 设置径向线的颜色
        ax.tick_params(colors='#cccccc')

        # 初始化绘图元素
        line, = ax.plot([], [], 'o-', linewidth=3, color='#00ff88', markersize=8, alpha=0.9)
        fill = ax.fill([], [], alpha=0.3, color='#00ff88')[0]

        # 添加标题和计数器
        title = fig.suptitle('数据增长动画 - 五角雷达图', fontsize=16, color='white', fontweight='bold', y=0.95)
        counter_text = fig.text(0.5, 0.02, '', ha='center', fontsize=14, color='#00ff88', fontweight='bold')

        def animate(frame):
            # 计算当前帧对应的数据量
            total_frames = 100
            progress = frame / total_frames
            current_data = int(progress * max_value)

            # 为每个维度生成数据（模拟不同维度的增长速度）
            growth_rates = [1.0, 0.85, 1.15, 0.95, 1.05]
            values = []

            for i, rate in enumerate(growth_rates):
                # 添加一些随机波动使动画更自然
                base_value = current_data * rate
                # 使用更平滑的波动
                noise = np.sin(frame * 0.15 + i * 1.2) * 2000 * progress
                value = max(0, base_value + noise)
                values.append(min(value, max_value))

            # 闭合数据
            values += values[:1]

            # 更新线条
            line.set_data(angles, values)

            # 更新填充区域
            # 先清除旧的填充
            fill.remove()
            new_fill = ax.fill(angles, values, alpha=0.3, color='#00ff88')[0]

            # 更新计数器
            counter_text.set_text(f'当前数据量: {current_data:,} 条')

            return line, new_fill, counter_text

        # 创建动画
        anim = FuncAnimation(fig, animate, frames=100, interval=150, blit=False, repeat=True)

        # 保存为GIF
        print("正在保存动画为GIF文件...")
        # writer = PillowWriter(fps=8)
        anim.save('./radar_animation.gif', writer='pillow', fps=3)
        print("GIF文件已保存！")

        return fig, anim


    fig, animation = create_radar_gif()
    # 创建并保存动画
    # try:
    #     fig, animation = create_radar_gif()
    #     print("动画创建成功！")
    #     print("文件保存位置: /home/user/radar_animation.gif")
    # except Exception as e:
    #     print(f"创建动画时出现错误: {e}")

    # 显示最终状态的静态图
    plt.show()