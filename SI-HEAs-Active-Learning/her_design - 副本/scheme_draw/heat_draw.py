import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D


if __name__ == '__main__':

    def rotated_gaussian_2d(X, Y, center, sigma_x, sigma_y, amplitude, rotation):
        """
        创建旋转的二维高斯分布
        """
        # 将旋转角度转换为弧度
        theta = np.radians(rotation)

        # 平移到中心
        x_shifted = X - center[0]
        y_shifted = Y - center[1]

        # 旋转坐标
        x_rot = x_shifted * np.cos(theta) + y_shifted * np.sin(theta)
        y_rot = -x_shifted * np.sin(theta) + y_shifted * np.cos(theta)

        # 计算高斯分布
        gaussian = amplitude * np.exp(-((x_rot / sigma_x) ** 2 + (y_rot / sigma_y) ** 2) / 2)

        return gaussian

    # 定义势能函数 - 使用一个有趣的双峰函数
    def potential_function(x, y):
        """
        定义一个复杂的势能面函数
        包含多个局部最小值和最大值
        """
        # r1 = np.sqrt((x - 1) ** 2 + (y - 1) ** 2)
        # r2 = np.sqrt((x + 1) ** 2 + (y + 1) ** 2)
        # r3 = np.sqrt((x - 1) ** 2 + (y + 1) ** 2)
        #
        # # 组合多个高斯函数创建复杂的势能面
        # potential = (
        #         -2 * np.exp(-r1 ** 2) +
        #         -1.5 * np.exp(-r2 ** 2) +
        #         -1 * np.exp(-r3 ** 2) +
        #         0.1 * (x ** 2 + y ** 2)  # 添加一个弱的谐振子项
        # )

        gaussians = [
            {'center': (12, 0), 'sigma_x': 2, 'sigma_y': 2, 'amplitude': -1.5, 'rotation': 0},
            {'center': (6, 2), 'sigma_x': 2, 'sigma_y': 2, 'amplitude': -0.7, 'rotation': 0},
            {'center': (0, 2), 'sigma_x': 2, 'sigma_y': 2, 'amplitude': -0.8, 'rotation': 0}
        ]

        for i in range(50):
            px = random.uniform(-15, -5)
            py = random.uniform(-8, 8)
            ps = random.uniform(0.5, 0.6)
            pa = random.uniform(-0.2, -0.4)
            gaussians.append({'center': (px, py), 'sigma_x': ps, 'sigma_y': ps, 'amplitude': pa, 'rotation': 0})

        Z = np.zeros_like(x)
        for gauss in gaussians:
            Z += rotated_gaussian_2d(x, y, gauss['center'], gauss['sigma_x'],
                                     gauss['sigma_y'], gauss['amplitude'], gauss['rotation'])

        return Z


    # 设置基本参数
    x_range = np.linspace(-3, 3, 100)
    y_range = np.linspace(-3, 3, 100)
    X_full, Y_full = np.meshgrid(x_range, y_range)
    Z_full = potential_function(X_full, Y_full)

    # 创建图形
    fig = plt.figure(figsize=(12, 8), dpi=300)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_box_aspect([2, 1, 1])

    # 设置不同分辨率级别
    resolutions = [4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300]
    # resolutions = list(range(5, 200, 5))


    def animate(frame):
        ax.clear()

        # 当前帧的分辨率
        current_res = resolutions[frame % len(resolutions)]

        # 创建当前分辨率的网格
        x_current = np.linspace(-20, 20, current_res)
        y_current = np.linspace(-10, 10, current_res)
        X_current, Y_current = np.meshgrid(x_current, y_current)
        Z_current = potential_function(X_current, Y_current)

        # 绘制3D表面
        surf = ax.plot_surface(X_current, Y_current, Z_current,
                               cmap='Spectral', alpha=0.8,
                               linewidth=0, antialiased=True, shade=True)

        # 添加等高线投影
        ax.contour(X_current, Y_current, Z_current,
                   levels=15, colors='black', alpha=0.3,
                   offset=Z_current.min() - 0.5)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_zlabel('')

        # 移除网格线
        ax.grid(False)

        # 隐藏坐标轴
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
        ax.zaxis.set_visible(False)

        # 移除背景面板
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        # 设置面板边框为透明
        ax.xaxis.pane.set_edgecolor('w')
        ax.yaxis.pane.set_edgecolor('w')
        ax.zaxis.pane.set_edgecolor('w')
        ax.xaxis.pane.set_alpha(0)
        ax.yaxis.pane.set_alpha(0)
        ax.zaxis.pane.set_alpha(0)
        # 设置标签和标题
        # ax.set_xlabel('X坐标')
        # ax.set_ylabel('Y坐标')
        # ax.set_zlabel('势能')
        # ax.set_title(f'3D势能面 - 分辨率: {current_res}×{current_res}', fontsize=14)

        # 设置视角
        ax.view_init(elev=30, azim=45 + frame * 2)  # 缓慢旋转视角

        # 设置坐标轴范围
        ax.set_xlim(-20, 20)
        ax.set_ylim(-10, 10)
        ax.set_zlim(Z_full.min() - 0.5, Z_full.max() + 0.5)

        return surf,


    # 创建动画
    anim = FuncAnimation(fig, animate, frames=len(resolutions) * 2,
                         interval=800, blit=False, repeat=True)

    # 保存动画
    print("正在生成动画，请稍候...")
    anim.save('./potential_surface_animation.gif', writer='pillow', fps=3)
    print("动画已保存为 potential_surface_animation.gif")

    # 显示最终的高分辨率图像
    # plt.figure(figsize=(12, 8))
    # ax_final = plt.axes(projection='3d')

    # # 使用最高分辨率
    # X_final, Y_final = np.meshgrid(np.linspace(-3, 3, 100), np.linspace(-3, 3, 100))
    # Z_final = potential_function(X_final, Y_final)

    # surf_final = ax_final.plot_surface(X_final, Y_final, Z_final,
    #                                    cmap='viridis', alpha=0.8,
    #                                    linewidth=0, antialiased=True)

    # # 添加等高线
    # ax_final.contour(X_final, Y_final, Z_final,
    #                  levels=20, colors='black', alpha=0.3,
    #                  offset=Z_final.min() - 0.5)
    
    # ax_final.set_xticks([])
    # ax_final.set_yticks([])
    # ax_final.set_zticks([])
    # ax_final.set_xlabel('')
    # ax_final.set_ylabel('')
    # ax_final.set_zlabel('')

    # ax_final.set_xlabel('X坐标')
    # ax_final.set_ylabel('Y坐标')
    # ax_final.set_zlabel('势能')
    # ax_final.set_title('最终高分辨率3D势能面', fontsize=14)
    # ax_final.view_init(elev=30, azim=45)

    # plt.colorbar(surf_final, shrink=0.5, aspect=5)
    # plt.tight_layout()

    # plt.show()
