import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.interpolate import griddata

np.random.seed(42)

# -----------------------------
# 1. 生成数据
# -----------------------------
N = 1200
X = np.random.dirichlet(alpha=[1.2]*5, size=N)  # (N,5)

def overpotential(x):
    x1,x2,x3,x4,x5 = x
    eta_base = 0.35 + 0.1*(x1-0.2)**2 + 0.08*(x2-0.2)**2 + 0.05*(x3-0.2)**2
    eta_ens  = -0.06*np.sqrt(x1*x4)
    alpha = 35.0
    eta_cliff = 0.02*np.exp(alpha*max(0.0, x5-0.18))
    noise = np.random.normal(0,0.002)
    return eta_base + eta_ens + eta_cliff + noise

eta = np.array([overpotential(row) for row in X])

# -----------------------------
# 2. 五边形投影
# -----------------------------
angles = np.linspace(0, 2*np.pi, 6)[:-1]
vertices = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (5,2)
proj = X @ vertices  # (N,2)
px, py = proj[:,0], proj[:,1]

# -----------------------------
# 3. 局部悬崖强度 (最近邻最大斜率)
# -----------------------------
k_nn = 8
nbrs = NearestNeighbors(n_neighbors=k_nn, algorithm='ball_tree').fit(X)
dists, idxs = nbrs.kneighbors(X)
cliff_metric = np.zeros(N)
for i in range(N):
    local_max = 0.0
    for j_i, d in zip(idxs[i,1:], dists[i,1:]):
        if d > 0:
            slope = abs(eta[i] - eta[j_i]) / d
            if slope > local_max:
                local_max = slope
    cliff_metric[i] = local_max

threshold = np.quantile(cliff_metric, 0.95)
is_cliff = cliff_metric > threshold

# -----------------------------
# 4. 组成路径 x5 = t
# -----------------------------
t_vals = np.linspace(0.05, 0.35, 220)
path = []
eta_path = []
for t in t_vals:
    rest = (1 - t)/4
    comp = np.array([rest, rest, rest, rest, t])
    path.append(comp)
    eta_path.append(overpotential(comp))
path = np.array(path)
eta_path = np.array(eta_path)

diffs = np.diff(eta_path)/np.diff(t_vals)
cliff_idx = np.argmax(diffs)
t_cliff = t_vals[cliff_idx+1]
eta_cliff = eta_path[cliff_idx+1]
path_proj = path @ vertices

# 协同位点概率 (示例：元素1-4)
P_AB = 2*path[:,0]*path[:,3]

# -----------------------------
# 5. 构建规则网格进行插值 (对 cliff_metric 和 eta)
# -----------------------------
# 网格范围自动设定为投影点的 min/max 并稍作 padding
pad = 0.05
xmin, xmax = px.min()-pad, px.max()+pad
ymin, ymax = py.min()-pad, py.max()+pad

grid_res = 160  # 分辨率，可视需要调
gx = np.linspace(xmin, xmax, grid_res)
gy = np.linspace(ymin, ymax, grid_res)
GX, GY = np.meshgrid(gx, gy)

# 使用 griddata 插值; method 可在 'linear','cubic','nearest' 之间选择
Z_cliff = griddata(points=proj, values=cliff_metric, xi=(GX, GY), method='linear')
Z_eta   = griddata(points=proj, values=eta,          xi=(GX, GY), method='linear')

# Mask 掉 NaN 区域（凸包外）
mask = np.isnan(Z_cliff)
# -----------------------------
# 6. 计算插值后 η 场的梯度（可选）
# -----------------------------
# 为避免 NaN 干扰，先对 NaN 简单填充（或者只在非 NaN 区域计算）
Z_eta_filled = np.where(np.isnan(Z_eta), np.nanmean(Z_eta), Z_eta)
gy_step = gy[1]-gy[0]
gx_step = gx[1]-gx[0]
dZ_dy, dZ_dx = np.gradient(Z_eta_filled, gy_step, gx_step)
grad_norm = np.sqrt(dZ_dx**2 + dZ_dy**2)
grad_norm[mask] = np.nan

# 可选：挑选梯度最大的若干点用于标记
flat_grad = grad_norm.ravel()
# 去掉 NaN
valid_idx = np.where(~np.isnan(flat_grad))[0]
top_n = 30
top_indices = valid_idx[np.argsort(flat_grad[valid_idx])[-top_n:]]
top_y_idx, top_x_idx = np.unravel_index(top_indices, grad_norm.shape)
top_points = np.column_stack((GX[top_y_idx, top_x_idx], GY[top_y_idx, top_x_idx]))

# -----------------------------
# 7. 绘图
# -----------------------------
fig = plt.figure(figsize=(13,11))

# Panel A: 组合空间 η 热图 (散点)
axA = plt.subplot(2,2,1)
scA = axA.scatter(px, py, c=eta, cmap='viridis', s=18, alpha=0.85)
axA.scatter(proj[is_cliff,0], proj[is_cliff,1], edgecolor='k', facecolor='none', s=50, linewidths=0.7, label='High slope pts')
axA.plot(path_proj[:,0], path_proj[:,1], 'r-', lw=1.2, label='Path x5=t')
axA.set_title('Panel A: Overpotential η (scatter, projection)')
axA.axis('equal'); axA.set_xticks([]); axA.set_yticks([])
fig.colorbar(scA, ax=axA, label='η (V)')
axA.legend(loc='upper right', fontsize=8)

# Panel B: 路径 η vs x5
axB = plt.subplot(2,2,2)
axB.plot(t_vals, eta_path, '-b', lw=1.6)
axB.axvline(t_cliff, color='r', linestyle='--', label=f'Cliff x5={t_cliff:.3f}')
axB.scatter([t_cliff],[eta_cliff], color='r', zorder=5)
axB.set_xlabel('x5')
axB.set_ylabel('Overpotential η (V)')
axB.set_title('Panel B: η along x5 path')
axB.legend()

# Panel C: 悬崖强度 contourf + 散点
axC = plt.subplot(2,2,3)
# contourf
levels_c = 14
cf = axC.contourf(GX, GY, Z_cliff, levels=levels_c, cmap='magma', alpha=0.85)
# 原始点 (轻度透明) 与高梯度点标记
axC.scatter(px, py, c='white', s=6, alpha=0.25)
axC.scatter(proj[is_cliff,0], proj[is_cliff,1], facecolor='none', edgecolor='cyan', s=45, lw=0.8, label='Top 5% slope')
axC.set_title('Panel C: Cliff intensity (interpolated)')
axC.axis('equal'); axC.set_xticks([]); axC.set_yticks([])
fig.colorbar(cf, ax=axC, label='Local slope metric')
axC.legend(loc='upper right', fontsize=8)

# Panel D: 协同位点概率 vs η
axD = plt.subplot(2,2,4)
axD.plot(t_vals, eta_path, 'b-', label='η')
axD.set_xlabel('x5')
axD.set_ylabel('η (V)', color='b')
axD.axvline(t_cliff, color='r', linestyle='--')
axD.scatter([t_cliff],[eta_cliff], color='r', zorder=5)
axD2 = axD.twinx()
axD2.plot(t_vals, P_AB, 'g--', label='P_AB')
axD2.set_ylabel('P_AB', color='g')
axD2.axhline(0.02, color='gray', linestyle=':', label='P_AB threshold')

# 合并图例
lines = axD.get_lines() + axD2.get_lines()
labels = [l.get_label() for l in lines]
axD.legend(lines, labels, loc='upper right', fontsize=8)
axD.set_title('Panel D: Ensemble probability vs η')

plt.tight_layout()
plt.show()
