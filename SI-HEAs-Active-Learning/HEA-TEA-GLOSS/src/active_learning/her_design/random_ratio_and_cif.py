import itertools
import random
import numpy as np
import os
from datetime import datetime

# 定义元素列表
elements = ['Pt', 'Pd', 'Ir', 'Ru', 'Fe', 'Co', 'Ni', 'Cu', 'Mn', 'Cr']

# 元素的原子半径 (单位: Angstrom)
atomic_radii = {
    'Pt': 1.39, 'Pd': 1.37, 'Ir': 1.36, 'Ru': 1.34, 'Fe': 1.26,
    'Co': 1.25, 'Ni': 1.24, 'Cu': 1.28, 'Mn': 1.27, 'Cr': 1.28
}


def calculate_lattice_parameter(element_combo):
    """根据元素组合计算平均晶格参数"""
    avg_radius = sum(atomic_radii[elem] for elem in element_combo) / len(element_combo)
    # 对于FCC结构，晶格参数约为原子半径的2.83倍
    lattice_param = avg_radius * 2.83
    return lattice_param


def generate_random_positions(num_atoms, lattice_param):
    """生成随机原子位置"""
    positions = []
    for _ in range(num_atoms):
        x = random.uniform(0, 1)
        y = random.uniform(0, 1)
        z = random.uniform(0, 1)
        positions.append([x, y, z])
    return positions


def create_cif_content(element_combo, lattice_param, positions, file_index):
    """创建CIF文件内容"""
    num_atoms = len(positions)
    atoms_per_element = num_atoms // len(element_combo)

    # 创建原子标签列表
    atom_labels = []
    element_counts = {}

    for i, elem in enumerate(element_combo):
        count = atoms_per_element
        if i < num_atoms % len(element_combo):  # 处理余数
            count += 1
        element_counts[elem] = count
        atom_labels.extend([elem] * count)

    # 随机打乱原子标签
    random.shuffle(atom_labels)

    cif_content = f"""# High Entropy Alloy CIF file
# Elements: {'-'.join(element_combo)}
# Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# File index: {file_index}

data_{'-'.join(element_combo)}_{file_index}

_cell_length_a    {lattice_param:.6f}
_cell_length_b    {lattice_param:.6f}
_cell_length_c    {lattice_param:.6f}
_cell_angle_alpha 90.0
_cell_angle_beta  90.0
_cell_angle_gamma 90.0
_space_group_name_H-M_alt 'Fm-3m'
_space_group_IT_number 225

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
"""

    # 添加原子位置信息
    for i, (label, pos) in enumerate(zip(atom_labels, positions)):
        cif_content += f"{label}{i + 1:03d} {label} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} 1.0\n"

    return cif_content


def main():
    """主函数"""
    print("开始生成高熵合金CIF文件...")
    print(f"元素列表: {elements}")
    print("正在生成8元素组合...")

    # 生成8元素组合
    eight_element_combos = list(itertools.combinations(elements, 8))
    print(f"总共有 {len(eight_element_combos)} 种8元素组合")

    # 创建输出目录
    output_dir = "HEA_CIF_Files"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    total_files = 0

    # 为每种元素组合生成10个CIF文件
    for combo_index, element_combo in enumerate(eight_element_combos):
        combo_name = '-'.join(element_combo)
        print(f"\\n处理组合 {combo_index + 1}/{len(eight_element_combos)}: {combo_name}")

        # 创建子目录
        combo_dir = os.path.join(output_dir, combo_name)
        if not os.path.exists(combo_dir):
            os.makedirs(combo_dir)

        # 计算晶格参数
        lattice_param = calculate_lattice_parameter(element_combo)

        # 生成10个CIF文件
        for file_index in range(1, 11):
            # 生成32个原子的随机位置 (4x4x2的超胞)
            num_atoms = 32
            positions = generate_random_positions(num_atoms, lattice_param)

            # 创建CIF内容
            cif_content = create_cif_content(element_combo, lattice_param, positions, file_index)

            # 写入文件
            filename = f"{combo_name}_{file_index:02d}.cif"
            filepath = os.path.join(combo_dir, filename)

            with open(filepath, 'w') as f:
                f.write(cif_content)

            total_files += 1

            if file_index % 5 == 0:
                print(f"  已生成 {file_index}/10 个文件")

    print(f"\\n完成！总共生成了 {total_files} 个CIF文件")
    print(f"文件保存在 '{output_dir}' 目录中")

    # 生成统计信息
    stats_content = f"""高熵合金CIF文件生成统计
=============================
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
元素列表: {', '.join(elements)}
组合数量: {len(eight_element_combos)}
每组合文件数: 10
总文件数: {total_files}
输出目录: {output_dir}

元素组合列表:
"""

    for i, combo in enumerate(eight_element_combos):
        stats_content += f"{i + 1:2d}. {'-'.join(combo)}\\n"

    with open(os.path.join(output_dir, "generation_stats.txt"), 'w') as f:
        f.write(stats_content)

    print(f"统计信息已保存到 '{os.path.join(output_dir, 'generation_stats.txt')}'")


if __name__ == "__main__":
    main()