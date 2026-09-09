from math import ceil, floor
import random
from typing import List, Tuple, Iterable, Optional

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

def build_candidates(total: int,
                     resolution: int,
                     deviation: int = 1) -> List[int]:
    """
    根据分辨率与允许偏差构建单个元素可能取值集合。
    """
    if resolution < 1:
        raise ValueError("resolution 必须 >= 1")
    min_count = ceil(total * 0.05)
    max_count = floor(total * 0.35)
    base = []
    k = 0
    while True:
        v = min_count + k * resolution
        if v > max_count:
            break
        base.append(v)
        k += 1
    candidates = set()
    for v in base:
        for off in range(-deviation, deviation + 1):
            vv = v + off
            if min_count <= vv <= max_count:
                candidates.add(vv)
    # 确保边界值至少存在
    candidates.add(min_count)
    candidates.add(max_count)
    return sorted(candidates)

def enumerate_combinations(total: int,
                            resolution: int,
                            deviation: int = 1,
                            max_results: Optional[int] = None,
                            as_list: bool = True) -> List[Tuple[int,int,int,int,int]] | Iterable[Tuple[int,int,int,int,int]]:
    """
    枚举所有满足：
      1. 五个整数之和 = total
      2. 每个在 [ceil(0.05*total), floor(0.35*total)]
      3. 每个取值在按分辨率+偏差构建的候选集合中
    参数:
        total: 总个数 (正整数)
        resolution: 期望个数分辨率 (>=1)
        deviation: 对分辨率允许的偏差 (默认±1)
        max_results: 若不为 None，则在达到该数量后提前停止
        as_list: True 返回列表；False 返回生成器
    """
    if total <= 0:
        raise ValueError("total 必须为正整数")
    candidates = build_candidates(total, resolution, deviation)
    min_count = ceil(total * 0.05)
    max_count = floor(total * 0.35)

    # 预计算剪枝需要的最值
    # 剩余 (n 剩余元素) 时最小可能和与最大可能和
    def backtrack(i, current_sum, partial):
        nonlocal collected
        # i: 当前正在放置的元素 index (0..4)
        if i == 4:
            last = total - current_sum
            if last in candidate_set and min_count <= last <= max_count:
                combo = (*partial, last)
                yield combo
                collected += 1
            return

        remaining_slots = 5 - (i + 1)
        # 剪枝界
        min_possible_rest = remaining_slots * min_count
        max_possible_rest = remaining_slots * max_count

        for v in candidates:
            new_sum = current_sum + v
            # 剪枝 1: 新和 + 最小剩余 > total 则后面更大，break
            if new_sum + min_possible_rest > total:
                break  # candidates 已排序
            # 剪枝 2: 新和 + 最大剩余 < total 则继续尝试更大 v
            if new_sum + max_possible_rest < total:
                continue
            # 剪枝 3: 最后一个差值需在范围
            # 不先算最后一个 (需要递归)
            partial.append(v)
            yield from backtrack(i + 1, new_sum, partial)
            partial.pop()
            if max_results is not None and collected >= max_results:
                return

    candidate_set = set(candidates)
    collected = 0

    if as_list:
        results = []
        for combo in backtrack(0, 0, []):
            results.append(combo)
            if max_results is not None and len(results) >= max_results:
                break
        return results
    else:
        # 返回生成器
        def gen():
            for combo in backtrack(0, 0, []):
                yield combo
                if max_results is not None and collected >= max_results:
                    break
        return gen()

def sample_combinations(total: int,
                        resolution: int,
                        deviation: int = 1,
                        sample_size: int = 100,
                        random_state: Optional[int] = None,
                        max_attempt: int = 1_000_000) -> List[Tuple[int,int,int,int,int]]:
    """
    随机采样满足条件的组合（不保证完全均匀）。
    随机策略：
      - 在候选集合上随机选前4个（带剪枝重试），第5个由剩余自动确定。
      - 统计去重，直到达到 sample_size 或达到 max_attempt 次尝试。
    """
    if random_state is not None:
        random.seed(random_state)
    candidates = build_candidates(total, resolution, deviation)
    candidate_set = set(candidates)
    min_count = ceil(total * 0.05)
    max_count = floor(total * 0.35)

    results = set()
    attempts = 0

    # 预计算用于快速剪枝的 min/max
    min_count5 = min_count
    max_count5 = max_count

    while len(results) < sample_size and attempts < max_attempt:
        attempts += 1
        pick = []
        current_sum = 0
        feasible = True
        for i in range(4):  # 先挑前4个
            remaining_slots = 5 - (i + 1)
            min_possible_rest = remaining_slots * min_count
            max_possible_rest = remaining_slots * max_count
            # 建立当前可行值集合
            feasible_vals = []
            for v in candidates:
                new_sum = current_sum + v
                if new_sum + min_possible_rest > total:
                    break  # 后面更大，无需继续
                if new_sum + max_possible_rest < total:
                    continue
                feasible_vals.append(v)
            if not feasible_vals:
                feasible = False
                break
            v = random.choice(feasible_vals)
            pick.append(v)
            current_sum += v
        if not feasible:
            continue
        last = total - current_sum
        if last in candidate_set and min_count5 <= last <= max_count5:
            combo = tuple(pick + [last])
            results.add(combo)

    return list(results)

def draw_distributions(ratios):
    el1s, el2s, el3s, el4s, el5s = zip(*ratios)
    el1s = list(el1s)
    el2s = list(el2s)
    el3s = list(el3s)
    el4s = list(el4s)
    el5s = list(el5s)
    length = len(el1s)
    df = pd.DataFrame({'Group': ['Au'] * length + ['Cu'] * length + ['Pd'] * length + ['Pt'] * length + ['Ir'] * length,
                       'Value': np.concatenate([el1s, el2s, el3s, el4s, el5s])})
    plt.figure(figsize=(20, 6))
    sns.violinplot(data=df, x='Group', y='Value', palette='Set3')
    # sns.violinplot(data=df, x='Group', y='Value')
    # plt.title(f'The {idx}th recommended ratio distribution, from file: recommend_perf_{0}.csv')
    plt.title(f'The random ratio distribution')
    plt.xlabel('Metal')
    plt.ylabel('Ratio')

    # 添加数据点
    sns.stripplot(data=df, x='Group', y='Value', color='red', alpha=0.3)
    # plt.ylim(0, 0.4)

    plt.show()



# 示例用法
if __name__ == "__main__":
    total = 768
    resolution = 12
    all_combos = enumerate_combinations(total, resolution, deviation=1, max_results=50)
    print(f"all_combos: {len(all_combos)}")
    print("示例前 5 个组合:", all_combos[:5])
    sampled = sample_combinations(total, resolution, deviation=1, sample_size=10, random_state=42)
    print("随机采样 10 个组合:", sampled)
    draw_distributions(all_combos)
