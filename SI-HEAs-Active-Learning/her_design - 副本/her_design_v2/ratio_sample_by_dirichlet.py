import numpy as np
import pandas as pd
from cuspy import ConfigUtils

def sample_one_dirichlet_constrained(total=768,
                                     k=5,
                                     lower=39,
                                     upper=268,
                                     alpha=None,
                                     max_retry=1000,
                                     rng=None):
    """
    使用 Dirichlet + 约束裁剪 生成一组满足条件的整数向量。
    返回：长度 k 的列表。
    """
    if rng is None:
        rng = np.random.default_rng()
    if alpha is None:
        alpha = np.ones(k)

    # 预计算
    residual_total = total - k * lower              # R
    max_increment = upper - lower                   # 单个变量最大可增量
    capacity_sum = k * max_increment
    if residual_total < 0:
        raise ValueError("总和小于下界之和，不可行")
    if residual_total > capacity_sum:
        raise ValueError("总和超过上界之和，不可行")

    for _ in range(max_retry):
        # 1. Dirichlet 采样
        p = rng.dirichlet(alpha)
        raw = p * residual_total  # 连续值

        # 2. 下取整 + 分数部分排序补齐
        floors = np.floor(raw).astype(int)
        fractional = raw - floors
        need = residual_total - floors.sum()

        if need > 0:
            # 找出分数部分从大到小的索引，按顺序加 1
            order = np.argsort(-fractional)
            for idx in order[:need]:
                floors[idx] += 1

        r = floors  # 现在 r 的和应为 residual_total

        # 3. 若某些超上限，裁剪并回收
        overflow = r - max_increment
        if np.any(overflow > 0):
            pool = 0
            # 裁剪
            for i in range(k):
                if r[i] > max_increment:
                    pool += r[i] - max_increment
                    r[i] = max_increment

            # 重新分配 pool
            # 策略：循环直到 pool 用完或没有空间
            # 每轮计算剩余空间，按剩余空间比例随机或平均分配
            while pool > 0:
                space = max_increment - r  # 剩余可分配空间
                total_space = space.sum()
                if total_space == 0:
                    # 理论上不应发生（代表容量不足），重新采样
                    break
                # 随机按剩余空间比例分配（可选别的策略）
                alloc_frac = rng.dirichlet(space + 1e-9)  # 避免全 0
                tentative = np.minimum(space, np.floor(alloc_frac * pool + 1e-9).astype(int))
                gain = tentative.sum()
                if gain == 0:
                    # 若本轮没有实际分配，则采用按容量大小顺序填
                    idxs = np.argsort(-space)
                    for i in idxs:
                        if pool == 0:
                            break
                        if space[i] > 0:
                            r[i] += 1
                            pool -= 1
                    continue
                r += tentative
                pool -= gain

            # 若没能成功分配完成 pool（极少发生），则重试
            if pool != 0:
                continue  # 重新采样

        # 4. 构造最终 c
        c = r + lower
        # 最终校验
        gap = 6
        range_list = [(39, 39 + gap),
                      (96 - gap, 96 + gap),
                      (153 - gap, 153 + gap),
                      (210 - gap, 210 + gap),
                      (268 - gap, 268 + gap)]
        range_list = [(5, 10), (15, 25), (30, 35)]
        def is_valid(ratios):
            is_v = True
            for ratio in ratios:
                if not any([start <= ratio <= end for start, end in range_list]):
                    is_v = False
                    break
            return is_v
        if c.sum() == total and np.all(c >= lower) and np.all(c <= upper) and is_valid(c):
            return c.tolist()

    raise RuntimeError("超过最大重试次数，未能生成可行解")

def sample_to_exp(sample_df):
    res_df = pd.DataFrame()
    res_df['Idx'] = list(range(1, len(sample_df) + 1))
    for el in ['Ir', 'Mn', 'Cr', 'Fe', 'Cu']:
        res_df[el] = [f"{round(v, 2)}ml" for v in sample_df[el] / 100]
    return res_df

def sample_many(n=100,
                total=768,
                k=5,
                lower=39,
                upper=268,
                alpha=None,
                seed=None,
                res_fp=None):
    rng = np.random.default_rng(seed)
    results = []
    seen = set()
    attempts = 0
    el1_ratios = []
    el2_ratios = []
    el3_ratios = []
    el4_ratios = []
    el5_ratios = []
    while len(results) < n:
        attempts += 1
        c = sample_one_dirichlet_constrained(total, k, lower, upper, alpha, rng=rng)
        tup = tuple(c)
        # 如果想避免重复，可检查
        if tup not in seen:
            seen.add(tup)
            results.append(c)
            el1_ratios.append(c[0])
            el2_ratios.append(c[1])
            el3_ratios.append(c[2])
            el4_ratios.append(c[3])
            el5_ratios.append(c[4])
    res_df = pd.DataFrame({'Ir': el1_ratios, 'Mn': el2_ratios, 'Cr': el3_ratios,
                           'Fe': el4_ratios, 'Cu': el5_ratios})
    res_df = sample_to_exp(res_df)
    res_df.to_csv(res_fp, index=False, encoding='utf-8')
    return results

if __name__ == "__main__":
    conf = ConfigUtils.load_config('../config_v2.json').her_config
    # 可调 alpha（例如全 1）
    alpha = [1,1,1,1,1]
    combos = sample_many(n=8, total=100, lower=5, upper=35, alpha=alpha, seed=42, res_fp=conf.ratios_for_exp_fp.replace('[ITER]', '1'))
    # combos = sample_many(n=8, total=100, lower=5, upper=35, alpha=alpha, seed=42, res_fp=conf.ratios_for_theo_fp.replace('[ITER]', '1'))
    for i, comb in enumerate(combos, 1):
        print(f"{i:02d}: {comb}  sum={sum(comb)}")
