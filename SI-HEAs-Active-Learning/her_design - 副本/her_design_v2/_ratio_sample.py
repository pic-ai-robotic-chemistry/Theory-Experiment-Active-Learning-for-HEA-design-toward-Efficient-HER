
import itertools

import math
import numpy as np
import random

import pandas as pd


class RatioSample:

    @classmethod
    def sample_all(cls, tot_num: int, min_gap_num: int, min_ratio: float, max_ratio: float, min_num: int=None, max_num: int=None):
        min_num = math.ceil(tot_num * min_ratio) if min_num is None else min_num
        max_num = math.floor(tot_num * max_ratio) if max_num is None else max_num
        print(f"min_num: {min_num}, max_num: {max_num}")
        grids = list(range(min_num, max_num + 1, min_gap_num))
        all_ratios = []
        for ratio in itertools.product(grids, repeat=5):
            if sum(ratio) == tot_num:
                if all([min_ratio*tot_num <= r <= max_ratio*tot_num for r in ratio]):
                    print(f"{ratio} - {[round(r / tot_num, 2) for r in ratio]}")
                    all_ratios.append(ratio)
        print(f"all_ratios: {len(all_ratios)}")
        return all_ratios


    @classmethod
    def sample_one(cls, tot_num: int, min_gap_num: int, min_ratio: float, max_ratio: float):
        min_num = math.ceil(tot_num * min_ratio)
        max_num = math.floor(tot_num * max_ratio)
        print(f"min_num: {min_num}, max_num: {max_num}")
        grids = list(range(min_num, max_num+1, min_gap_num))
        nums = []
        res_num = tot_num
        for i in range(5):
            res_min_num = min_num * (5-i-1)
            res_max_num = max_num * (5-i-1)
            min_v = max(min_num, res_num - res_max_num)
            max_v = min(max_num, res_num - res_min_num)
            sel_grids = [g for g in grids if min_v <= g <= max_v]
            n = random.choice(sel_grids)
            res_num -= n
            if n < min_num or n > max_num:
                raise ValueError(f'Error n: {n}')
            nums.append(n)
        return nums

    @classmethod
    def sample_many(cls, num_ratios: int, tot_num: int, min_gap_num: int, min_ratio: float, max_ratio: float):
        ratios = []
        while True:
            ratio = cls.sample_one_any(tot_num, min_gap_num, min_ratio, max_ratio)
            if any([all([r1 == r2 for r1, r2 in zip(ratio, ratio2)]) for ratio2 in ratios]):
                print(f"[{len(ratios)}] ratio is duplicated: {ratio}")
                continue
            else:
                print(f"{ratio} \t {[round(r/tot_num, 2) for r in ratio]}")
                ratios.append(ratio)
            if len(ratios) == num_ratios:
                break

    @classmethod
    def sample_one_any(cls, tot_num: int, min_gap_num: int, min_ratio: float, max_ratio: float):
        min_num = math.ceil(tot_num * min_ratio)
        max_num = math.floor(tot_num * max_ratio)
        print(f"min_num: {min_num}, max_num: {max_num}")
        nums = []
        res_num = tot_num
        for i in range(5):
            res_min_num = min_num * (5 - i - 1)
            res_max_num = max_num * (5 - i - 1)
            min_v = max(min_num, res_num - res_max_num)
            max_v = min(max_num, res_num - res_min_num)
            n = random.choice(list(range(min_v, max_v + 1, 1)))
            res_num -= n
            if n < min_num or n > max_num:
                raise ValueError(f'Error n: {n}')
            nums.append(n)
        return nums

    @classmethod
    def sample_all_any(cls):
        grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
        grid = [0.05, 0.11, 0.17, 0.23, 0.29, 0.35]
        res_ratios = []
        for ratio in itertools.product(grid, repeat=5):
            if abs(sum(ratio) - 1) <= 0.03:
                print(ratio)
                res_ratios.append(ratio)
        print(f"all_ratios: {len(res_ratios)}")

if __name__ == '__main__':
    # res = RatioSample.sample_one(45, 3, 0.05, 0.35)
    # print(res)
    # RatioSample.sample_many(100, 768, 12, 0.05, 0.35)
    # RatioSample.sample_all(1000, 75, 0.05, 0.35, min_num = 50, max_num= 350)
    RatioSample.sample_all_any()
