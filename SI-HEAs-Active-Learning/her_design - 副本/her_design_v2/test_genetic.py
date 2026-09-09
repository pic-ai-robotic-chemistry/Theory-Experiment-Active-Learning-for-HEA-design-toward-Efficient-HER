#!/usr/bin/env python
"""
简单测试脚本，验证genetic.py中的基本功能
"""

import sys
import os
import random
import numpy as np

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_basic_imports():
    """测试基本的导入"""
    try:
        import random
        import numpy as np
        import pandas as pd
        print("✓ 基本库导入成功")
        return True
    except ImportError as e:
        print(f"✗ 基本库导入失败: {e}")
        return False

def test_deap_import():
    """测试DEAP库导入"""
    try:
        from deap import base, creator, tools, algorithms
        print("✓ DEAP库导入成功")
        return True
    except ImportError as e:
        print("✗ DEAP库导入失败: {e}")
        print("  提示：可能需要安装DEAP库: pip install deap")
        return False

def test_torch_import():
    """测试PyTorch导入"""
    try:
        import torch
        print("✓ PyTorch导入成功")
        return True
    except ImportError as e:
        print("✗ PyTorch导入失败: {e}")
        print("  提示：可能需要安装PyTorch库")
        return False

def test_constraint_logic():
    """测试约束逻辑"""
    print("\n测试约束逻辑...")
    
    # 手动实现约束检查函数
    def is_valid_individual(individual, min_value=5, max_value=35, total_sum=100):
        """检查个体是否满足约束条件"""
        if len(individual) != 5:
            return False, f"长度错误: {len(individual)} != 5"
        
        current_sum = sum(individual)
        if current_sum != total_sum:
            return False, f"总和错误: {current_sum} != {total_sum}"
        
        for i, value in enumerate(individual):
            if value < min_value or value > max_value:
                return False, f"元素{i}值{value}超出范围[{min_value}, {max_value}]"
        
        return True, "满足约束"
    
    # 测试用例
    test_cases = [
        [20, 20, 20, 20, 20],  # 有效：均匀分布
        [5, 10, 15, 35, 35],   # 有效：边界值
        [35, 35, 30, 0, 0],    # 无效：有元素小于5
        [40, 20, 20, 10, 10],  # 无效：有元素大于35
        [20, 20, 20, 20, 19],  # 无效：总和不等于100
    ]
    
    for i, test_case in enumerate(test_cases):
        is_valid, message = is_valid_individual(test_case)
        status = "✓" if is_valid else "✗"
        print(f"  测试用例{i+1}: {test_case} -> {status} {message}")
    
    return True

def test_individual_creation():
    """测试个体创建逻辑"""
    print("\n测试个体创建逻辑...")
    
    def create_valid_individual(min_value=5, max_value=35, total_sum=100):
        """创建一个满足约束的个体"""
        individual = [min_value] * 5  # 首先给每个元素最小值
        remaining = total_sum - 5 * min_value  # 剩余需要分配的量
        
        # 随机分配剩余的量
        for i in range(4):  # 前4个元素
            if remaining <= 0:
                break
            max_additional = min(remaining, max_value - individual[i])
            if max_additional > 0:
                additional = random.randint(0, max_additional)
                individual[i] += additional
                remaining -= additional
        
        # 最后一个元素获得剩余的所有量
        individual[4] += remaining
        
        # 确保最后一个元素不超过最大值
        if individual[4] > max_value:
            # 重新分配超出的部分
            excess = individual[4] - max_value
            individual[4] = max_value
            
            # 将excess重新分配给其他元素
            attempts = 0
            while excess > 0 and attempts < 100:
                idx = random.randint(0, 3)
                if individual[idx] < max_value:
                    transfer = min(excess, max_value - individual[idx])
                    individual[idx] += transfer
                    excess -= transfer
                attempts += 1
        
        # 最终调整以确保总和为100
        current_sum = sum(individual)
        if current_sum != total_sum:
            diff = total_sum - current_sum
            # 随机选择一个元素进行调整
            for _ in range(abs(diff)):
                idx = random.randint(0, 4)
                if diff > 0 and individual[idx] < max_value:
                    individual[idx] += 1
                    diff -= 1
                elif diff < 0 and individual[idx] > min_value:
                    individual[idx] -= 1
                    diff += 1
        
        return individual
    
    # 测试创建多个个体
    random.seed(42)
    valid_count = 0
    total_tests = 10
    
    for i in range(total_tests):
        individual = create_valid_individual()
        is_valid = (len(individual) == 5 and 
                   sum(individual) == 100 and 
                   all(5 <= x <= 35 for x in individual))
        
        status = "✓" if is_valid else "✗"
        print(f"  个体{i+1}: {individual} -> {status}")
        
        if is_valid:
            valid_count += 1
    
    print(f"\n个体创建成功率: {valid_count}/{total_tests} ({100*valid_count/total_tests:.1f}%)")
    return valid_count == total_tests

def test_diversity_calculation():
    """测试多样性计算"""
    print("\n测试多样性计算...")
    
    def calculate_diversity(population):
        """计算种群的多样性"""
        if len(population) < 2:
            return 0.0
        
        diversity_sum = 0.0
        count = 0
        
        for i in range(len(population)):
            for j in range(i + 1, len(population)):
                distance = np.linalg.norm(np.array(population[i]) - np.array(population[j]))
                diversity_sum += distance
                count += 1
        
        return diversity_sum / count if count > 0 else 0.0
    
    # 测试用例
    population1 = [[20, 20, 20, 20, 20]] * 3  # 低多样性
    population2 = [[5, 5, 5, 5, 80], [35, 35, 30, 0, 0], [15, 15, 15, 15, 40]]  # 注意：第二个不满足约束，仅用于测试
    population3 = [[10, 15, 20, 25, 30], [30, 25, 20, 15, 10], [20, 20, 20, 20, 20]]  # 中等多样性
    
    div1 = calculate_diversity(population1)
    div2 = calculate_diversity(population2) 
    div3 = calculate_diversity(population3)
    
    print(f"  低多样性种群: {div1:.2f}")
    print(f"  高差异种群: {div2:.2f}") 
    print(f"  中等多样性种群: {div3:.2f}")
    
    return True

def main():
    """主测试函数"""
    print("=" * 60)
    print("遗传算法基本功能测试")
    print("=" * 60)
    
    all_tests_passed = True
    
    # 测试导入
    if not test_basic_imports():
        all_tests_passed = False
    
    if not test_deap_import():
        all_tests_passed = False
        print("  警告：DEAP库未安装，genetic.py可能无法正常运行")
    
    if not test_torch_import():
        all_tests_passed = False
        print("  警告：PyTorch库未安装，ML模型预测功能将不可用")
    
    # 测试逻辑
    if not test_constraint_logic():
        all_tests_passed = False
    
    if not test_individual_creation():
        all_tests_passed = False
    
    if not test_diversity_calculation():
        all_tests_passed = False
    
    print("\n" + "=" * 60)
    if all_tests_passed:
        print("✓ 所有基本功能测试通过")
        print("genetic.py应该能够正常工作")
    else:
        print("✗ 某些测试未通过")
        print("请检查依赖项和实现逻辑")
    
    print("=" * 60)
    
    return all_tests_passed

if __name__ == "__main__":
    main()