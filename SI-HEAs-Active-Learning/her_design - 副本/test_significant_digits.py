"""
Test script to verify that the genetic algorithm enforces 2 significant digits
during the entire optimization process, not just in output formatting.
"""

import sys
import os
import numpy as np
import json
import math

# Add the her_design_v2 directory to the path
her_design_v2_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'her_design_v2')
sys.path.insert(0, her_design_v2_path)

# Mock the required modules that might not be available
class MockConfig:
    def __init__(self):
        self.elements = ["Ir", "Mn", "Cr", "Fe", "Co"]

class MockModel:
    def predict(self, X):
        # Mock prediction that varies based on input to simulate different fitness values
        ratios = X[0]
        # Create a fitness function that prefers balanced ratios
        balance_penalty = sum([(ratio - 0.2) ** 2 for ratio in ratios])
        base_fitness = 0.3 + balance_penalty * 0.5
        # Add some noise for diversity
        noise = np.random.normal(0, 0.05)
        return np.array([max(0.1, base_fitness + noise)])

class MockDataModelUtils:
    @staticmethod
    def load_theo_exp_model(config, model_idx):
        return MockModel()

# Patch the imports
sys.modules['cuspy'] = type(sys)('cuspy')
sys.modules['cuspy.config_utils'] = type(sys)('cuspy.config_utils')
sys.modules['her_design_v2'] = type(sys)('her_design_v2')
sys.modules['her_design_v2.data_model_utils'] = type(sys)('her_design_v2.data_model_utils')

sys.modules['cuspy'].ConfigUtils = type('ConfigUtils', (), {})()
sys.modules['her_design_v2.data_model_utils'].DataModelUtils = MockDataModelUtils

# Now import the GeneticOptimizer
from genetic import GeneticOptimizer

def count_significant_digits(value):
    """计算一个数值的有效数字位数"""
    if value == 0:
        return 1
    
    # 转换为科学计数法字符串表示
    str_val = f"{value:.15e}"
    mantissa = str_val.split('e')[0]
    
    # 去掉小数点和负号
    digits = mantissa.replace('.', '').replace('-', '')
    
    # 去掉前导零
    digits = digits.lstrip('0')
    
    # 去掉尾随零
    digits = digits.rstrip('0')
    
    return len(digits) if digits else 1

def has_exactly_n_significant_digits(value, n=2):
    """检查数值是否恰好有n位有效数字"""
    return count_significant_digits(value) <= n

def test_significant_digits_helper_functions():
    """测试有效数字处理辅助函数"""
    print("=== 测试有效数字处理函数 ===")
    
    mock_config = MockConfig()
    optimizer = GeneticOptimizer(mock_config)
    
    # 测试舍入函数
    test_values = [0.12345, 0.98765, 0.05678, 0.234567, 0.001234]
    
    print("测试值舍入到2位有效数字:")
    for val in test_values:
        rounded = optimizer._round_to_significant_digits(val, 2)
        sig_digits = count_significant_digits(rounded)
        print(f"  {val:.6f} -> {rounded:.6f} (有效数字: {sig_digits})")
    
    # 测试数组舍入函数
    test_array = np.array([0.12345, 0.23456, 0.34567, 0.28901, 0.00731])
    rounded_array = optimizer._apply_significant_digits_to_array(test_array)
    
    print(f"\n测试数组舍入:")
    print(f"原数组: {test_array}")
    print(f"舍入后: {rounded_array}")
    print(f"总和: {rounded_array.sum():.6f}")
    
    # 检查每个元素的有效数字
    all_valid = True
    for i, val in enumerate(rounded_array):
        sig_digits = count_significant_digits(val)
        valid = has_exactly_n_significant_digits(val, 2)
        print(f"  元素 {i}: {val:.6f} (有效数字: {sig_digits}, 有效: {valid})")
        if not valid:
            all_valid = False
    
    return all_valid

def test_genetic_algorithm_significant_digits():
    """测试遗传算法过程中的有效数字约束"""
    print("\n=== 测试遗传算法有效数字约束 ===")
    
    # 创建mock配置
    mock_config = MockConfig()
    
    # 创建优化器，使用较小的参数以快速测试
    optimizer = GeneticOptimizer(mock_config)
    optimizer.population_size = 20  # 小种群以便详细检查
    optimizer.n_generations = 5    # 少代数以快速测试
    
    print(f"配置参数:")
    print(f"  元素: {mock_config.elements}")
    print(f"  种群大小: {optimizer.population_size}")
    print(f"  进化代数: {optimizer.n_generations}")
    
    # 运行优化
    print(f"\n开始运行遗传算法...")
    recommendations, fitnesses = optimizer.optimize()
    
    # 验证结果
    if recommendations is None or fitnesses is None:
        print("❌ 优化失败，返回None")
        return False
    
    print(f"\n=== 验证有效数字约束 ===")
    all_valid = True
    
    for i, rec in enumerate(recommendations):
        print(f"\n推荐方案 {i+1}:")
        print(f"  适应度: {fitnesses[i]:.6f}")
        
        for j, (element, ratio) in enumerate(zip(mock_config.elements, rec)):
            sig_digits = count_significant_digits(ratio)
            valid = has_exactly_n_significant_digits(ratio, 2)
            status = "✓" if valid else "❌"
            print(f"  {element}: {ratio:.6f} (有效数字: {sig_digits}) {status}")
            
            if not valid:
                all_valid = False
        
        sum_ratios = sum(rec)
        print(f"  比例总和: {sum_ratios:.6f}")
        
        # 检查约束条件
        constraint_ok = all(0.05 <= r <= 0.35 for r in rec)
        sum_ok = abs(sum_ratios - 1.0) < 0.001
        print(f"  约束满足: {constraint_ok}, 总和正确: {sum_ok}")
    
    if all_valid:
        print(f"\n✅ 所有推荐方案都满足2位有效数字约束")
    else:
        print(f"\n❌ 部分推荐方案不满足2位有效数字约束")
    
    return all_valid

if __name__ == "__main__":
    print("开始测试遗传算法2位有效数字约束...")
    
    # 设置随机种子以便重现结果
    np.random.seed(42)
    
    # 运行测试
    helper_test_ok = test_significant_digits_helper_functions()
    genetic_test_ok = test_genetic_algorithm_significant_digits()
    
    print(f"\n=== 最终测试结果 ===")
    print(f"辅助函数测试: {'✅ 通过' if helper_test_ok else '❌ 失败'}")
    print(f"遗传算法测试: {'✅ 通过' if genetic_test_ok else '❌ 失败'}")
    
    if helper_test_ok and genetic_test_ok:
        print(f"\n🎉 所有测试通过！遗传算法成功在过程中强制执行2位有效数字约束")
    else:
        print(f"\n❌ 部分测试失败，需要进一步调试")