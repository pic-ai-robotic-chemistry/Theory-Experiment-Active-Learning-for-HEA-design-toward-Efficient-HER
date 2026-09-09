"""
Simple verification script to test the 2 significant digits implementation
"""
import math

def round_to_significant_digits(value, digits=2):
    """将数值舍入到指定的有效数字位数"""
    if value == 0:
        return 0.0
    return round(value, -int(math.floor(math.log10(abs(value)))) + (digits - 1))

def test_significant_digits():
    """测试2位有效数字舍入功能"""
    print("=== 测试2位有效数字舍入功能 ===")
    
    test_values = [
        0.12345,   # 应该变成 0.12
        0.23456,   # 应该变成 0.23
        0.05678,   # 应该变成 0.057
        0.234567,  # 应该变成 0.23
        0.001234,  # 应该变成 0.0012
        0.9876,    # 应该变成 0.99
        0.0987     # 应该变成 0.099
    ]
    
    print("原值 -> 2位有效数字")
    for val in test_values:
        rounded = round_to_significant_digits(val, 2)
        print(f"{val:.6f} -> {rounded:.6f}")
    
    # 测试典型的元素比例值
    print("\n测试典型元素比例值:")
    ratios = [0.18049, 0.21210, 0.22181, 0.18505, 0.20055]
    rounded_ratios = [round_to_significant_digits(r, 2) for r in ratios]
    
    print(f"原比例: {ratios}")
    print(f"舍入后: {rounded_ratios}")
    print(f"原总和: {sum(ratios):.6f}")
    print(f"舍入总和: {sum(rounded_ratios):.6f}")
    
    # 重新归一化
    total = sum(rounded_ratios)
    normalized = [r/total for r in rounded_ratios]
    final_rounded = [round_to_significant_digits(r, 2) for r in normalized]
    
    print(f"归一化后: {normalized}")
    print(f"最终舍入: {final_rounded}")
    print(f"最终总和: {sum(final_rounded):.6f}")

if __name__ == "__main__":
    test_significant_digits()