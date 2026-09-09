"""
Test script for the modified genetic algorithm that returns 8 diverse recommendations
This script verifies that the system provides diverse recommendations with good performance
"""

import sys
import os
import numpy as np
import json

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
        # Use a simple function that creates some variation in fitness
        ratios = X[0]
        # Create a fitness function that prefers balanced ratios
        balance_penalty = sum([(ratio - 0.2) ** 2 for ratio in ratios])
        base_fitness = 0.3 + balance_penalty * 0.5
        # Add some noise for diversity
        noise = np.random.normal(0, 0.05)
        return np.array([max(0.1, base_fitness + noise)])  # Ensure positive fitness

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

def calculate_diversity_metrics(recommendations):
    """计算推荐方案的多样性指标"""
    n_rec = len(recommendations)
    if n_rec < 2:
        return 0.0, 0.0, 0.0
    
    distances = []
    for i in range(n_rec):
        for j in range(i + 1, n_rec):
            # 计算欧几里得距离
            distance = np.sqrt(sum((recommendations[i][k] - recommendations[j][k]) ** 2 
                                 for k in range(len(recommendations[i]))))
            distances.append(distance)
    
    min_distance = min(distances)
    max_distance = max(distances)
    avg_distance = np.mean(distances)
    
    return min_distance, max_distance, avg_distance

def validate_recommendations(recommendations, fitnesses, elements):
    """验证推荐方案的有效性"""
    print(f"\n=== 推荐方案验证 ===")
    print(f"推荐方案数量: {len(recommendations)}")
    
    # 检查约束条件
    constraint_violations = 0
    for i, rec in enumerate(recommendations):
        sum_ratios = sum(rec)
        if abs(sum_ratios - 1.0) > 0.001:
            print(f"警告: 推荐方案 {i+1} 比例总和不等于1: {sum_ratios:.4f}")
            constraint_violations += 1
        
        for j, ratio in enumerate(rec):
            if ratio < 0.05 or ratio > 0.35:
                print(f"警告: 推荐方案 {i+1} 元素 {elements[j]} 比例超出约束: {ratio:.4f}")
                constraint_violations += 1
    
    print(f"约束条件违反数量: {constraint_violations}")
    
    # 计算多样性指标
    min_dist, max_dist, avg_dist = calculate_diversity_metrics(recommendations)
    print(f"\n多样性指标:")
    print(f"  最小距离: {min_dist:.4f}")
    print(f"  最大距离: {max_dist:.4f}")
    print(f"  平均距离: {avg_dist:.4f}")
    
    # 性能指标
    best_fitness = min(fitnesses)
    worst_fitness = max(fitnesses)
    avg_fitness = np.mean(fitnesses)
    print(f"\n性能指标:")
    print(f"  最佳适应度: {best_fitness:.4f}")
    print(f"  最差适应度: {worst_fitness:.4f}")
    print(f"  平均适应度: {avg_fitness:.4f}")
    print(f"  适应度范围: {worst_fitness - best_fitness:.4f}")
    
    return constraint_violations == 0, avg_dist > 0.01  # 基本的验证条件

def test_8_recommendations():
    """测试8个推荐方案功能"""
    try:
        print("=== 测试8个多样化推荐方案功能 ===")
        
        # 创建mock配置
        mock_config = MockConfig()
        
        # 创建优化器，使用较小的参数以快速测试
        optimizer = GeneticOptimizer(mock_config)
        optimizer.population_size = 50  # 减小种群大小以加快测试
        optimizer.n_generations = 20   # 减少代数以加快测试
        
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
        
        if len(recommendations) != 8:
            print(f"❌ 推荐方案数量错误: 期望8个，实际{len(recommendations)}个")
            return False
        
        if len(fitnesses) != 8:
            print(f"❌ 适应度数量错误: 期望8个，实际{len(fitnesses)}个")
            return False
        
        print(f"✓ 成功生成8个推荐方案")
        
        # 详细验证
        constraints_ok, diversity_ok = validate_recommendations(
            recommendations, fitnesses, mock_config.elements
        )
        
        # 测试保存功能
        output_file = "test_8_recommendations_results.json"
        optimizer.save_results(recommendations, fitnesses, output_file)
        
        # 验证保存的文件
        if os.path.exists(output_file):
            with open(output_file, 'r', encoding='utf-8') as f:
                saved_results = json.load(f)
            
            if saved_results.get("summary", {}).get("total_recommendations") == 8:
                print(f"✓ 结果成功保存到 {output_file}")
            else:
                print(f"❌ 保存的结果格式不正确")
                return False
        else:
            print(f"❌ 结果文件未创建")
            return False
        
        # 显示推荐结果摘要
        print(f"\n=== 推荐结果摘要 ===")
        for i, (rec, fitness) in enumerate(zip(recommendations, fitnesses)):
            print(f"推荐 {i+1}: 适应度={fitness:.4f}, 比例={[f'{r:.3f}' for r in rec]}")
        
        success = constraints_ok and diversity_ok
        if success:
            print(f"\n✅ 测试成功！8个多样化推荐方案功能正常工作")
        else:
            print(f"\n❌ 测试失败！存在约束违反或多样性不足")
        
        return success
        
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_diversity_calculation():
    """测试多样性计算功能"""
    print("\n=== 测试多样性计算功能 ===")
    
    mock_config = MockConfig()
    optimizer = GeneticOptimizer(mock_config)
    
    # 测试距离计算
    ind1 = [0.2, 0.2, 0.2, 0.2, 0.2]  # 均匀分布
    ind2 = [0.3, 0.1, 0.2, 0.2, 0.2]  # 稍有不同
    ind3 = [0.1, 0.3, 0.3, 0.15, 0.15]  # 差异较大
    
    dist12 = optimizer._calculate_diversity_distance(ind1, ind2)
    dist13 = optimizer._calculate_diversity_distance(ind1, ind3)
    dist23 = optimizer._calculate_diversity_distance(ind2, ind3)
    
    print(f"距离计算测试:")
    print(f"  ind1 vs ind2: {dist12:.4f}")
    print(f"  ind1 vs ind3: {dist13:.4f}")
    print(f"  ind2 vs ind3: {dist23:.4f}")
    
    # 验证距离计算的合理性
    if dist13 > dist12 and dist13 > 0 and dist12 > 0:
        print("✓ 多样性距离计算正常")
        return True
    else:
        print("❌ 多样性距离计算异常")
        return False

if __name__ == "__main__":
    print("开始测试8个多样化推荐方案功能...")
    
    # 设置随机种子以便重现结果
    np.random.seed(42)
    
    # 运行测试
    diversity_test_ok = test_diversity_calculation()
    main_test_ok = test_8_recommendations()
    
    print(f"\n=== 最终测试结果 ===")
    print(f"多样性计算测试: {'✅ 通过' if diversity_test_ok else '❌ 失败'}")
    print(f"8推荐方案测试: {'✅ 通过' if main_test_ok else '❌ 失败'}")
    
    if diversity_test_ok and main_test_ok:
        print(f"\n🎉 所有测试通过！8个多样化推荐方案功能实现成功")
    else:
        print(f"\n❌ 部分测试失败，需要进一步调试")