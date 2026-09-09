import random
import numpy as np
import pandas as pd
from typing import List, Tuple
from deap import base, creator, tools, algorithms
import torch
import os
import json

from cuspy import ConfigUtils
from her_design_v2.data_model_utils import DataModelUtils

import warnings
from sklearn.exceptions import DataConversionWarning
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

class GeneticAlgorithmOptimizer:
    """
    遗传算法优化器，用于优化五种元素(Ir, Mn, Cr, Fe, Cu)的配比
    约束条件：
    - 每个元素个数在5到35之间
    - 五个元素总和为100
    - 目标：获得8组性质小的配比，保证多样性
    """
    
    def __init__(self, config, idx, population_size=400, n_generations=350, crossover_prob=0.75,
                 mutation_prob=0.2, tournament_size=3, elite_size=5):
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.element_names = config.elements
        self.min_value = 5
        self.max_value = 35
        self.total_sum = 100

        self.config = config
        self.idx = idx
        
        # 初始化DEAP工具箱
        self._setup_deap()
        
        # 尝试加载已训练的ML模型用于性能预测
        self.ml_model = DataModelUtils.load_theo_exp_model(config, idx+1, idx)

        prev_theo = DataModelUtils.load_prev_theo_data_as_df(self.config, idx)
        self.prev_ratios = prev_theo[self.config.elements].values
        self.prev_ratios = self.prev_ratios * 100
        # self.prev_ratios = np.rint(self.prev_ratios).astype(int)
        print("Initialization done")

    def _setup_deap(self):
        """设置DEAP遗传算法框架"""
        # 创建最小化目标的适应度类
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMin)
        
        self.toolbox = base.Toolbox()
        
        # 注册遗传算法操作
        self.toolbox.register("individual", self._create_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self._evaluate_fitness)
        self.toolbox.register("mate", self._crossover)
        self.toolbox.register("mutate", self._mutate)
        self.toolbox.register("select", tools.selTournament, tournsize=self.tournament_size)
    
    def _create_individual(self):
        """创建一个满足约束的个体"""
        # 使用类似Dirichlet采样的方法生成满足约束的个体
        individual = [self.min_value] * 5  # 首先给每个元素最小值
        remaining = self.total_sum - 5 * self.min_value  # 剩余需要分配的量
        
        # 随机分配剩余的量
        for i in range(4):  # 前4个元素
            if remaining <= 0:
                break
            max_additional = min(remaining, self.max_value - individual[i])
            if max_additional > 0:
                additional = random.randint(0, max_additional)
                individual[i] += additional
                remaining -= additional
        
        # 最后一个元素获得剩余的所有量
        individual[4] += remaining
        
        # 确保最后一个元素不超过最大值
        if individual[4] > self.max_value:
            # 重新分配超出的部分
            excess = individual[4] - self.max_value
            individual[4] = self.max_value
            
            # 将excess重新分配给其他元素
            attempts = 0
            while excess > 0 and attempts < 100:
                idx = random.randint(0, 3)
                if individual[idx] < self.max_value:
                    transfer = min(excess, self.max_value - individual[idx])
                    individual[idx] += transfer
                    excess -= transfer
                attempts += 1
        
        # 最终调整以确保总和为100
        current_sum = sum(individual)
        if current_sum != self.total_sum:
            diff = self.total_sum - current_sum
            # 随机选择一个元素进行调整
            for _ in range(abs(diff)):
                idx = random.randint(0, 4)
                if diff > 0 and individual[idx] < self.max_value:
                    individual[idx] += 1
                    diff -= 1
                elif diff < 0 and individual[idx] > self.min_value:
                    individual[idx] -= 1
                    diff += 1
        
        # 随机打乱顺序增加多样性
        random.shuffle(individual)
        
        return creator.Individual(individual)
    
    def _predict_performance(self, individual):
        """预测个体的性能值（越小越好）"""
        if self.ml_model is not None:
            try:
                # 将个体转换为适合模型输入的格式
                # 假设模型需要归一化的输入 (0-1范围)
                input_tensor = np.array([individual]) / 100.0

                with torch.no_grad():
                    prediction = self.ml_model.predict(input_tensor)
                    if isinstance(prediction, torch.Tensor):
                        return float(prediction.item())
                    else:
                        return float(prediction[0])
            except Exception as e:
                print(f"ML模型预测失败: {e}")
                # 如果模型预测失败，使用简单函数
                return self._simple_performance_function(individual)
        else:
            # 使用简单的性能函数
            return self._simple_performance_function(individual)
    
    def _simple_performance_function(self, individual):
        """简单的性能评估函数（当ML模型不可用时）"""
        # 基于经验的简单评估函数
        # 假设某些元素配比更优
        ir, mn, cr, fe, cu = individual
        
        # 简单的目标函数：倾向于某些比例
        # 这里可以根据实际化学知识调整
        penalty = 0
        
        # 倾向于平衡的配比
        avg = sum(individual) / len(individual)
        variance = sum((x - avg) ** 2 for x in individual) / len(individual)
        penalty += variance * 0.01
        
        # 特定元素的权重（可根据实际情况调整）
        weights = [0.3, 0.2, 0.15, 0.2, 0.15]  # Ir, Mn, Cr, Fe, Cu的权重
        weighted_sum = sum(w * x for w, x in zip(weights, individual))
        
        # 目标是最小化加权和
        return weighted_sum + penalty
    
    def _evaluate_fitness(self, individual):
        """评估个体适应度"""
        # 检查约束条件
        if not self._is_valid_individual(individual):
            return (float('inf'),)  # 不满足约束的个体给予最大惩罚
        
        performance = self._predict_performance(individual)
        return (performance,)
    
    def _is_valid_individual(self, individual):
        """检查个体是否满足约束条件"""
        if len(individual) != 5:
            return False
        
        if sum(individual) != self.total_sum:
            return False
        
        for value in individual:
            if value < self.min_value or value > self.max_value:
                return False
        
        return True
    
    def _crossover(self, ind1, ind2):
        """交叉操作"""
        if random.random() > self.crossover_prob:
            return ind1, ind2
        
        # 创建新的后代
        child1 = creator.Individual(ind1[:])
        child2 = creator.Individual(ind2[:])
        
        # 单点交叉
        crossover_point = random.randint(1, 4)
        
        # 执行交叉
        child1[crossover_point:], child2[crossover_point:] = child2[crossover_point:], child1[crossover_point:]
        
        # 修复约束
        child1 = self._repair_individual(child1)
        child2 = self._repair_individual(child2)
        
        return child1, child2
    
    def _mutate(self, individual):
        """变异操作"""
        if random.random() > self.mutation_prob:
            return individual,
        
        individual = creator.Individual(individual[:])
        
        # 随机选择两个不同的位置进行变异
        idx1, idx2 = random.sample(range(5), 2)
        
        # 在两个位置之间转移一定数量
        max_transfer = min(individual[idx1] - self.min_value, 
                          self.max_value - individual[idx2])
        
        if max_transfer > 0:
            transfer = random.randint(1, min(max_transfer, 5))
            individual[idx1] -= transfer
            individual[idx2] += transfer
        
        # 确保个体仍然有效
        individual = self._repair_individual(individual)
        
        return individual,
    
    def _repair_individual(self, individual):
        """修复个体以满足约束条件"""
        individual = creator.Individual([max(self.min_value, min(self.max_value, x)) for x in individual])
        
        # 调整总和
        current_sum = sum(individual)
        diff = self.total_sum - current_sum
        
        attempts = 0
        while diff != 0 and attempts < 100:
            if diff > 0:
                # 需要增加
                idx = random.randint(0, 4)
                if individual[idx] < self.max_value:
                    add_amount = min(diff, self.max_value - individual[idx])
                    individual[idx] += add_amount
                    diff -= add_amount
            else:
                # 需要减少
                idx = random.randint(0, 4)
                if individual[idx] > self.min_value:
                    sub_amount = min(-diff, individual[idx] - self.min_value)
                    individual[idx] -= sub_amount
                    diff += sub_amount
            attempts += 1
        
        return individual
    
    def _calculate_diversity(self, population):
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
    
    def optimize(self):
        """运行遗传算法优化"""
        print("开始遗传算法优化...")
        
        # 创建初始种群
        population = self.toolbox.population(n=self.population_size)
        
        # 统计信息
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("min", np.min)
        stats.register("max", np.max)
        
        # 记录最优解的历史
        hof = tools.HallOfFame(self.elite_size)
        
        # 运行遗传算法
        population, logbook = algorithms.eaSimple(
            population, self.toolbox, 
            cxpb=self.crossover_prob, 
            mutpb=self.mutation_prob, 
            ngen=self.n_generations,
            stats=stats,
            halloffame=hof,
            verbose=True
        )
        
        print("优化完成!")
        
        # 获取最优的8个解，确保多样性
        best_solutions = self._select_diverse_solutions(population + list(hof), 100)

        res = {el: [] for el in self.config.elements}
        # print(res)
        for i, el in enumerate(self.config.elements):
            # print(el)
            for n in range(len(best_solutions)):
                res[el].append(f"0.{best_solutions[n][i]}")
        res_df = pd.DataFrame(res)
        res_df.to_csv(self.config.ratios_for_theo_fp.replace('[ITER]', str(self.idx + 1)), index=False)
        
        return best_solutions, logbook
    
    def _select_diverse_solutions(self, population, n_solutions):
        """从种群中选择多样化的解"""
        # 首先按适应度排序
        population.sort(key=lambda x: x.fitness.values[0])
        
        # if len(population) <= n_solutions:
        #     return population[:n_solutions]
        
        # 选择最优解
        selected = [population[0]]
        remaining = population[1:]

        print(f"all ratios: {len(remaining)}")
        print(f"example: {remaining[0]}")
        
        # 贪心选择剩余解，优化多样性
        while len(selected) < n_solutions and remaining:
            best_candidate = None
            best_diversity_score = -1
            
            for candidate in remaining:
                if any([all([abs(r - c) < 0.02 for r, c in zip(ratios, candidate)]) for ratios in self.prev_ratios]):
                    continue

                # 计算与已选解的平均距离
                distances = [np.linalg.norm(np.array(candidate) - np.array(selected_ind)) 
                           for selected_ind in selected]
                avg_distance = np.mean(distances)
                min_distance = np.min(distances)

                if min_distance < 1:
                    remaining.remove(candidate)
                    continue
                
                # 结合适应度和多样性
                fitness_score = 1.0 / (1.0 + candidate.fitness.values[0])  # 适应度越小越好
                diversity_score = avg_distance
                combined_score = 0.3 * fitness_score + 0.7 * diversity_score
                
                if combined_score > best_diversity_score:
                    best_diversity_score = combined_score
                    best_candidate = candidate
            
            if best_candidate:
                selected.append(best_candidate)
                remaining.remove(best_candidate)
        
        return selected


if __name__ == "__main__":
    conf = ConfigUtils.load_config('../config_v2.json').her_genetic_config
    opt = GeneticAlgorithmOptimizer(conf, 1)
    opt.optimize()