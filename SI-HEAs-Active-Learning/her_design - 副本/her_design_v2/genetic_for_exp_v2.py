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

    def __init__(self, config, exp_idx, theo_idx, population_size=100, n_generations=200, crossover_prob=0.7,
                 mutation_prob=0.3, tournament_size=3, elite_size=5,
                 diversity_weight=0.3):  # 【修改1】增加多样性权重参数
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.diversity_weight = diversity_weight  # 【修改2】存储多样性权重
        self.element_names = config.elements
        self.min_value = 5
        self.max_value = 35
        self.total_sum = 100

        self.config = config
        self.exp_idx = exp_idx
        self.theo_idx = theo_idx

        # 初始化DEAP工具箱
        self._setup_deap()

        # 尝试加载已训练的ML模型用于性能预测
        self.ml_model = DataModelUtils.load_theo_exp_model(config, exp_idx, theo_idx)

        prev_exp = DataModelUtils.load_previous_exp_data_as_df(self.config, exp_idx)
        self.prev_ratios = prev_exp[self.config.elements].values
        self.prev_ratios = self.prev_ratios * 100
        # self.prev_ratios = np.rint(self.prev_ratios).astype(int)

        # 【修改3】增加种群多样性追踪
        self.diversity_history = []
        self.current_population = None

        print("Initialization done")

    def _setup_deap(self):
        """设置DEAP遗传算法框架"""
        # 【修改4】创建多目标优化的适应度类，包含性能和多样性
        creator.create("FitnessMulti", base.Fitness, weights=(-1.0, 1.0))  # 性能最小化，多样性最大化
        creator.create("Individual", list, fitness=creator.FitnessMulti)

        self.toolbox = base.Toolbox()

        # 注册遗传算法操作
        self.toolbox.register("individual", self._create_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self._evaluate_fitness)
        self.toolbox.register("mate", self._crossover)
        self.toolbox.register("mutate", self._mutate)
        # 【修改5】使用NSGA-II选择算子以处理多目标优化
        self.toolbox.register("select", tools.selNSGA2)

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

    # 【修改6】新增计算个体多样性贡献的方法
    def _calculate_individual_diversity(self, individual, population):
        """计算个体对种群多样性的贡献"""
        if not population or len(population) == 1:
            return 1.0

        distances = []
        for other in population:
            if other != individual:
                distance = np.linalg.norm(np.array(individual) - np.array(other))
                distances.append(distance)

        if not distances:
            return 1.0

        # 返回平均距离作为多样性贡献
        min_dis = np.min(distances)
        if min_dis == 0:
            return float('-inf')
        else:
            return min_dis
        # return np.min(distances)

    def _evaluate_fitness(self, individual):
        """评估个体适应度"""
        # 检查约束条件
        if not self._is_valid_individual(individual):
            return (float('inf'), float('-inf'))  # 【修改7】返回多目标适应度值

        performance = self._predict_performance(individual)

        # 【修改8】计算多样性贡献
        diversity_contribution = 0.0
        if self.current_population:
            diversity_contribution = self._calculate_individual_diversity(individual, self.current_population)

        return (performance, diversity_contribution)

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

    # 【修改9】增强交叉操作，考虑多样性
    def _crossover(self, ind1, ind2):
        """交叉操作"""
        if random.random() > self.crossover_prob:
            return ind1, ind2

        # 创建新的后代
        child1 = creator.Individual(ind1[:])
        child2 = creator.Individual(ind2[:])

        # 【修改10】使用多种交叉策略增加多样性
        crossover_type = random.choice(['single_point', 'uniform', 'arithmetic'])

        if crossover_type == 'single_point':
            # 单点交叉
            crossover_point = random.randint(1, 4)
            child1[crossover_point:], child2[crossover_point:] = child2[crossover_point:], child1[crossover_point:]
        elif crossover_type == 'uniform':
            # 均匀交叉
            for i in range(5):
                if random.random() < 0.5:
                    child1[i], child2[i] = child2[i], child1[i]
        else:  # arithmetic
            # 算术交叉
            alpha = random.random()
            for i in range(5):
                val1 = alpha * ind1[i] + (1 - alpha) * ind2[i]
                val2 = (1 - alpha) * ind1[i] + alpha * ind2[i]
                child1[i] = int(round(val1))
                child2[i] = int(round(val2))

        # 修复约束
        child1 = self._repair_individual(child1)
        child2 = self._repair_individual(child2)

        return child1, child2

    # 【修改11】增强变异操作，增加多样性导向的变异
    def _mutate(self, individual):
        """变异操作"""
        if random.random() > self.mutation_prob:
            return individual,

        individual = creator.Individual(individual[:])

        # 【修改12】使用多种变异策略
        mutation_type = random.choice(['swap', 'gaussian', 'diversity_guided'])

        if mutation_type == 'swap':
            # 原有的交换变异
            idx1, idx2 = random.sample(range(5), 2)
            max_transfer = min(individual[idx1] - self.min_value,
                               self.max_value - individual[idx2])

            if max_transfer > 0:
                transfer = random.randint(1, min(max_transfer, 5))
                individual[idx1] -= transfer
                individual[idx2] += transfer

        elif mutation_type == 'gaussian':
            # 高斯变异
            idx = random.randint(0, 4)
            noise = int(round(random.gauss(0, 2)))
            individual[idx] = max(self.min_value, min(self.max_value, individual[idx] + noise))

        else:  # diversity_guided
            # 多样性导向变异：向远离种群中心的方向变异
            if self.current_population:
                # 计算种群中心
                center = np.mean([list(ind) for ind in self.current_population], axis=0)
                # 向远离中心的方向变异
                for i in range(5):
                    if individual[i] > center[i]:
                        individual[i] = min(self.max_value, individual[i] + random.randint(1, 3))
                    else:
                        individual[i] = max(self.min_value, individual[i] - random.randint(1, 3))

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

    # 【修改13】自定义进化算法，增加多样性维护机制
    def _custom_evolutionary_algorithm(self, population, toolbox, cxpb, mutpb, ngen, stats, halloffame, verbose):
        """自定义进化算法，增强多样性维护"""
        logbook = tools.Logbook()
        logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])

        # 评估初始种群
        invalid_ind = [ind for ind in population if not ind.fitness.valid]
        self.current_population = population  # 【修改14】更新当前种群引用
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        if halloffame is not None:
            halloffame.update(population)

        record = stats.compile(population) if stats else {}
        logbook.record(gen=0, nevals=len(invalid_ind), **record)
        if verbose:
            print(logbook.stream)

        # 【修改15】记录初始多样性
        initial_diversity = self._calculate_diversity(population)
        self.diversity_history.append(initial_diversity)

        # 开始���化
        for gen in range(1, ngen + 1):
            # 选择
            offspring = toolbox.select(population, len(population))
            offspring = [toolbox.clone(ind) for ind in offspring]

            # 交叉和变异
            for i in range(1, len(offspring), 2):
                if random.random() < cxpb:
                    offspring[i - 1], offspring[i] = toolbox.mate(offspring[i - 1], offspring[i])
                    del offspring[i - 1].fitness.values, offspring[i].fitness.values

            for i in range(len(offspring)):
                if random.random() < mutpb:
                    offspring[i], = toolbox.mutate(offspring[i])
                    del offspring[i].fitness.values

            # 【修改16】多样性维护：如果多样性过低，增加随机个体
            current_diversity = self._calculate_diversity(offspring)
            if current_diversity < initial_diversity * 0.3:  # 多样性阈值
                num_random = int(len(offspring) * 0.1)  # 替换10%的个体
                for _ in range(num_random):
                    idx = random.randint(0, len(offspring) - 1)
                    offspring[idx] = toolbox.individual()

            # 评估无效个体
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            self.current_population = offspring  # 【修改17】更新当前种群引用
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit

            # 更新名人堂
            if halloffame is not None:
                halloffame.update(offspring)

            # 替换种群
            population[:] = offspring

            # 记录统计信息
            record = stats.compile(population) if stats else {}
            logbook.record(gen=gen, nevals=len(invalid_ind), **record)

            # 【修改18】记录多样性历史
            gen_diversity = self._calculate_diversity(population)
            self.diversity_history.append(gen_diversity)

            if verbose:
                print(logbook.stream)
                print(f"Generation {gen} diversity: {gen_diversity:.4f}")

        return population, logbook

    def optimize(self):
        """运行遗传算法优化"""
        print("开始遗传算法优化...")
        print(f"多样性权重: {self.diversity_weight}")  # 【修改19】打印多样性权重

        # 创建初始种群
        population = self.toolbox.population(n=self.population_size)

        # 统计信息
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean, axis=0)
        stats.register("min", np.min, axis=0)
        stats.register("max", np.max, axis=0)

        # 记录最优解的历史
        hof = tools.HallOfFame(self.elite_size)

        # 【修改20】使用自定义进化算法
        population, logbook = self._custom_evolutionary_algorithm(
            population, self.toolbox,
            cxpb=self.crossover_prob,
            mutpb=self.mutation_prob,
            ngen=self.n_generations,
            stats=stats,
            halloffame=hof,
            verbose=True
        )

        print("优化完成!")
        print(f"最终种群多样性: {self.diversity_history[-1]:.4f}")  # 【修改21】打印最终多样性

        # 获取最优的8个解，确保多样性
        best_solutions = self._select_diverse_solutions(population + list(hof), 8)

        res = {'id': list(range(1, len(best_solutions) + 1))}
        for el in self.config.elements:
            res[el] = []
        # res = {el: [] for el in self.config.elements}
        # print(res)
        for i, el in enumerate(self.config.elements):
            # print(el)
            for n in range(len(best_solutions)):
                res[el].append(f"{round(best_solutions[n][i]/100, 2)}ml")
        res_df = pd.DataFrame(res)
        # res_df['id'] = list(range(1, len(res_df) + 1))
        res_df.to_csv(self.config.ratios_for_theo_fp.replace('[ITER]', str(self.exp_idx + 1)), index=False)

        return best_solutions, logbook

    # 【修改22】改进多样性解选择算法
    def _select_diverse_solutions(self, population, n_solutions):
        """从种群中选择多样化的解"""
        # 首先按适应度排序（使用第一个目标：性能）
        population.sort(key=lambda x: x.fitness.values[0])

        # 选择最优解
        selected = [population[0]]
        remaining = population[1:]

        print(f"all ratios: {len(remaining)}")
        print(f"example: {remaining[0]}")

        # 【修改23】改进的多样性选择策略
        while len(selected) < n_solutions and remaining:
            best_candidate = None
            best_score = -1

            for candidate in remaining:
                # 检查是否与历史数据过于相似
                if any([all([abs(r - c) < 0.02 for r, c in zip(ratios, candidate)]) for ratios in self.prev_ratios]):
                    remaining.remove(candidate)
                    continue

                # 计算与已选解的距离
                distances = [np.linalg.norm(np.array(candidate) - np.array(selected_ind))
                             for selected_ind in selected]
                min_distance = np.min(distances)
                avg_distance = np.mean(distances)

                # 过滤过于相似的解
                if min_distance < 1:
                    remaining.remove(candidate)
                    continue

                # 【修改24】改进的综合评分，增加多样性权重的影响
                performance_score = 1.0 / (1.0 + candidate.fitness.values[0])  # 性能分数
                diversity_score = candidate.fitness.values[1] if len(
                    candidate.fitness.values) > 1 else avg_distance  # 多样性分数

                # 使用多样性权重计算综合分数
                combined_score = performance_score

                if combined_score > best_score:
                    best_score = combined_score
                    best_candidate = candidate

            if best_candidate:
                selected.append(best_candidate)
                remaining.remove(best_candidate)
            else:
                break  # 没有更多合适的候选者

        print(f"Selected {len(selected)} diverse solutions")  # 【修改25】打印选择的解的数量
        return selected


if __name__ == "__main__":
    conf = ConfigUtils.load_config('../config_v2.json').her_genetic_config
    # 【修改26】在实例化时可以指定多样性权重
    # opt = GeneticAlgorithmOptimizer(conf, 2, 2, diversity_weight=0.3)  # 可调整多样性权重
    opt = GeneticAlgorithmOptimizer(conf, 3, 2, diversity_weight=0.3)  # 可调整多样性权重
    opt.optimize()