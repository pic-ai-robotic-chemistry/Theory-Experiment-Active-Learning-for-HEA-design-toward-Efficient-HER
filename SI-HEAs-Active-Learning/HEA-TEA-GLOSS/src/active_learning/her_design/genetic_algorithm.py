
import numpy as np
import pandas as pd
import torch
from cuspy import ConfigUtils

from data_model_utils import DataModelUtils


class GeneticAlgorithm:

    # POPULATION_SIZE = 400
    # NUM_GENERATIONS = 300
    # BASE_MUTATION_RATE = 0.3
    # CROSSOVER_RATE = 0.9
    # NUM_ELITES = 4
    # TOURNAMENT_SIZE = 4
    # NUM_ISLANDS = 5
    # MIGRATION_INTERVAL = 10
    # MIGRATION_SIZE = 8
    # DIVERSITY_WEIGHT = 0.3

    # 原参数
    POPULATION_SIZE = 6000  # 扩大种群规模增强探索能力, 600, 6000
    NUM_GENERATIONS = 500  # 延长进化时间
    BASE_MUTATION_RATE = 0.45  # 提升基础变异率
    CROSSOVER_RATE = 0.7  # 降低交叉概率
    NUM_ELITES = 2  # 减少精英保留数量
    TOURNAMENT_SIZE = 3  # 缩小锦标赛规模
    NUM_ISLANDS = 80  # 增加岛屿数量, 8, 80
    MIGRATION_INTERVAL = 5  # 缩短迁移间隔
    MIGRATION_SIZE = 12  # 增加迁移个体数
    DIVERSITY_WEIGHT = 0.7  # 大幅提升多样性权重

    def __init__(self, config, idx):
        self.best_model = DataModelUtils.load_model(conf, idx)
        self.config = config
        self.idx = idx

    def predict_performance(self, solution):
        # scaled_solution = scaler.transform(solution.reshape(1, -1))
        # TODO scaler
        scaled_solution = torch.tensor(solution.reshape(1, -1), dtype=torch.float)
        res = self.best_model(scaled_solution).detach().numpy()[0][0]
        return max(0, res)

    # create_individual函数保持不变
    def create_individual(self):
        individual = np.zeros(5)
        remaining = 1.0

        for i in range(5):
            individual[i] = 0.05
            remaining -= 0.05

        for i in range(5):
            if remaining <= 0:
                break
            max_additional = min(remaining, 0.35 - individual[i])
            if max_additional > 0:
                additional = np.random.uniform(0, max_additional)
                individual[i] += additional
                remaining -= additional
                # if individual[i] > 0.35:
                #     print(1)

        while remaining > 0:
            for i in range(5):
                if individual[i] + remaining <= 0.35:
                    individual[i] += remaining
                    remaining = 0
                    # if individual[i] > 0.35:
                    #     print(1)
                    break
                else:
                    add_value = np.random.uniform(0, 0.35 - individual[i])
                    individual[i] += add_value
                    remaining -= add_value
                    # if individual[i] > 0.35:
                    #     print(1)

        # individual[4] += remaining
        np.random.shuffle(individual)
        # if any([v > 0.35 or v < 0.05 for v in individual]):
        #     print(1)

        return individual

    # initialize_population函数保持不变
    def initialize_population(self, size):
        population = []
        while len(population) < size:
            individual = self.create_individual()
            # s = individual.sum()
            is_unique = True
            for existing_ind in population:
                if np.all(np.abs(individual - existing_ind) < 0.02):
                    is_unique = False
                    break
            if is_unique:
                population.append(individual)
        return population

    # 修改fitness函数，现在寻找最小值
    def fitness(self, individual):
        return -self.predict_performance(individual)  # 注意这里加了负号

    def calculate_diversity_bonus(self, individual, population):
        distances = [np.linalg.norm(individual - other) for other in population]
        avg_distance = np.mean(distances)
        return self.DIVERSITY_WEIGHT * avg_distance

    # tournament_selection现在选择最小值
    def tournament_selection(self, population, fitnesses):
        tournament_size = min(self.TOURNAMENT_SIZE, len(population))
        idx = np.random.choice(len(population), tournament_size, replace=False)
        tournament = []
        for i in idx:
            ind = population[i]
            fit = fitnesses[i]
            diversity_bonus = self.calculate_diversity_bonus(ind, population)
            adjusted_fitness = fit + diversity_bonus
            tournament.append((ind, adjusted_fitness))
        return min(tournament, key=lambda x: x[1])[0]  # 注意这里改为min

    # crossover函数保持不变
    def crossover(self, parent1, parent2):
        if np.random.rand() < self.CROSSOVER_RATE:
            mask = np.random.rand(len(parent1)) < 0.5
            child = np.where(mask, parent1, parent2)
            perturbation = np.random.normal(0, 0.02, size=len(child))
            child += perturbation
            child = np.maximum(child, 0.05)
            child = np.minimum(child, 0.35)
            child = child / np.sum(child)
            if all([0.35 >= v >= 0.05 for v in child]):
                return child
        return parent1.copy()

    def adaptive_mutation_rate(self, generation, max_generations, no_improvement_count):
        base_rate = self.BASE_MUTATION_RATE * (1 + (generation / max_generations))
        if no_improvement_count > 20:
            base_rate *= 2
        return min(base_rate, 0.5)

    # mutate函数保持不变
    def mutate(self, individual, mutation_rate):
        if np.random.rand() < mutation_rate:
            _individual = np.copy(individual)
            num_points = np.random.randint(2, 4)
            points = np.random.choice(5, num_points, replace=False)

            for i in range(len(points) - 1):
                idx1, idx2 = points[i], points[i + 1]
                change = np.random.uniform(0, min(individual[idx1] - 0.05, 0.35 - individual[idx2])) * 0.8
                _individual[idx1] -= change
                _individual[idx2] += change

            noise = np.random.normal(0, 0.01, size=len(individual))
            _individual += noise
            _individual = np.maximum(_individual, 0.05)
            _individual = np.minimum(_individual, 0.35)
            _individual = _individual / np.sum(_individual)
            if all([0.35 >= v >= 0.05 for v in _individual]):
                return _individual
        return individual

    # elitism现在选择最小值
    def elitism(self, population, fitnesses, num_elites):
        elite_idx = np.argsort(fitnesses)[:num_elites]  # 注意这里去掉了负号
        return [population[i].copy() for i in elite_idx]

    # local_search现在寻找最小值
    def local_search(self, solution, steps=10):
        best_solution = solution.copy()
        best_fitness = self.fitness(best_solution)

        for _ in range(steps):
            temp_solution = best_solution.copy()
            num_points = np.random.randint(2, 4)
            points = np.random.choice(5, num_points, replace=False)

            for i in range(len(points) - 1):
                idx1, idx2 = points[i], points[i + 1]
                change = np.random.uniform(0, min(temp_solution[idx1] - 0.05, 0.35 - temp_solution[idx2])) * 0.8
                temp_solution[idx1] -= change
                temp_solution[idx2] += change

            noise = np.random.normal(0, 0.005, size=len(temp_solution))
            temp_solution += noise
            temp_solution = np.maximum(temp_solution, 0.05)
            temp_solution = np.minimum(temp_solution, 0.35)
            temp_solution = temp_solution / np.sum(temp_solution)
            if all([0.35 >= v >= 0.05 for v in temp_solution]):
                temp_fitness = self.fitness(temp_solution)
                if temp_fitness < best_fitness:  # 注意这里改为小于号
                    best_solution = temp_solution
                    best_fitness = temp_fitness

        return best_solution

    def migrate(self, islands):
        for i in range(self.NUM_ISLANDS):
            for j in range(self.NUM_ISLANDS):
                if i != j:
                    migrants = self.elitism(islands[i], [self.fitness(ind) for ind in islands[i]],
                                            self.MIGRATION_SIZE)
                    target_fitnesses = [self.fitness(ind) for ind in islands[j]]
                    worst_indices = np.argsort(target_fitnesses)[-self.MIGRATION_SIZE:]  # 注意这里改为选择最差的
                    for idx, migrant in zip(worst_indices, migrants):
                        islands[j][idx] = migrant.copy()

    def calculate_population_diversity(self, population):
        return len(set(tuple(np.round(ind, 4)) for ind in population))

    def run_genetic_algorithm(self):
        islands = [self.initialize_population(self.POPULATION_SIZE // self.NUM_ISLANDS) for _ in range(self.NUM_ISLANDS)]
        best_solution = None
        best_fitness = float('inf')  # 注意这里改为正无穷
        no_improvement_count = 0
        last_best_fitness = float('inf')  # 注意这里改为正无穷
        diversity_history = []

        for generation in range(self.NUM_GENERATIONS):
            for island_idx, population in enumerate(islands):
                fitnesses = [self.fitness(ind) for ind in population]

                min_fitness_idx = np.argmin(fitnesses)  # 注意这里改为找最小值
                if fitnesses[min_fitness_idx] < best_fitness:  # 注意这里改为小于号
                    best_fitness = fitnesses[min_fitness_idx]
                    best_solution = population[min_fitness_idx].copy()
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1

                current_mutation_rate = self.adaptive_mutation_rate(generation, self.NUM_GENERATIONS, no_improvement_count)
                elites = self.elitism(population, fitnesses, self.NUM_ELITES)
                new_population = elites.copy()

                while len(new_population) < len(population):
                    parent1 = self.tournament_selection(population, fitnesses)
                    parent2 = self.tournament_selection(population, fitnesses)
                    child = self.crossover(parent1, parent2)
                    # c1 = np.copy(child)
                    child = self.mutate(child, current_mutation_rate)
                    # if not all([0.35 >= v >= 0.05 for v in child]):
                    #     print(1)
                    new_population.append(child)

                islands[island_idx] = new_population

                if generation % 5 == 0:
                    best_individual = population[min_fitness_idx].copy()  # 注意这里用最小值索引
                    improved_individual = self.local_search(best_individual)
                    if self.fitness(improved_individual) < self.fitness(best_individual):  # 注意这里改为小于号
                        islands[island_idx][min_fitness_idx] = improved_individual

            if generation % self.MIGRATION_INTERVAL == 0:
                self.migrate(islands)

            total_population = []
            for island in islands:
                total_population.extend(island)
            diversity = self.calculate_population_diversity(total_population)
            diversity_history.append(diversity)

            if generation % 20 == 0:
                print(f"Generation {generation}: Best fitness = {-best_fitness:.6f}, Diversity = {diversity}")  # 注意这里输出时加负号

        return best_solution, -best_fitness, islands, diversity_history  # 注意这里返回时加负号

    def get_last_best_perf(self):
        if self.idx == 0:
            return float('inf')
        else:
            _, y = DataModelUtils.load_all_exp_data(self.config, self.idx)
            return np.min(y)

    def design_her(self):
        perf_fp = self.config.recommend_perf_fp.replace('IDX', f"{self.POPULATION_SIZE}_{(self.idx+1)}")
        div_fp = self.config.recommend_div_fp.replace('IDX', f"{self.POPULATION_SIZE}_{(self.idx+1)}")
        out_ratio = 1
        # 获取训练数据的最小性能值
        min_training_performance = self.get_last_best_perf()

        print(f"Starting Genetic Algorithm (min performance {min_training_performance})...")
        best_solution, best_fitness, islands, diversity_history = self.run_genetic_algorithm()

        # 输出结果
        print("\n最佳元素配方:")
        print("序号\tAu\tCu\tPd\tPt\tIr\t预测性能")
        print(f"Best\t{best_solution[0]:.4f}\t{best_solution[1]:.4f}\t{best_solution[2]:.4f}\t"
              f"{best_solution[3]:.4f}\t{best_solution[4]:.4f}\t{best_fitness:.6f}")

        # 获取所有解决方案并排序
        final_population = []
        for island in islands:
            final_population.extend(island)

        unique_solutions = list(set(tuple(np.round(ind, 4)) for ind in final_population))
        unique_solutions = sorted(unique_solutions,
                                  key=lambda x: (-self.predict_performance(np.array(x)), np.std(x)))  # 注意这里改为升序

        # 筛选所有低于训练数据最小性能的解
        low_performance_solutions = []
        for solution_tuple in unique_solutions:
            solution = np.array(solution_tuple)
            performance = self.predict_performance(solution)
            if performance < min_training_performance:
                low_performance_solutions.append((solution, performance))

        print(f"\n训练数据最小性能值: {min_training_performance:.6f}")
        print(f"\n找到 {len(low_performance_solutions)} 个性能低于训练数据最小值的配方:")
        print("序号\tAu\tCu\tPd\tPt\tIr\t预测性能")

        # 按性能升序排序并输出所有结果
        low_performance_solutions.sort(key=lambda x: x[1])
        for i, (solution, performance) in enumerate(low_performance_solutions, 1):
            print(f"{i}\t{solution[0]:.4f}\t{solution[1]:.4f}\t{solution[2]:.4f}\t"
                  f"{solution[3]:.4f}\t{solution[4]:.4f}\t{performance:.6f}")

        # 保存结果到CSV
        if low_performance_solutions:
            low_performance_results = []
            for i, (solution, performance) in enumerate(low_performance_solutions, 1):
                low_performance_results.append({
                    '序号': i,
                    'Au': f'{round(solution[0], 3)}ml',
                    'Cu': f'{round(solution[1], 3)}ml',
                    'Pd': f'{round(solution[2], 3)}ml',
                    'Pt': f'{round(solution[3], 3)}ml',
                    'Ir': f'{round(solution[4], 3)}ml',
                    '预测性能': performance * 1 if self.idx == 0 else performance*100
                })
                if len(low_performance_results) >= 40:
                    break
            low_performance_df = pd.DataFrame(low_performance_results)
            low_performance_df['预测性能'] = low_performance_df['预测性能'] * out_ratio
            low_performance_df.to_csv(perf_fp, index=False)
            print(f"\n已将 {len(low_performance_results)} 个低性能结果保存到 {perf_fp}")
        else:
            print("\n没有找到性能低于训练数据最小值的配方")

        # 保存多样性历史记录
        diversity_df = pd.DataFrame({
            'Generation': range(len(diversity_history)),
            'Diversity': diversity_history
        })
        diversity_df.to_csv(div_fp, index=False)
        print(f"多样性历史记录已保存到 {div_fp}")


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    GeneticAlgorithm(conf, 0).design_her()
