import json
import os.path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import ParameterGrid
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

np.random.seed(32)

from her_design.nn_model import NNModel

from cuspy import ConfigUtils


# 定义Highway网络
# class HighwayNN(nn.Module):
#
#     def __init__(self, input_size, hidden_size):
#         super(HighwayNN, self).__init__()
#         self.hidden_layer = nn.Linear(input_size, hidden_size)  # 非线性变换部分
#         self.gate_layer = nn.Linear(input_size, hidden_size)  # 门控单元
#         self.input_transform = nn.Linear(input_size, hidden_size)  # 投影输入到hidden_size
#         self.output_layer = nn.Linear(hidden_size, 1)  # 输出层
#         self.relu = nn.ReLU()
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         h = self.relu(self.hidden_layer(x))  # 非线性变换
#         t = self.sigmoid(self.gate_layer(x))  # 门控单元
#         c = 1 - t  # Complement gate
#         x_proj = self.input_transform(x)  # 将输入x投影到hidden_size维度
#         highway_out = h * t + x_proj * c  # Highway公式
#         out = self.output_layer(highway_out)  # 输出层
#         return out


class HerDesignByHighwayNN:

    # 遗传算法参数保持不变
    POPULATION_SIZE = 400
    NUM_GENERATIONS = 300
    BASE_MUTATION_RATE = 0.3
    CROSSOVER_RATE = 0.9
    NUM_ELITES = 4
    TOURNAMENT_SIZE = 4
    NUM_ISLANDS = 5
    MIGRATION_INTERVAL = 10
    MIGRATION_SIZE = 8
    DIVERSITY_WEIGHT = 0.3

    def __init__(self, config):
        self.config = config
        self.best_model = None
        self.best_params = None
        # self.theo_X, self.theo_y = self.load_theo_data()
        # 归一化特征
        # scaler = MinMaxScaler()

    def load_theo_data(self):
        # 读取数据
        data = pd.read_csv(self.config.theo_fp)
        X = data[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = data['ln_avg_value'].values
        return X, y

    def load_only_exp_data(self, exp_idx):
        df = pd.read_csv(self.config.exp_fp.replace('EXPIDX', str(exp_idx)))
        # df = None
        # for idx in range(exp_idx):
        #     idx += 1
        #     _df = pd.read_csv(self.config.exp_fp.replace('EXPIDX', str(idx)))
        #     if df is None:
        #         df = _df
        #     else:
        #         df = pd.concat([df, _df])
        X = df[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = df['Over Potential/mV'].values
        # y = df['Performance'].values
        return X, y

    def load_exp_data(self, exp_idx):
        df = None
        for idx in range(exp_idx):
            idx += 1
            _df = pd.read_csv(self.config.exp_fp.replace('EXPIDX', str(idx)))
            if df is None:
                df = _df
            else:
                df = pd.concat([df, _df])
        X = df[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = df['Over Potential/mV'].values
        # y = df['Performance'].values
        return X, y

    @classmethod
    def scaler(cls, data):
        # print(f"No scaler")
        return data

    @classmethod
    # 训练和评估函数
    def train_and_evaluate(cls, model, train_loader, val_loader, epochs, lr, criterion):
        optimizer = optim.Adam(model.parameters(), lr=lr)
        for epoch in range(epochs):
            model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        # 验证集评估
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                val_preds.append(outputs.numpy())
                val_targets.append(batch_y.numpy())
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        return mean_squared_error(val_targets, val_preds)

    @classmethod
    # 数据加载器
    def create_data_loaders(cls, X_train, y_train, X_val, y_val, batch_size):
        train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                                       torch.tensor(y_train, dtype=torch.float32).unsqueeze(1))
        val_dataset = torch.utils.data.TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                                     torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    # 网格搜索
    def grid_search(self, X, y, param_grid):
        if not os.path.exists(self.config.best_params_fp):
            best_params = None
            best_score = float('inf')
            for params in ParameterGrid(param_grid):
                print(f"Testing parameters: {params}")
                # 数据划分
                X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
                train_loader, val_loader = self.create_data_loaders(X_train, y_train, X_val, y_val, params['batch_size'])
                # 模型初始化
                model = NNModel(num_features=5, size_hide=params['hidden_size'], num_hide_layers=params['num_hidden_layers'])
                # 损失函数
                criterion = nn.MSELoss()
                # 训练和评估
                val_score = self.train_and_evaluate(model, train_loader, val_loader, params['epochs'], params['lr'], criterion)
                print(f"Validation MSE: {val_score}")
                # 保存最佳参数
                if val_score < best_score:
                    best_score = val_score
                    best_params = params
            with open(self.config.best_params_fp, 'w') as f:
                json.dump(best_params, f)
        else:
            with open(self.config.best_params_fp) as f:
                best_params = json.load(f)
        return best_params

    def draw_model_only_train(self, model, X_train, y_train, prefix):

        train_pred = model(torch.tensor(X_train, dtype=torch.float)).flatten().detach().numpy()
        train_real = y_train

        train_r2 = r2_score(train_real, train_pred)

        plt.figure(figsize=(8, 6), dpi=300)
        labels = ['1st Experiments', '2nd Experiments', '3rd Experiments', '4th Experiments']
        for i in range(len(train_real) // 20):
            x = train_real[i * 20: (i + 1) * 20]
            y = train_pred[i * 20: (i + 1) * 20]
            plt.scatter(x, y, alpha=0.5, label=labels[i])
        # plt.scatter(train_real, train_pred, alpha=0.5, label=f'$R^2 = {train_r2:.4f}$')

        xy_min = min([min(train_real), min(train_pred), ])
        xy_max = max([max(train_real), max(train_pred), ])
        print(f"min: {xy_min}, max: {xy_max}")
        plt.plot([xy_min, xy_max], [xy_min, xy_max], '--', color='red')
        plt.text(xy_min, xy_max, f'$R^2 = {train_r2:.4f}$', fontsize=12)
        plt.xlabel('Experimental $\eta$ (mV)')
        plt.ylabel('Predicted $\eta$ (mV)')
        # plt.text(xy_min, xy_max*0.8, f"Train $R^2 = {train_r2:.4f}$", fontsize=12, color='black', bbox=dict(facecolor='white', alpha=0.5))
        # plt.text(xy_min, xy_max*0.72, f"Test $R^2 = {test_r2:.4f}$", fontsize=12, color='black', bbox=dict(facecolor='white', alpha=0.5))
        plt.legend()
        plt.savefig(self.config.model_fig_fp.replace('PREFIX', prefix))

    def draw_model(self, model, X_train, X_val, y_train, y_val, prefix):

        train_pred = model(torch.tensor(X_train, dtype=torch.float)).flatten().detach().numpy()
        test_pred = model(torch.tensor(X_val, dtype=torch.float)).flatten().detach().numpy()
        train_real = y_train
        test_real = y_val

        train_r2 = r2_score(train_real, train_pred)
        test_r2 = r2_score(test_real, test_pred)

        plt.figure(figsize=(8, 6), dpi=300)
        plt.scatter(train_real, train_pred, alpha=0.5, label=f'Train $R^2 = {train_r2:.4f}$')
        plt.scatter(test_real, test_pred, alpha=0.5, label=f'Test $R^2 = {test_r2:.4f}$')

        xy_min = min([min(train_real), min(test_real), min(train_pred), min(test_pred)])
        xy_max = max([max(train_real), max(test_real), max(train_pred), max(test_pred)])
        print(f"min: {xy_min}, max: {xy_max}")
        plt.plot([xy_min, xy_max], [xy_min, xy_max], '--', color='red')
        plt.xlabel('Real')
        plt.ylabel('Predict')
        # plt.text(xy_min, xy_max*0.8, f"Train $R^2 = {train_r2:.4f}$", fontsize=12, color='black', bbox=dict(facecolor='white', alpha=0.5))
        # plt.text(xy_min, xy_max*0.72, f"Test $R^2 = {test_r2:.4f}$", fontsize=12, color='black', bbox=dict(facecolor='white', alpha=0.5))
        plt.legend()
        plt.savefig(self.config.model_fig_fp.replace('PREFIX', prefix))

    # 冻结模型中的部分层
    def freeze_model_layers(self, model, freeze_highway_layers=2, freeze_l1=True):
        # 冻结 l1 层的参数
        if freeze_l1:
            for param in model.l1.parameters():
                param.requires_grad = False

        # 冻结 Highway 层的前 freeze_highway_layers 层
        for i in range(freeze_highway_layers):
            highway_layer = model.hide_layers[i]
            for param in highway_layer.parameters():
                param.requires_grad = False

    # 使用最佳超参数重新训练模型
    def train_with_best_params_only_train(self, X, y, prefix, test_size=0.2, model=None):
        # 数据划分
        train_dataset = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float32),
                                                       torch.tensor(y, dtype=torch.float32).unsqueeze(1))
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.best_params['batch_size'], shuffle=True)

        # 损失函数和优化器
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=self.best_params['lr'])

        # 模型训练
        for epoch in range(self.best_params['epochs']):
            model.train()
            if prefix.startswith('exp'):
                self.freeze_model_layers(model, 3)
            epoch_loss = 0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            # 打印每个epoch的训练损失
            print(f"Epoch {epoch + 1}/{self.best_params['epochs']}, Loss: {epoch_loss / len(train_loader)}")

        self.draw_model_only_train(model, X, y, prefix=prefix)
        return model

    # 使用最佳超参数重新训练模型
    def train_with_best_params(self, X, y, prefix, test_size=0.2, model=None):
        # 数据划分
        # X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42) # random_state=42
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size) # random_state=42
        train_loader, val_loader = self.create_data_loaders(X_train, y_train, X_val, y_val, self.best_params['batch_size'])

        # 初始化模型
        if model is None:
            model = NNModel(num_features=5, size_hide=self.best_params['hidden_size'], num_hide_layers=self.best_params['num_hidden_layers'])

        # 损失函数和优化器
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=self.best_params['lr'])

        # 模型训练
        for epoch in range(self.best_params['epochs']):
            model.train()
            if prefix.startswith('exp'):
                self.freeze_model_layers(model, 3)
            epoch_loss = 0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            # 打印每个epoch的训练损失
            print(f"Epoch {epoch + 1}/{self.best_params['epochs']}, Loss: {epoch_loss / len(train_loader)}")

        # 验证集评估
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                val_preds.append(outputs.numpy())
                val_targets.append(batch_y.numpy())
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_score = mean_squared_error(val_targets, val_preds)
        print(f"Validation MSE after training with best params: {val_score}")

        self.draw_model(model, X_train, X_val, y_train, y_val, prefix=prefix)
        return model

    def predict_performance(self, solution):
        # scaled_solution = scaler.transform(solution.reshape(1, -1))
        # TODO scaler
        scaled_solution = torch.tensor(self.scaler(solution.reshape(1, -1)), dtype=torch.float)
        res = self.best_model(scaled_solution).detach().numpy()[0][0]
        return max(0, res)


    # create_individual函数保持不变
    def create_individual(self):
        individual = np.zeros(5)
        remaining = 1.0

        for i in range(5):
            individual[i] = 0.02
            remaining -= 0.02

        for i in range(4):
            if remaining <= 0:
                break
            max_additional = min(remaining, 0.5)
            if max_additional > 0:
                additional = np.random.uniform(0, max_additional)
                individual[i] += additional
                remaining -= additional

        individual[4] += remaining
        np.random.shuffle(individual)

        return individual


    # initialize_population函数保持不变
    def initialize_population(self, size):
        population = []
        while len(population) < size:
            individual = self.create_individual()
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
            child = np.maximum(child, 0.02)
            child = child / np.sum(child)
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
            num_points = np.random.randint(2, 4)
            points = np.random.choice(5, num_points, replace=False)

            for i in range(len(points) - 1):
                idx1, idx2 = points[i], points[i + 1]
                change = np.random.uniform(0, min(individual[idx1] - 0.02, 0.98 - individual[idx2])) * 1.5
                individual[idx1] -= change
                individual[idx2] += change

            noise = np.random.normal(0, 0.01, size=len(individual))
            individual += noise
            individual = np.maximum(individual, 0.02)
            individual = individual / np.sum(individual)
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
                change = np.random.uniform(0, min(temp_solution[idx1] - 0.02, 0.98 - temp_solution[idx2])) * 1.5
                temp_solution[idx1] -= change
                temp_solution[idx2] += change

            noise = np.random.normal(0, 0.005, size=len(temp_solution))
            temp_solution += noise
            temp_solution = np.maximum(temp_solution, 0.02)
            temp_solution = temp_solution / np.sum(temp_solution)

            temp_fitness = self.fitness(temp_solution)
            if temp_fitness < best_fitness:  # 注意这里改为小于号
                best_solution = temp_solution
                best_fitness = temp_fitness

        return best_solution


    def migrate(self, islands):
        for i in range(self.NUM_ISLANDS):
            for j in range(self.NUM_ISLANDS):
                if i != j:
                    migrants = self.elitism(islands[i], [self.fitness(ind) for ind in islands[i]], self.MIGRATION_SIZE)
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
                    child = self.mutate(child, current_mutation_rate)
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


    def train_theo(self, X, y):
        param_grid = {
            'hidden_size': [32, 64, 128],  # 隐藏层大小
            'num_hidden_layers': [4, 6, 8],
            'batch_size': [5],  # 批量大小
            'lr': [0.001, 0.01, 0.1],  # 学习率
            'epochs': [100]  # 训练轮数
        }

        # X_scaled = scaler.fit_transform(X)

        self.best_params = self.grid_search(X, y, param_grid)

        self.best_model = self.train_with_best_params(X, y, "theo")

        # 输出最佳参数和性能
        print("最佳超参数:", self.best_params)

        return y

    def design_her(self, y, perf_fp: str, div_fp: str, out_ratio: int=1):
        # 运行算法
        print("开始优化...")
        best_solution, best_fitness, islands, diversity_history = self.run_genetic_algorithm()

        # 获取训练数据的最小性能值
        # min_training_performance = y.min() + 0.1
        # min_training_performance = y.min() + 0.2
        min_training_performance = y.min() + 0.3
        # min_training_performance = y.min()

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
                    'Au': round(solution[0], 4),
                    'Cu': round(solution[1], 4),
                    'Pd': round(solution[2], 4),
                    'Pt': round(solution[3], 4),
                    'Ir': round(solution[4], 4),
                    '预测性能': performance
                })
            low_performance_df = pd.DataFrame(low_performance_results)
            low_performance_df['预测性能'] = low_performance_df['预测性能']*out_ratio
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

    def predict_by_theo(self):
        X, y = self.load_theo_data()
        if not os.path.exists(self.config.best_theo_model_fp):
            self.train_theo(X, y)
        else:
            with open(self.config.best_params_fp, 'r')as f:
                self.best_params = json.load(f)
            model_state_dict = torch.load(self.config.best_theo_model_fp)
            self.best_model = NNModel(num_features=5, size_hide=self.best_params['hidden_size'], num_hide_layers=self.best_params['num_hidden_layers'])
            self.best_model.load_state_dict(model_state_dict)
        torch.save(self.best_model.state_dict(), self.config.best_theo_model_fp)
        self.design_her(y, self.config.performance_theo_fp, self.config.diversity_theo_fp)

    def predict_by_ex(self, step):
        X, y = self.load_exp_data(step)
        # X, y = self.load_only_exp_data(step)
        y = y / 200
        with open(self.config.best_params_fp, 'r') as f:
            self.best_params = json.load(f)
        if not os.path.exists(self.config.best_only_exp_model_fp) or True:

            self.best_model = NNModel(num_features=5, size_hide=self.best_params['hidden_size'], num_hide_layers=self.best_params['num_hidden_layers'])
            # model_state_dict = torch.load(self.config.best_theo_model_fp)
            # self.best_model.load_state_dict(model_state_dict)

            # self.best_model.l1.requires_grad = False
            # for i, param in enumerate(self.best_model.hide_layers):
            #     if i <= 4:
            #         param.requires_grad = False


            # self.best_model = self.train_with_best_params(X, y, f"exp{step}", test_size=0.2, model=self.best_model)
            self.best_model = self.train_with_best_params_only_train(X, y, f"exp{step}", test_size=0.2, model=self.best_model)

            torch.save(self.best_model.state_dict(), self.config.best_only_exp_model_fp)
        else:
            self.best_model = NNModel(num_features=5, size_hide=self.best_params['hidden_size'], num_hide_layers=self.best_params['num_hidden_layers'])
            model_state_dict = torch.load(self.config.best_exp_model_fp)
            self.best_model.load_state_dict(model_state_dict)
            self.best_model.eval()
            with torch.no_grad():
                pred_y = self.best_model(torch.tensor(X, dtype=torch.float)).detach().numpy()
            # pred_y2 = self.best_model(torch.tensor(X, dtype=torch.float)).detach().numpy()
            # pred_y3 = self.best_model(torch.tensor(X, dtype=torch.float)).detach().numpy()
            # pred_y4 = self.best_model(torch.tensor(X, dtype=torch.float)).detach().numpy()
            print(pred_y)
        # with torch.no_grad():
        #     self.design_her(y, self.config.performance_exp_fp, self.config.diversity_exp_fp, out_ratio=200)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    hd = HerDesignByHighwayNN(conf)
    # hd.predict_by_theo()
    # hd.predict_by_ex(3)
    # hd.predict_by_ex(1)
    # hd.predict_by_ex(2)
    # hd.predict_by_ex(3)
    hd.predict_by_ex(4)
