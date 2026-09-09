
import pickle

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from cuspy import ConfigUtils
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from her_design_v2.data_model_utils import DataModelUtils


random_state = 42


class SimpleMLTrain:

    MODELS_PARAMS = {
        'Linear Regression': {
            'model': LinearRegression(),
            'params': {}
        },
        'Ridge': {
            'model': Ridge(),
            'params': {
                'alpha': [0.1, 1.0, 10.0, 100.0]
            }
        },
        'Lasso': {
            'model': Lasso(),
            'params': {
                'alpha': [0.1, 1.0, 10.0, 100.0]
            }
        },
        'ElasticNet': {
            'model': ElasticNet(),
            'params': {
                'alpha': [0.1, 1.0, 10.0],
                'l1_ratio': [0.1, 0.5, 0.9]
            }
        },
        'Decision Tree': {
            'model': DecisionTreeRegressor(random_state=random_state),
            'params': {
                'max_depth': [3, 5, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'Random Forest': {
            'model': RandomForestRegressor(random_state=random_state),
            'params': {
                'n_estimators': [50, 100, 200], # 50, 100, 200
                'max_depth': [3, 5, 10, None], # 3, 5, 10, None
                'min_samples_split': [2, 5, 10] # 2, 5, 10
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingRegressor(random_state=random_state),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        },
        'SVR': {
            'model': SVR(),
            'params': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'linear']
            }
        },
        'KNN': {
            'model': KNeighborsRegressor(),
            'params': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance']
            }
        },
        'MLP': {
            'model': MLPRegressor(random_state=random_state, max_iter=1000),
            'params': {
                'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }
    }

    def __init__(self, config, exp_idx, theo_idx, use_test = True):
        self.config = config.her_all_config
        self.exp_idx = exp_idx
        self.theo_idx = theo_idx
        self.use_test = use_test
        self.nn_model = DataModelUtils.load_theo_model(self.config, theo_idx)
        # self.results_for_exp_df = pd.read_csv(config.results_for_exp_fp.replace('[ITER]', str(idx)), encoding='utf-8')
        self.results_for_exp_df = DataModelUtils.load_all_prev_exp_data_as_df(config, exp_idx)
        # self.results_for_exp_df = pd.read_csv(config.results_for_exp_fp.replace('[ITER]', str(idx)), encoding='utf-8')
        self.reset_data()
        self.add_theo_predict()

        self.fig, self.axes = plt.subplots(5, 2, figsize=(6, 15))
        self.colors = plt.cm.Set3(np.linspace(0, 1, 10))


    def reset_data(self):
        self.results_for_exp_df = self.results_for_exp_df.reset_index()
        if isinstance(self.results_for_exp_df[self.config.elements[0]][0], str):
            for el in self.config.elements:
                self.results_for_exp_df[el] = self.results_for_exp_df[el].map(lambda x: float(x[:-2]))

    def add_theo_predict(self):
        X = np.array(self.results_for_exp_df[self.config.elements])
        new_X = self.nn_model.predict(X)
        for n, name in enumerate(['H', 'OH', 'H2O', 's1', 's2']):
            self.results_for_exp_df[name] = new_X[:, n]

    def load_X_y(self, y_col: str = "rate_limiting_barrier"):
        X = self.results_for_exp_df[self.config.X_cols]
        y = self.results_for_exp_df[y_col]
        if not self.use_test:
            return X, X, y, y
        else:
            return train_test_split(X, y, test_size=0.2, random_state=random_state)

    def create_all_plot(self, n, model_name, y_train, pred_train, y_test, pred_test):
        row = n // 2
        col = n % 2
        ax = self.axes[row, col]

        train_r2 = round(r2_score(y_train, pred_train), 2)
        test_r2 = round(r2_score(y_test, pred_test), 2)

        min_v = min([min(y_train), min(y_test), min(pred_train), min(pred_test)])
        max_v = max([max(y_train), max(y_test), max(pred_train), max(pred_test)])

        ax.scatter(y_train, pred_train, label=f'Train R2 = {train_r2}', alpha=0.5)
        if self.use_test:
            ax.scatter(y_test, pred_test, label=f'Test R2 = {test_r2}', alpha=0.5)
        ax.plot([min_v, max_v], [min_v, max_v], c='red', linestyle='--')
        ax.set_title(model_name)
        ax.legend()

    def create_prediction_plot(self, y_train, y_train_pred, y_test, y_test_pred, model_name, model_params):
        """
        创建预测值与实际值的散点图

        参数:
        y_train: 训练集真实值
        y_train_pred: 训练集预测值
        y_test: 测试集真实值
        y_test_pred: 测试集预测值
        model_name: 模型名称
        model_params: 模型超参数
        """
        # 计算R²分数
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)

        # 创建散点图
        plt.figure(figsize=(8, 8))

        # 绘制训练集散点
        plt.scatter(y_train, y_train_pred, alpha=0.6, color='blue', label=f'Training Set (R² = {train_r2:.4f})', s=30)

        # 绘制测试集散点
        plt.scatter(y_test, y_test_pred, alpha=0.6, color='red', label=f'Test Set (R² = {test_r2:.4f})', s=30)

        # 绘制完美预测线（y=x）
        min_val = min(min(y_train.min(), y_test.min()), min(y_train_pred.min(), y_test_pred.min()))
        max_val = max(max(y_train.max(), y_test.max()), max(y_train_pred.max(), y_test_pred.max()))
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, linewidth=2, label='Perfect Prediction')

        # 格式化超参数字符串
        if model_params:
            params_str = ', '.join([f'{k}={v}' for k, v in model_params.items()])
            if len(params_str) > 60:  # 如果参数字符串太长，截断
                params_str = params_str[:60] + '...'
        else:
            params_str = 'Default parameters'

        # 设置标签和标题
        plt.xlim([min_val, max_val])
        plt.ylim([min_val, max_val])
        plt.xlabel('Actual Values', fontsize=12)
        plt.ylabel('Predicted Values', fontsize=12)
        plt.title(f'Predicted vs Actual Values\nModel: {model_name}\nParameters: {params_str}', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)

        # 使坐标轴等长
        plt.axis('equal')
        plt.tight_layout()

        # 显示图表
        plt.savefig(self.config.selected_model_fig_fp)
        # plt.show()

        print(f"散点图已生成并显示 - 训练集R²: {train_r2:.4f}, 测试集R²: {test_r2:.4f}")

    def select_model(self, y_col: str = "rate_limiting_barrier"):

        X_train, X_test, y_train, y_test = self.load_X_y(y_col)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        joblib.dump(scaler, self.config.scaler_x_fp.replace('[EI]', str(self.exp_idx)).replace('[TI]', str(self.theo_idx)))

        results = []
        best_score = -np.inf
        best_model = None
        best_params = None
        best_model_name = None

        print("\n开始模型训练和评估...")
        print("=" * 60)

        for n, (model_name, model_config) in enumerate(self.MODELS_PARAMS.items()):
            print(f"\n正在训练 {model_name}...")

            try:
                model = model_config['model']
                param_grid = model_config['params']

                if param_grid:  # 如果有超参数需要调优
                    # 使用网格搜索
                    grid_search = GridSearchCV(
                        model, param_grid, cv=5, scoring='r2',
                        n_jobs=-1, verbose=0
                    )

                    # 对于需要标准化的模型使用标准化数据
                    if model_name in ['Ridge', 'Lasso', 'ElasticNet', 'SVR', 'KNN', 'MLP']:
                        grid_search.fit(X_train_scaled, y_train)
                        y_pred = grid_search.predict(X_test_scaled)
                        y_pred_train = grid_search.predict(X_train_scaled)
                    else:
                        grid_search.fit(X_train, y_train)
                        y_pred = grid_search.predict(X_test)
                        y_pred_train = grid_search.predict(X_train)

                    best_model_for_this = grid_search.best_estimator_
                    best_params_for_this = grid_search.best_params_
                    cv_score = grid_search.best_score_

                else: # 线性回归没有超参数
                    if model_name in ['Linear Regression']:
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                        y_pred_train = model.predict(X_train_scaled)
                    else:
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                        y_pred_train = model.predict(X_train)

                    best_model_for_this = model
                    best_params_for_this = {}

                    # 计算交叉验证分数
                    if model_name in ['Linear Regression']:
                        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
                    else:
                        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
                    cv_score = cv_scores.mean()
                # 计算测试集指标
                test_r2 = r2_score(y_test, y_pred)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                test_mae = mean_absolute_error(y_test, y_pred)

                # y_pred_train = best_model_for_this.predict(X_train)
                train_r2 = r2_score(y_train, y_pred_train)
                train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                train_mae = mean_absolute_error(y_train, y_pred_train)

                joblib.dump(best_model_for_this, self.config.models_fp.replace('[EI]', str(self.exp_idx)).replace('[TI]', str(self.theo_idx)).replace('[MODEL_NAME]', model_name))

                self.create_all_plot(n, model_name, y_train, y_pred_train, y_test, y_pred)

                # 保存结果
                results.append({
                    'Model': model_name,
                    'CV_R2_Score': cv_score,
                    'Test_R2_Score': test_r2,
                    'Test_RMSE': test_rmse,
                    'Test_MAE': test_mae,
                    'Train_R2_Score': train_r2,
                    'Train_RMSE': train_rmse,
                    'Train_MAE': train_mae,
                    'Best_Params': best_params_for_this
                })

                print(f"CV R² Score: {cv_score:.4f}")
                print(f"Test R² Score: {test_r2:.4f}")
                print(f"Test RMSE: {test_rmse:.4f}")
                print(f"Test MAE: {test_mae:.4f}")
                print(f"Train R2 Score: {train_r2:.4f}")
                print(f"Train RMSE: {train_rmse:.4f}")
                print(f"Train MAE: {train_mae:.4f}")
                print(f"Best Params: {best_params_for_this}")

                # 更新最佳模型
                if cv_score > best_score or best_model is None:
                    best_score = cv_score
                    best_model = best_model_for_this
                    best_params = best_params_for_this
                    best_model_name = model_name

            except Exception as e:
                print(f"训练 {model_name} 时出错: {e}")
                continue

        # 7. 结果汇总
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('CV_R2_Score', ascending=False)
        results_df.to_csv(self.config.select_model_results_fp.replace('[EI]', str(self.exp_idx)).replace('[TI]', str(self.theo_idx)), sep='\t', index=False, encoding='utf-8')

        print("\n" + "=" * 60)
        print("模型性能对比结果:")
        print("=" * 60)
        print(results_df[['Model', 'CV_R2_Score', 'Test_R2_Score', 'Test_RMSE', 'Test_MAE', 'Train_R2_Score']].to_string(
            index=False))

        print(f"\n最佳模型: {best_model_name}")
        print(f"最佳CV R² Score: {best_score:.4f}")
        print(f"最佳参数: {best_params}")

        # 8. 使用最佳模型进行预测并创建散点图
        print("\n正在生成预测值散点图...")

        # 根据最佳模型类型选择使用标准化数据还是原始数据
        if best_model_name in ['Ridge', 'Lasso', 'ElasticNet', 'SVR', 'KNN', 'MLP', 'Linear Regression']:
            y_train_pred = best_model.predict(X_train_scaled)
            y_test_pred = best_model.predict(X_test_scaled)
        else:
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

        # 调用绘图函数
        # self.create_prediction_plot(y_train, y_train_pred, y_test, y_test_pred, best_model_name, best_params)
        self.fig.supxlabel('Actual Overpotential (mV)')
        self.fig.supylabel('Predicted Overpotential (mV)')
        plt.tight_layout()
        plt.savefig(self.config.select_all_model_fig_fp.replace('[EI]', str(self.exp_idx)).replace('[TI]', str(self.theo_idx)), dpi=300)

        return best_model, best_params, results_df


if __name__ == '__main__':
    # conf = ConfigUtils.load_config('../config_v2.json').her_pure_exp_config
    # conf = ConfigUtils.load_config('../config_v2.json').her_config
    conf = ConfigUtils.load_config('../config_v2.json')
    smt = SimpleMLTrain(conf, 3, 2, use_test=False)
    smt.select_model('Overpotential @ 10.0 mA/cm? (after)')
