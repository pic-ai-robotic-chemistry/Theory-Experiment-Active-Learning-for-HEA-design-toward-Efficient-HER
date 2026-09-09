
import joblib
import json

import numpy as np
import pandas as pd
import torch

import her_design_v2.models as models


class SimpleModel:

    def __init__(self, config, idx, model_name='Random Forest'):
        model_fp = config.models_fp.replace('[ITER]', str(idx)).replace('[MODEL_NAME]', model_name)
        scaler_fp = config.scaler_x_fp.replace('[ITER]', str(idx))
        self.model = joblib.load(model_fp)
        self.scaler = joblib.load(scaler_fp)
        self.model_name = model_name

    def predict(self, X):
        if self.model_name in ['Ridge', 'Lasso', 'ElasticNet', 'SVR', 'KNN', 'MLP', 'Linear Regression']:
            return self.model.predict(self.scaler.transform(X))
        else:
            return self.model.predict(X)


class NNModel:

    def __init__(self, config, idx):
        self.config = config
        self.idx = idx
        self.device = torch.device('cpu')
        self.models = self.load_selected_models()

    def get_init_model(self, model_name):
        model = models.build(model_name, input_dim=len(self.config.elements), output_dim=1, activation='elu')
        model.to(self.device)
        return model

    def load_selected_models(self):
        models = []
        with open(self.config.selected_models_fp.replace('[ITER]', str(self.idx)), 'r')as f:
            model_info = json.load(f)

        for target, model_name in model_info.items():
            model_fp = self.config.best_model_state_fp.replace('[ITER]', str(self.idx)).replace('[TARGET]', target).replace('[MODEL_NAME]', model_name)
            model = self.get_init_model(model_name)
            model.load_state_dict(torch.load(model_fp))
            model.eval()
            models.append(model)
        return models

    def predict(self, X):
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        ys = []
        for model in self.models:
            _y = model(X_tensor).detach().numpy().flatten()
            ys.append(_y)
        return np.array(ys).T


class ComplexModel:

    def __init__(self, config, idx, theo_idx, simple_model_name='Random Forest'):
        simple_model_fp = config.models_fp.replace('[EI]', str(idx)).replace('[TI]', str(theo_idx)).replace('[MODEL_NAME]', simple_model_name)
        simple_scaler_fp = config.scaler_x_fp.replace('[EI]', str(idx)).replace('[TI]', str(theo_idx))
        self.simple_model = joblib.load(simple_model_fp)
        self.simple_scaler = joblib.load(simple_scaler_fp)
        self.simple_model_name = simple_model_name

        self.nn_model = NNModel(config, theo_idx)

    def predict(self, X):
        new_X = self.nn_model.predict(X)
        X = np.concatenate([X, new_X], axis=1)
        if self.simple_model_name in ['Ridge', 'Lasso', 'ElasticNet', 'SVR', 'KNN', 'MLP', 'Linear Regression']:
            return self.simple_model.predict(self.simple_scaler.transform(X))
        else:
            return self.simple_model.predict(X)

    def predict_by_theo(self, X):
        return self.nn_model.predict(X)

    def predict_by_exp(self, X):
        if self.simple_model_name in ['Ridge', 'Lasso', 'ElasticNet', 'SVR', 'KNN', 'MLP', 'Linear Regression']:
            return self.simple_model.predict(self.simple_scaler.transform(X))
        else:
            return self.simple_model.predict(X)


class DataModelUtils:

    @classmethod
    def load_theo_ratios_by_idx(cls, config, idx):
        fp = config.ratios_for_theo_fp.replace('[ITER]', str(idx))
        data = pd.read_csv(fp)
        if data[config.elements[0]][0] > 1:
            data['SUM'] = [0] * len(data)
            for el in config.elements:
                data['SUM'] = data['SUM'] + data[el]
            for el in config.elements:
                data[el] = data[el] / data['SUM']
        return data[config.elements].values

    @classmethod
    def load_exp_perform_by_idx(cls, config, idx):
        res_fp = config.results_for_exp_fp.replace('[ITER]', str(idx))
        print(f"Loading performance data from {res_fp}")
        res_df = pd.read_csv(res_fp, encoding='utf-8')
        for el in config.elements:
            res_df[el] = res_df[el].map(lambda x: float(x[:-2]))
        return res_df['Overpotential @ 10.0 mA/cm? (after)'].values

    @classmethod
    def load_exp_ratios_by_idx(cls, config, idx):
        res_df = pd.read_csv(config.ratios_for_exp_fp.replace('[ITER]', str(idx)), encoding='utf-8')
        for el in config.elements:
            res_df[el] = res_df[el].map(lambda x: float(x[:-2]))
        return res_df[config.elements].values

    @classmethod
    def load_all_prev_exp_data_as_df(cls, config, idx):
        res_df = None
        for n, conf in enumerate([config.her_config, config.her_genetic_config, config.her_pure_exp_config]):
            for i in range(1, idx + 1):
                if n > 0 and i == 1:
                    continue
                theo_fp = conf.results_for_exp_fp.replace('[ITER]', str(i))
                _df = pd.read_csv(theo_fp, encoding='utf-8')
                if res_df is None:
                    res_df = _df
                else:
                    res_df = pd.concat([res_df, _df])
        return res_df

    @classmethod
    def load_previous_exp_data_as_df(cls, config, idx):
        res_df = None
        for i in range(idx, 0, -1):
            _df = pd.read_csv(config.results_for_exp_fp.replace('[ITER]', str(i)), encoding='utf-8')
            if res_df is None:
                res_df = _df
            else:
                res_df = pd.concat([res_df, _df])
        for el in config.elements:
            res_df[el] = res_df[el].map(lambda x: float(x[:-2]))
        return res_df

    @classmethod
    def load_previous_exp_data(cls, config, max_idx, min_idx = 1):
        res_df = None
        for i in range(min_idx, max_idx+1):
            _df = pd.read_csv(config.results_for_exp_fp.replace('[ITER]', str(i)), encoding='utf-8')
            if res_df is None:
                res_df = _df
            else:
                res_df = pd.concat([res_df, _df])
        for el in config.elements:
            res_df[el] = res_df[el].map(lambda x: float(x[:-2]))
        return res_df[config.elements], res_df[config.exp_col_name]

    @classmethod
    def load_prev_theo_data_as_df(cls, config, idx):
        res_df = None
        for i in range(1, idx + 1):
            theo_fp = config.results_for_theo_fp.replace('[ITER]', str(i))
            _df = pd.read_csv(theo_fp, encoding='utf-8')
            if res_df is None:
                res_df = _df
            else:
                res_df = pd.concat([res_df, _df])
        return res_df

    @classmethod
    def load_all_prev_theo_data_as_df(cls, config, idx):
        res_df = None
        for n, conf in enumerate([config.her_config, config.her_genetic_config]):
            for i in range(1, idx + 1):
                if n > 0 and i == 1:
                    continue
                theo_fp = conf.results_for_theo_fp.replace('[ITER]', str(i))
                _df = pd.read_csv(theo_fp, encoding='utf-8')
                if res_df is None:
                    res_df = _df
                else:
                    res_df = pd.concat([res_df, _df])
        return res_df

    @classmethod
    def load_recommend_data(cls, config, idx):
        res_fp = config.ratios_for_exp_fp.replace('[ITER]', str(idx))
        res_df = pd.read_csv(res_fp, encoding='utf-8')
        for el in config.elements:
            res_df[el] = res_df[el].map(lambda x: float(x[:-2]))
        global_df = res_df.loc[res_df['label'].map(lambda x: x == 'global')]
        local_df = res_df.loc[res_df['label'].map(lambda x: x == 'local')]
        strange_df = res_df.loc[res_df['label'].map(lambda x: x == 'strange')]
        return global_df[config.elements], global_df['预测性能'], local_df[config.elements], local_df['预测性能'], strange_df[config.elements], strange_df['预测性能']

    @classmethod
    def load_recommend_data_by_genetic(cls, config, idx):
        res_fp = config.ratios_for_exp_fp.replace('[ITER]', str(idx))
        res_df = pd.read_csv(res_fp, encoding='utf-8')
        for el in config.elements:
            res_df[el] = res_df[el].map(lambda x: float(x[:-2]))
        return res_df[config.elements]

    @classmethod
    def load_pure_exp_model(cls, config, idx, model_name: str = "Random Forest"):
        return SimpleModel(config, idx, model_name)

    @classmethod
    def load_theo_exp_model(cls, config, idx, theo_idx):
        return ComplexModel(config, idx, theo_idx)

    @classmethod
    def load_theo_model(cls, config, idx):
        return NNModel(config, idx)

    @classmethod
    def get_device(cls) -> torch.device:
        # return torch.device('cpu')
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
