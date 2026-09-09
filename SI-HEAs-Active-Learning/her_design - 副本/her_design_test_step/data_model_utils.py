
import os
import numpy as np
import json
import pandas as pd
import torch

from her_design.highway_nn import NNModel as Model
from her_design.highway_nn import TransferLearningNNModel as TransferLearningModel


class DataModelUtils:

    @classmethod
    def get_model_fp(cls, config, label, idx):
        model_fp = config.model_fp.replace('PROJ', label)
        model_fp = model_fp.replace('IDX', str(idx))
        return model_fp

    @classmethod
    def load_model_state(cls, config, label, idx):
        model_fp = cls.get_model_fp(config, label, idx)
        return torch.load(model_fp, map_location=torch.device(config.device), weights_only=True)

    @classmethod
    def load_model_for_train(cls, config, label, idx):
        if idx == 0 and 'theo' in label:
            model = Model(is_exp=False).to(config.device)
            print(f"{label} {idx} is training (is_exp=False).")
        elif idx > 0 and 'theo' in label:
            model = TransferLearningModel(is_exp=True).to(config.device)
            model.load_state_dict(cls.load_model_state(config, label, 0))
            print(f"{label} {idx} is transfer learning from {label} {idx}.")
        else:
            model = Model(is_exp=True).to(config.device)
            print(f"{label} {idx} is training (is_exp=True).")
        return model

    @classmethod
    def load_model_for_test(cls, config, label, idx):
        if idx == 0 and 'theo' in label:
            model = Model(is_exp=False).to(config.device)
            print(f"load model {label} {idx} (is_exp=False).")
        elif idx > 0 and 'theo' in label:
            model = TransferLearningModel(is_exp=True).to(config.device)
            print(f"load transfer model {label} {idx}")
        else:
            model = Model(is_exp=True).to(config.device)
            print(f"load model {label} {idx} (is_exp=True).")
        model.load_state_dict(cls.load_model_state(config, label, idx))
        print(f"reload model state {label} {idx}.")
        model.eval()
        return model

    @classmethod
    def normalize(cls, y, process_dp, label, idx):
        nml_fp = os.path.join(process_dp, f'normalized_{label}_{idx}.csv')
        print(f"normalize: {nml_fp}")
        if not os.path.exists(nml_fp):
            max_v = np.max(y)
            min_v = np.min(y)
            with open(nml_fp, 'w') as f:
                json.dump({'max': max_v, 'min': min_v}, f)
        else:
            with open(nml_fp, 'r') as f:
                nml = json.load(f)
            max_v = nml['max']
            min_v = nml['min']
        return (y - min_v) / (max_v - min_v)

    @classmethod
    def anti_normalize(cls, y, config, label, idx):
        process_dp = config.process_dp.replace('PROJ', label)
        nml_fp = os.path.join(process_dp, f'normalized_{label}_{idx}.csv')
        with open(nml_fp, 'r') as f:
            nml = json.load(f)
            max_v = nml['max']
            min_v = nml['min']
        return y * (max_v - min_v) + min_v

    @classmethod
    def load_theo_data(cls, fp):
        data = pd.read_csv(fp)
        # if shuffle:
        data = data.sample(frac=1).reset_index(drop=True)
        X = data[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = data['ln_avg_value'].values
        # y = data['values'].values + 1
        # y = np.log1p(y)
        # y = np.exp(y)
        return X, y

    @classmethod
    def load_exp_data(cls, process_dp, label, max_idx):
        df = None
        for i in range(max_idx + 1):
            data_fp = os.path.join(process_dp, f"EXP_{label}_{i}.csv")
            if not os.path.exists(data_fp) and i == 0:
                continue

            _df = pd.read_csv(data_fp)
            if df is None:
                df = _df
            else:
                df = pd.concat([df, _df])
            i += 1
        X = df[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        y = df['Y'].values
        print(f"load data by max idx {max_idx} get data: {len(df)}.")
        return X, y

    @classmethod
    def load_virtual_x_space(cls, config):
        df = pd.read_csv(config.all_exp_space_fp)
        return df[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values, df['Over Potential/mV'].values

    @classmethod
    def save_model(cls, model, results, config, label, idx):
        if cls.is_results_existed(config, label, idx):
            old_results = cls.load_results(config, label, idx)
            old_r2 = old_results.get('R2', -1)
            if old_r2 > results['R2']:
                print(f"skip save model: new model (r2={results['R2']}) is not better than old model (r2={old_r2})")
                return
        model_fp = cls.get_model_fp(config, label, idx)
        torch.save(model.state_dict(), model_fp)
        print(f"save model to {model_fp}")
        cls.save_results(config, results, label, idx)

    @classmethod
    def is_results_existed(cls, config, label, idx):
        result_fp = config.model_result_fp.replace('PROJ', label)
        result_fp = result_fp.replace('IDX', str(idx))
        return os.path.exists(result_fp)

    @classmethod
    def save_results(cls, config, result, label, idx, replace=True):
        result_fp = config.model_result_fp.replace('PROJ', label)
        result_fp = result_fp.replace('IDX', str(idx))
        if os.path.exists(result_fp):
            with open(result_fp, 'r') as f:
                results = json.load(f)
            for k, v in result.items():
                if k in results.keys() and not replace:
                    print(f"skip result {k}: {v}, because it already exists in {result_fp}.")
                    continue
                else:
                    results[k] = v
                    print(f"save result {k}: {v} to {result_fp}.")
        else:
            results = result
        with open(result_fp, 'w') as f:
            json.dump(results, f)

    @classmethod
    def load_results(cls, config, label, idx):
        result_fp = config.model_result_fp.replace('PROJ', label)
        result_fp = result_fp.replace('IDX', str(idx))
        with open(result_fp, 'r') as f:
            results = json.load(f)
        return results

    @classmethod
    def save_recommend(cls, recommend_df, config, label, idx):
        recommend_fp = config.recommend_fp.replace('PROJ', label)
        recommend_fp = recommend_fp.replace('IDX', str(idx))
        recommend_df.to_csv(recommend_fp, index=False)

    @classmethod
    def load_recommend(cls, config, label, idx):
        recommend_fp = config.recommend_fp.replace('PROJ', label)
        recommend_fp = recommend_fp.replace('IDX', str(idx))
        recommend_df = pd.read_csv(recommend_fp)
        return recommend_df
