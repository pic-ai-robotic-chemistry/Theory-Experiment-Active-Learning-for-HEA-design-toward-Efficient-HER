
import os
import json
import pandas as pd
import numpy as np
import torch

# from her_design.res_net import ResNet as Model
from highway_nn import NNModel as Model

np.random.seed(32)


class DataModelUtils:

    @classmethod
    def load_all_exp_data_ignore_proj(cls, config):
        data_dp = config.root
        all_X = None
        all_y = None
        for fn in os.listdir(data_dp):
            if fn.startswith('HER-exp') and fn.endswith('.csv'):
                fp = os.path.join(data_dp, fn)
                X, y = DataModelUtils.load_exp_data(fp)
                print(f"load file: {fp} with data: {len(y)}")
                if all_X is None:
                    all_X = X
                    all_y = y
                else:
                    all_X = np.concatenate((all_X, X), axis=0)
                    all_y = np.concatenate((all_y, y), axis=0)
        return all_X, all_y


    @classmethod
    def load_theo_model_state(cls, config):
        model_fp = config.theo_model_fp
        return torch.load(model_fp, map_location=torch.device(config.device))

    @classmethod
    def load_model_state(cls, config, idx):
        model_fp = config.model_fp.replace('IDX', str(idx))
        return torch.load(model_fp, map_location=torch.device(config.device))

    @classmethod
    def load_model(cls, config, idx):
        model_fp = config.model_fp.replace('IDX', str(idx))
        model = Model()
        model.load_state_dict(torch.load(model_fp, map_location=torch.device(config.device)))
        model.eval()
        return model

    @classmethod
    def load_tot_model(cls, config):
        model_fp = config.tot_model_fp
        model = Model()
        model.load_state_dict(torch.load(model_fp, map_location=torch.device(config.device), weights_only=True))
        model.eval()
        return model

    @classmethod
    def load_all_exp_data(cls, config, max_idx):
        start = 0 if config.proj in ['pure', 'pure-tra', 'theo-exp-tra'] else 1
        all_X = None
        all_y = None
        for i in range(start, max_idx+1):
            X, y = DataModelUtils.load_exp_data(config.exp_data_fp.replace('IDX', str(i)))
            if all_X is None:
                all_X = X
                all_y = y
            else:
                all_X = np.concatenate((all_X, X), axis=0)
                all_y = np.concatenate((all_y, y), axis=0)
        return all_X, all_y

    @classmethod
    def load_data(cls, config, idx):
        if idx == 0:
            return cls.load_theo_data(config.theo_data_fp)
        else:
            return cls.load_exp_data(config.exp_data_fp.replace('IDX', str(idx)))

    @classmethod
    def load_theo_data(cls, fp: str, shuffle: bool = True):
        data = pd.read_csv(fp)
        if shuffle:
            data = data.sample(frac=1).reset_index(drop=True)
        X = data[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        # y = data['ln_avg_value'].values
        y = data['values'].values + 1
        # y = np.log1p(y)
        # y = np.exp(y)
        return X, y

    @classmethod
    def load_exp_data(cls, fp: str):
        data_df = pd.read_csv(fp)
        X = data_df[['Au', 'Cu', 'Pd', 'Pt', 'Ir']].values
        if isinstance(X[0,0], str):
            X = X.astype(str)
            X = np.char.replace(X, "ml", "")
            X = X.astype(float)

        y = data_df['Over Potential/mV'].values
        return X, y

    @classmethod
    def normalize_x(cls, x):
        max_x = 0.35
        min_x = 0.05
        return (x - min_x) / (max_x - min_x)

    @classmethod
    def normalize(cls, config, idx, y):
        nml_fp = config.normalize_fp.replace('IDX', str(idx))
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
    def anti_normalize(cls, config, idx, y):
        if idx == 0 and config.proj in ['pure', 'pure-tra']:
            return y * 100
        elif idx == 0 and config.proj not in ['pure', 'theo-gen', 'pure-tra', 'theo-exp-tra'] and config.root != '../data2':
            return y
        else:
            nml_fp = config.normalize_fp.replace('IDX', str(idx))
            with open(nml_fp, 'r') as f:
                nml = json.load(f)
                max_v = nml['max']
                min_v = nml['min']
            return y * (max_v - min_v) + min_v


if __name__ == '__main__':
    from cuspy import ConfigUtils
    conf = ConfigUtils.load_config('../config.json').her_config
    x, y = DataModelUtils.load_all_exp_data_ignore_proj(conf)

