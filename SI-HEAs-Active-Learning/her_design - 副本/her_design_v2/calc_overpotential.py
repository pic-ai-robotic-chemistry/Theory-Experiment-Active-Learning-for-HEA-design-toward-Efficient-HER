import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cuspy import ConfigUtils


class CalcOverpotential:

    @staticmethod
    def get_impedance(eis_fp: str):
        col_idx = None
        freqs = []
        z_s = []
        z__s = []
        zs = []
        phases = []
        with open(eis_fp, 'r') as f:
            for idx, line in enumerate(f.readlines()):
                line = line.strip()
                if len(line) == 0:
                    continue
                if line == 'Freq/Hz, Z\'/ohm, Z\"/ohm, Z/ohm, Phase/deg':
                    col_idx = idx
                if col_idx is not None and idx >= col_idx + 2:
                    values_str = line.split(', ')
                    values = [float(v) for v in values_str]
                    freqs.append(values[0])
                    z_s.append(values[1])
                    z__s.append(values[2])
                    zs.append(values[3])
                    phases.append(values[4])
        min_idx = np.argmin(np.abs(z__s))
        if phases[min_idx] != 0:
            print(f"Warning: the phase corresponding to the min z'' if not 0 but {phases[min_idx]}/{min_idx}")
        impedance = z_s[min_idx]
        return impedance

    @staticmethod
    def load_v_and_a(lsv_fp: str):
        v_list = []
        a_list = []
        col_idx = None
        with open(lsv_fp, 'r') as f:
            for idx, line in enumerate(f.readlines()):
                line = line.strip()
                if len(line) == 0:
                    continue
                if line == 'Potential/V, Current/A':
                    col_idx = idx
                if col_idx is not None and idx >= col_idx + 2:
                    values = [float(v) for v in line.split(', ')]
                    v_list.append(values[0])
                    a_list.append(values[1])
        v_arr = np.array(v_list)
        a_arr = np.array(a_list)
        return v_arr, a_arr

    @classmethod
    def calc_by_txt_files(cls, eis_fp: str, lsv_fp: str):
        impedance = cls.get_impedance(eis_fp)
        # print('impedance:', impedance)
        A_v_arr, B_a_arr = cls.load_v_and_a(lsv_fp)
        C_potential_arr = A_v_arr + 0.0591*14 + 0.098
        D_current_density_j_arr = -1000 * B_a_arr
        E_potential_arr = C_potential_arr + impedance * D_current_density_j_arr * 0.001 * 0.95
        F_current_density_j_arr = D_current_density_j_arr
        # G_log_arr = np.log10(F_current_density_j_arr)
        H_potential_arr = -1000 * E_potential_arr

        idx = np.argmin(np.abs(F_current_density_j_arr - 10))
        over_potential = H_potential_arr[idx]
        # print('over_potential:', over_potential)
        return over_potential, A_v_arr, B_a_arr, C_potential_arr, D_current_density_j_arr, E_potential_arr, F_current_density_j_arr, np.log10(F_current_density_j_arr), H_potential_arr

    @classmethod
    def calc_batch(cls, config, idx):
        dp = os.path.join(config.root, f"ITER-{idx}", "exp")
        ratio_fp = config.ratios_for_exp_fp.replace('[ITER]', str(idx))
        target_fp = config.results_for_exp_fp.replace('[ITER]', str(idx))
        ratio_df = pd.read_csv(ratio_fp)
        res_df = pd.DataFrame(columns=["Ir", "Mn", "Cr", "Fe", "Co", 'Overpotential @ 10.0 mA/cm? (after)'])

        plt.figure(figsize=(8, 6), dpi=300)
        
        for idx, row in ratio_df.iterrows():
            tdn = idx+1
        # for tdn in os.listdir(dp):
            tdp = os.path.join(dp, str(tdn))
            eis_fp = os.path.join(tdp, 'EIS.txt')
            lsv_fp = os.path.join(tdp, 'LSV.txt')
            op, a_s, bs, cs, ds, es, fs, gs, hs = cls.calc_by_txt_files(eis_fp, lsv_fp)
            one_res_df = pd.DataFrame({'A': a_s, 'B': bs, 'C': cs, 'D': ds, 'E': 'es', 'F': fs, 'G': gs, 'H': hs})
            # one_res_df.to_csv(f'data_table_{idx}.csv', index=False)
            print(f"{tdn}: {op}")
            res_df.loc[idx, 'Overpotential @ 10.0 mA/cm? (after)'] = op
            res_df.loc[idx, 'Ir'] = row['Ir']
            res_df.loc[idx, 'Mn'] = row['Mn']
            res_df.loc[idx, 'Cr'] = row['Cr']
            res_df.loc[idx, 'Fe'] = row['Fe']
            res_df.loc[idx, 'Co'] = row['Co']
            res_df.loc[idx, 'id'] = tdn
            # plt.plot(es, fs, label=f'{idx}')
            # plt.plot(gs, hs, label=f'{idx}')
            # plt.plot(gs, hs, label=f'{idx}')
            # dg = np.diff(gs)
            # dh = np.diff(hs)
            # slopes = dh / dg
            # plt.plot(gs[1:], slopes, label=f'{idx}')
            # break
        
        # plt.xlim(0.8, 1.2)
        # plt.legend()
        # plt.show()
        res_df.to_csv(target_fp, index=False)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config_v2.json').her_pure_exp_config
    CalcOverpotential.calc_batch(conf, 3)
    # CalcOverpotential.calc_batch('../data/EXP-第一次', '../data/initial_experimental.csv', '../data/HER-exp-pure-1.csv')
    # CalcOverpotential.calc_batch('../data/EXP_pure_1', '../data/recommend_perf_highway_nn-pure_1.csv', '../data/HER-exp-pure-1.csv')
    # CalcOverpotential.calc_batch('../data/EXP_tra_1', '../data/recommend_perf_highway_nn-theo-tra_1.csv', '../data/HER-exp-theo-tra-1.csv')
    # eis = "../data/overpotential/eis.txt"
    # lsv = "../data/overpotential/lsv.txt"
    # CalcOverpotential.calc_by_txt_files(eis, lsv)
