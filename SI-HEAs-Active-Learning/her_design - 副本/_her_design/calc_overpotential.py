import os

import numpy as np
import pandas as pd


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
        return over_potential

    @classmethod
    def calc_batch(cls, dp: str, ratio_fp: str, target_fp: str):
        ratio_df = pd.read_csv(ratio_fp)
        res_df = pd.DataFrame(columns=['id', 'Au', 'Cu', 'Pd', 'Pt', 'Ir', 'Over Potential/mV'])
        for idx, row in ratio_df.iterrows():
            tdn = int(row['序号'])
        # for tdn in os.listdir(dp):
            tdp = os.path.join(dp, str(tdn))
            eis_fp = os.path.join(tdp, 'eis.txt')
            lsv_fp = os.path.join(tdp, 'lsv.txt')
            op = cls.calc_by_txt_files(eis_fp, lsv_fp)
            print(f"{tdn}: {op}")
            res_df.loc[idx, 'Over Potential/mV'] = op
            res_df.loc[idx, 'Au'] = row['Au']
            res_df.loc[idx, 'Cu'] = row['Cu']
            res_df.loc[idx, 'Pd'] = row['Pd']
            res_df.loc[idx, 'Pt'] = row['Pt']
            res_df.loc[idx, 'Ir'] = row['Ir']
            res_df.loc[idx, 'id'] = tdn
        res_df.to_csv(target_fp, index=False)



if __name__ == '__main__':
    # CalcOverpotential.calc_batch('../data/第六次测试', '../data/第三次实验推荐.csv', '../data/HER-exp-6.csv')
    CalcOverpotential.calc_batch('../data/第七次', '../data/第四次实验推荐.csv', '../data/HER-exp-4.csv')
    # eis = "../data/overpotential/eis.txt"
    # lsv = "../data/overpotential/lsv.txt"
    # CalcOverpotential.calc_by_txt_files(eis, lsv)
