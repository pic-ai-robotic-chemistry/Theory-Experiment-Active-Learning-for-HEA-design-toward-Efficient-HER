
import random

import pandas as pd
from cuspy import ConfigUtils

random.seed(32)


class PureExperiment:

    def __init__(self, config):
        self.config = config

    def create_one(self):
        rest = 15
        ratios = [1,1,1,1,1]
        while rest > 0:
            for idx, ratio in enumerate(ratios):
                rand_value = random.randint(0, min(rest, 7-ratio))
                ratios[idx] += rand_value
                rest -= rand_value
        random.shuffle(ratios)
        return [round(5*v/100, 2) for v in ratios]

    def create_individual(self):
        df = pd.DataFrame(columns=['序号','Au','Cu','Pd','Pt','Ir'])
        for i in range(40):
            ratios = self.create_one()
            values = [i+1] + ratios
            df.loc[i] = values
        df.to_csv(self.config.initial_experimental_fp, index=False)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    pe = PureExperiment(conf)
    pe.create_individual()
