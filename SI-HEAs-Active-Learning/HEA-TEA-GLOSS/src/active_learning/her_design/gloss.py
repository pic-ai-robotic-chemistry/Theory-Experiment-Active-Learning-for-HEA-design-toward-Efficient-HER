
from cuspy import ConfigUtils

from her_design.data_model_utils import DataModelUtils


class GLOSS:

    def __init__(self, config, idx):
        self.config = config
        self.model = DataModelUtils.load_model(config, idx)

    def recommend(self):
        pass


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    gl = GLOSS(conf, 0)
