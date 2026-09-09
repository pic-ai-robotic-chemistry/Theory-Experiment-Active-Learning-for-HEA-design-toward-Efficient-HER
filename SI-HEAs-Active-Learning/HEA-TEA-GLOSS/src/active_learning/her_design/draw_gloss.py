
from cuspy import ConfigUtils


class DrawGloss:

    def __init__(self, config) -> None:
        self.config = config

    def draw_obscure(self):
        pass


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config.json').her_config
    dg = DrawGloss(conf)
    dg.draw_obscure()
