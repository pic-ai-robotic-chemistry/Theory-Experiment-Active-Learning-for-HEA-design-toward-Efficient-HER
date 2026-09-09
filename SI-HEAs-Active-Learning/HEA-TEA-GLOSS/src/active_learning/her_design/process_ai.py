
from cuspy import ConfigUtils
from her_design.calc_overpotential import CalcOverpotential
from her_design.train_and_val import TrainAndVal
from her_design.genetic_algorithm import GeneticAlgorithm
from her_design.traversal_utils import TraversalUtils


def process(config, idx):
    # 数据预处理
    CalcOverpotential.calc_batch(config, idx)

    # 训练机器学习模型
    TrainAndVal(config, idx).process()

    # 推荐实验配方
    if config.proj in ['pure', 'theo-gen']:
        GeneticAlgorithm(config, idx).design_her()
    elif config.proj in ['theo-tra']:
        TraversalUtils.get_recommend(config, idx)
    else:
        raise ValueError(f'Invalid proj: {config.proj}')


if __name__ == '__main__':
    # 修改index
    index = 0
    conf = ConfigUtils.load_config('../config.json').her_config
    process(config=conf, idx=index)
