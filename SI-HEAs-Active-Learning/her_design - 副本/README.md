# 一、环境依赖

## 1. Python = 3.9
## 2. 安装依赖
```bash
pip install -r ./requirements.txt
```
## 3. 安装pytorch

请根据[pytorch官网](https://pytorch.org/get-started/locally/)安装cpu或gpu版本的pytorch

# 二、设置配置文件

配置文件为config.json，其中需要修改的有三个部分

1. root：所有数据文件的存储目录
2. device：机器学习代码的运行设备，cpu或cuda，其中cuda代表nvidia-gpu
3. proj：迭代模式，包括，纯实验迭代（pure），理实迭代-遗传算法（theo-gen），理实迭代-专家规则（theo-tra）

# 三、运行

首先在her_design/process_ai.py中修改最下方的index变量，首次运行时index=0，然后是1、2、3...

然后运行代码：

```bash
python her_design/process_ai.py
```

获得结果为 data/recommend_perf_highway_nn-theo-gen_0.csv，其中theo-gen和0可变
