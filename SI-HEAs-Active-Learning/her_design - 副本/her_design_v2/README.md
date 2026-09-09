# her_design_v2: 基于PyTorch的回归建模（Ir, Mn, Cr, Fe, Cu → rate_limiting_barrier)

本目录提供用于训练多个流行/科研风格的神经网络回归模型的代码。输入为 5 个元素比例特征：Ir (%), Mn (%), Cr (%), Fe (%), Cu (%)；输出为单个浮点数目标：rate_limiting_barrier (eV)。

数据文件默认位置：data_v2/result_for_theo_1.csv。

功能特性：
- 多种模型（每个模型单独文件，便于切换）：
  - MLP（多层感知机）: models/mlp.py
  - ResNet-MLP（残差全连接）: models/resnet_mlp.py
  - Highway-MLP（高速网络门控）: models/highway.py
  - Attention-MLP（Transformer Encoder + MLP）: models/attention_mlp.py
  - CNN1D-MLP（一维卷积 + MLP）: models/cnn1d_mlp.py
- 训练/测试脚本（单独文件）：train_test.py（固定 8:2 切分）
- 超参数优化函数与脚本：opt.py（随机搜索）
- 标准化：使用训练集统计量对特征和目标进行标准化；评估时自动反标准化。

## 环境依赖
- Python 3.8+
- 安装依赖：
  pip install -r requirements.txt

（requirements.txt 已包含 torch、numpy、pandas、scikit-learn 等依赖）

## 数据要求
CSV 需包含下列列名（区分大小写与括号）：
- 特征列："Ir (%)", "Mn (%)", "Cr (%)", "Fe (%)", "Cu (%)"
- 目标列："rate_limiting_barrier (eV)"

本仓库 data_v2/result_for_theo_1.csv 已满足上述格式。

## 训练与测试（80:20）
- 从项目根目录运行（推荐）：
  python -m her_design_v2.train_test --model mlp --epochs 300 --batch-size 64 --lr 1e-3

- 或直接脚本运行（也支持）：
  python her_design_v2\train_test.py --model resnet --model-kwargs "{\"width\":128,\"depth\":4,\"hidden\":256,\"dropout\":0.1}"

常用参数：
- --model: 可选 [mlp, resnet, highway, attention, cnn1d]
- --model-kwargs: JSON 字符串或逗号分隔的 k=v 列表，控制模型超参数（示例见下）
- --csv-path: 自定义数据路径（默认 data_v2/result_for_theo_1.csv）
- --epochs, --batch-size, --lr, --weight-decay, --patience 等训练参数

输出：
- her_design_v2/outputs/best_{model}.pth（最佳权重与标准化信息）
- her_design_v2/outputs/metrics_{model}.json（测试集指标：MSE/MAE/RMSE/R2）

## 模型超参数示例（--model-kwargs）
- MLP：
  --model-kwargs "{\"hidden_sizes\":[128,128,64],\"dropout\":0.1,\"activation\":\"relu\",\"batch_norm\":true}"
- ResNet-MLP：
  --model-kwargs "{\"width\":128,\"depth\":4,\"hidden\":256,\"dropout\":0.1,\"activation\":\"gelu\",\"batch_norm\":true}"
- Highway-MLP：
  --model-kwargs "{\"width\":128,\"depth\":8,\"dropout\":0.1,\"activation\":\"relu\"}"
- Attention-MLP：
  --model-kwargs "{\"d_model\":64,\"nhead\":4,\"num_layers\":2,\"dim_feedforward\":128,\"dropout\":0.1}"
- CNN1D-MLP：
  --model-kwargs "{\"channels\":32,\"kernel_size\":3,\"dropout\":0.1,\"activation\":\"relu\"}"

也支持 k=v 逗号表达，如：
  --model-kwargs hidden_sizes=[128,128,64],dropout=0.1,batch_norm=true

## 超参数优化（随机搜索）
- 从项目根目录运行：
  python -m her_design_v2.opt --model resnet --trials 30 --epochs 200 --patience 30

- 或直接脚本运行：
  python her_design_v2\opt.py --model mlp --trials 20

opt.py 会：
- 在预定义空间随机采样超参数（不同模型对应不同空间）
- 每次试验按 8:2 切分训练若干 epoch，带 early stopping
- 在原始尺度（反标准化）上计算 MSE/MAE/RMSE/R2
- 输出最优试验的参数与指标到 her_design_v2/opt_results.json

## 结果解释
- metrics_{model}.json 中包含：
  - test_loss_std：标准化空间上的 MSE（越小越好）
  - metrics：反标准化后的 MSE/MAE/RMSE/R2

## 复现性与设备
- set_seed 固定随机种子；
- 自动选择 CUDA 或 CPU（若可用则使用 GPU）。

## 备注
- 所有新增代码均位于 her_design_v2 目录内，满足“模型独立文件、训练测试独立文件、可切换模型、提供超参优化函数”的需求。
