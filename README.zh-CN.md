# meta-slimper

**Select、Match、Refine，逐层理解用户与候选物品。**

[English](README.md) · [架构与公式](docs/architecture.md) · [输入格式](docs/data.md) · [实验设计](docs/experiments.md)

面向搜索、广告和推荐排序的 PyTorch 学习与研究项目，独立实现 SlimPer 公开论文中的主要结构。项目提供模块化特征定义、请求级数据输入、多任务训练、预测导出、注意力检查和消融实验入口。接口组织参考 DeepCTR 的易用性设计。[SlimPer 论文](https://arxiv.org/abs/2607.12281) · [DeepCTR](https://github.com/shenweichen/DeepCTR)

## 开始使用

在仓库根目录使用 Python 3.10 及以上版本执行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python examples/quickstart.py
```

快速示例使用人工生成的数据，展示数据构造、训练更新、检查点保存与加载、候选物品概率预测。更完整的命令行流程如下。

```bash
slimper make-demo --output data/demo --requests 96
slimper train --train data/demo/train.jsonl --valid data/demo/valid.jsonl \
  --schema data/demo/schema.json --config configs/small.json \
  --output artifacts/model.pt
slimper predict --checkpoint artifacts/model.pt --data data/demo/test.jsonl \
  --output artifacts/predictions.jsonl
slimper evaluate --checkpoint artifacts/model.pt --data data/demo/test.jsonl
slimper explain --checkpoint artifacts/model.pt --data data/demo/test.jsonl \
  --output artifacts/attention.json
```

输出文件逐行记录请求编号、候选编号和各任务的预测概率。`explain` 导出第一条请求的逐层注意力，便于观察不同候选如何选择历史证据。

## 阅读顺序

1. 从 `examples/requests.jsonl` 和 `examples/schema.json` 理解一条请求如何包含多候选与历史。
2. 阅读 `config.py`，了解特征词表、共享 embedding 和模型维度。
3. 阅读 `model.py` 的 `FeatureTokenizer`，理解稀疏、事件、稠密三类输入。
4. 阅读 `layers.py` 的 `SlimPerLayer`，沿公式编号查看选择、匹配与残差更新。
5. 阅读 `training.py`，了解缺失标签、补齐候选、预测输出与模型保存。
6. 使用 `scripts/ablate.py` 比较结构组件对验证集指标的影响。

## 实现范围

每个候选拥有固定大小的知识库，同一请求的用户侧特征与历史只编码一次。每层从原始用户 token 中选取证据，与知识库生成的模板做点积匹配，再融合稠密信息更新知识库。

公开论文没有给出完整的生产训练配置。这里使用 AdamW、小型 SiLU MLP、对数时间桶和因果卷积作为明确的工程选择。`configs/paper_feed.json` 与 `configs/paper_reels.json` 对齐论文公布的五个主要结构维度，其他参数见架构说明。生产实验的复现依赖原始数据与训练基础设施。

MovieLens 转换脚本提供可公开获取的数据实验入口，目标是预测已评分物品是否获得四星及以上评价。全局时间切分与严格早于预测时点的历史约束用于控制标签泄漏。数据下载和使用遵循 GroupLens 的条款。[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

## 验证

```bash
python -m pytest -q
ruff check .
```

检查覆盖张量形状、反向梯度、空历史、补齐掩码、多候选一致性、因果上下文、时间切分、检查点及完整命令行流程。研究结论需要在指定数据集、超参数和硬件条件下另行实验。
