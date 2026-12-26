# llm-stage1

从零实现的轻量级 Decoder-only GPT（Transformer）语言模型与训练基础流水线（PyTorch）。

## 内容概览

- **模型实现**（`model/model.py`）：从零编写因果掩码构造（`build_causal_mask`）、Scaled Dot-Product Attention、Multi-Head Attention、Pre-Norm Transformer Block 与 Decoder-only GPT 主干。
- **数据预处理**（`data/preprocess.py`）：基于 Shakespeare 文本语料（`shakespeare-dataset/`）构建字符/子词数据集与训练/验证切分。
- **训练与验证闭环**（`overfit.py`、`sample.py`、`train/`）：支持单 batch 过拟合 sanity check、训练收敛与断点续训验证，以及自回归文本采样生成。

## 快速运行

```bash
# 1. 单 batch 过拟合验证模型前反向正确性
python overfit.py

# 2. 采样生成
python sample.py
```
