import sys
import os
import pickle
import numpy as np
from pathlib import Path

from model.model import GPT
from data.preprocess import TokenDataset
from train.loop import overfit_single_batch
# 路径用__file__推导，不用os.getcwd否则会造成项目产物路径混乱
# 根目录、子目录、-m、IDE里跑
# sys.path.insert用于 import 同目录的模块 
#                            修python -m和直接运行差异 
#                            开发期用未安装的本地包 
#                            动态插件系统
ROOT = Path(__file__).resolve().parent # 绝对路径
DATA = ROOT / "data"

if __name__ == "__main__":
    pkl_path = DATA / "dict.pkl"
    with open(pkl_path, 'rb') as f: # read binary
        loaded_cfg = pickle.load(f)
    if 'vocab_size' in loaded_cfg:
        vocab_size = loaded_cfg['vocab_size']
    if 'itos' in loaded_cfg:
        itos = loaded_cfg['itos']
    if 'dtype' in loaded_cfg:
        dtype = loaded_cfg['dtype']
    if 'train_ratio' in loaded_cfg:
        train_ratio = loaded_cfg['train_ratio']
    model = GPT(vocab_size, block_size=1024, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    ds = TokenDataset(os.path.join(DATA, "train.bin"), dtype=dtype, stride=1024, block_size=1024)
    x0, y0 = ds[0]
    overfit_single_batch(model, x0.unsqueeze(0), y0.unsqueeze(0), steps=900, lr=0.001, log_every=50)

    # loss_1 = ln(vocab_size) step: 0 | loss: 15.591814041137695 | total_norm: 1.9211844205856323 reason: len(itos) does't synchronize to pkl file