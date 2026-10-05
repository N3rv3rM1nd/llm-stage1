# overfit -> train -> schedule -> accum -> ckpt 验证链路
import pickle
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# 常见随机源：1、PyTorch全局RNG（CPU） torch.manual_seed(seed)
    #        2、PyTorch全局RNG（CUDA， 每张卡一份） torch.cuda.manual_seed(seed)
    #        3、torch.Generator局部对象
    #        4、DataLoader多进程worker 
            # def work_init_fn(worker_id):
            #     seed = torch.initial_seed() % (2**32)
            #     np.random.seed(seed + worker_id)
            #     random.seed(seed + worker_id)
# import torch, numpy as np, random

# def set_seed(seed=42):
#     torch.manual_seed(seed)              # PyTorch CPU 全局
#     torch.cuda.manual_seed_all(seed)     # PyTorch CUDA 全局（所有卡）
#     np.random.seed(seed)                 # NumPy
#     random.seed(seed)                    # Python random
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False

# def worker_init_fn(worker_id):
#     seed = torch.initial_seed() % (2**32)
#     np.random.seed(seed + worker_id)
#     random.seed(seed + worker_id)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from model.model import GPT
from data.preprocess import TokenDataset
from train.loop import train

# 指定设备是训练端而非数据段任务
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(__file__).absolute().parent
    with open(path / 'data' / 'dict.pkl', mode='rb') as f:
        loaded_data = pickle.load(f)
    vocab_size = loaded_data["vocab_size"]
    dtype = loaded_data["dtype"]
    itos = loaded_data["itos"]
    model = GPT(vocab_size=vocab_size, block_size=512, 
                d_model=256, n_heads=8, n_layers=4, d_ff=512).to(device)
    ds = TokenDataset(path / 'data' / 'train.bin', dtype=dtype, 
                      stride=512, block_size=512)
    ds_val = TokenDataset(path / 'data' / 'val.bin', dtype=dtype, 
                      stride=512, block_size=512)
    gen = torch.Generator().manual_seed(2003) # torch.Generator 
                                            # 是 PyTorch中管理随机数状态的对象
                                            # 内部维护（seed + 推进步数）
    gen_val = torch.Generator().manual_seed(2003)
    train(model=model, ds=ds, ds_val=ds_val, 
          steps=2000, log_every=200, 
          eval_every=200, batch_size=32, micro_batch=8, 
          generator=gen, generator_val=gen_val, 
          device=device, save_every=500, save_path=str(path / 'ckpt_2000_once.pt'),
          lr_min=1e-4, lr_max=1e-3, warm_steps=500, 
          weight_decay=0.1, betas=(0.95, 0.99), resume_path=None)
    