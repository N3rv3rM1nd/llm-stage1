# input: /home/hejiarui/projects/llm-stage1/shakespeare-dataset/corpus.txt
# output: train.bin, val.bin, meta.pkl
# Invarient: len(ids) == len(text) decode(encode(corpus)) == corpus

# vocab从全量建立还是train，影响val字符是否出现在train中
from __future__ import annotations

import numpy as np
import sys
import os
import pickle
from pathlib import Path

os.environ.setdefault("Train_ratio", '0.7')
train_ratio = 0.8
STORY_DTYPE = np.uint16

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# 将文件读入到虚拟内存中，按访问顺序调取到内存中，避免了大数据放进内存占用
class TokenDataset(Dataset):
    def __init__(self, path: str, dtype, stride: int, block_size: int):
        super().__init__()
        
        assert block_size >= 1, f"block_size must >= 1, block_size = {block_size}"

        self.path = path
        self.dtype = dtype
        self.block_size = block_size
        self.itemsize = np.dtype(dtype).itemsize
        # 只读读取 pytorch对不可写numpy数组from_numpy报错：
        # The given NumPy array is not writable, and PyTorch does not support non-writable tensors
        self.data_mem = np.memmap(path, dtype=dtype, mode='r', shape=os.path.getsize(path) // self.itemsize)
        self.stride = stride
        # self.num_samples = (os.path.getsize(path) // self.itemsize - block_size) // stride
        self.n_bytes = os.path.getsize(path)
        self.num_samples = (self.n_bytes // self.itemsize - block_size - 1)//stride + 1


    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        # if index is
        
        x = self.data_mem[index * self.stride : index * self.stride + self.block_size].astype(np.int64)
        y = self.data_mem[index * self.stride + 1 : index * self.stride + self.block_size + 1].astype(np.int64)
        # return (x, y) 返回numpy数组，tensor的格式转换
        # 就发生在Dataloader的collate_fn自动转换上面，也就是每个batch发生转换
        # 返回的dtype和上游的模型要求是否符合，在哪里进行转换？
        # Dataset的__getitem__()中转换数据出口统一方便更改，需要out_dtype信息
        # collate_fn转换，多一个函数维护
        # 循环中得到batch转换，每一个batch发生转换，语义清除但容易漏掉
        return (torch.from_numpy(x), torch.from_numpy(y))


if __name__ == "__main__": # 模块被定义，引入时不会被执行

    corpus_txt = open(os.path.join(sys.path[0], 'shakespeare-dataset', 'corpus.txt'), mode='r').read()
    # print(len(corpus_txt.read()))

    # stoi itos char-level
    corpus_vocab = sorted(set(corpus_txt))
    # stoi = {corpus_vocab[i]: i for i in len(corpus_vocab)}
    stoi = {c: i for i, c in enumerate(corpus_vocab)}
    itos = [c for c in corpus_vocab]

    # stoi
    corpus_ids = []
    for line in corpus_txt:
        for s in line:
            corpus_ids.append(stoi[s])

    #itos
    corpus_retxt = ''
    for ids in corpus_ids:
        corpus_retxt += itos[ids]

    # print(f"Is retxt equal to txt? {corpus_retxt == corpus_retxt}")


    # clip -> train + val
    l = len(corpus_ids)
    # train_txt = corpus_ids[:int(l * float(os.environ["Train_ratio"]))]
    # val_txt = corpus_ids[int(l * float(os.environ["Train_ratio"])):]
    clip_idx = int(l * train_ratio)
    # print(type(os.environ["Train_ratio"]))
    train_ids = corpus_ids[:clip_idx]
    val_ids = corpus_ids[clip_idx:]

    # print(f"N_val: {len(val_ids)}; N_train: {len(train_ids)}")
    # print("".join(itos[i] for i in train_ids[:100]))
    path = os.path.join(sys.path[0], 'data')
    # pack to .bin
    np_train_ids, np_val_ids = np.array(train_ids, dtype=STORY_DTYPE), np.array(val_ids, dtype=STORY_DTYPE)
    np_train_ids.tofile(os.path.join(path, 'train.bin'))
    np_val_ids.tofile(os.path.join(path, 'val.bin')) # pathlib.Path才支持/组装路径 sys.path返回str
    # print(np_train_ids.dtype)
    np_train_ids_re = np.fromfile(os.path.join(path, 'train.bin'), dtype=STORY_DTYPE)
    # print(np_train_ids == np_train_ids_re)
    
    # pack to pkl
    dict_pkl = {'vocab_size': len(itos),
                'train_ratio': train_ratio,
                'dtype': np.uint16,
                'itos': itos,
                'stoi': stoi,
                }
    with open(os.path.join(path, 'dict.pkl'), 'wb') as f:
        pickle.dump(dict_pkl, f)

    with open(os.path.join(path, 'dict.pkl'), 'rb') as f:
        loaded_data = pickle.load(f)

    # print(loaded_data)

    itemsize = np.dtype(STORY_DTYPE).itemsize
    
    shape = (os.path.getsize(os.path.join(path, 'train.bin')) // itemsize,)
    train_mem = np.memmap(os.path.join(path, 'train.bin'), dtype=STORY_DTYPE, mode='r', shape=shape)
    # print(train_mem[:10])
    ds = TokenDataset(os.path.join(path, 'train.bin'), np.uint16, stride=1024, block_size=1024)
    # x0, y0 = ds[0]; x1, y1 = ds[1]
    # print(f'Is the same length? {len(x0) == len(y0)}')
    # print(f'Is the same token? {(x0[1:] == y0[:-1]).all()}')
    # print(''.join(itos[i] for i in x0))
    # print(''.join(itos[i] for i in y0))

    # with open('dict.pkl', 'rb') as f:
    #     loaded_data = pickle.load(f)
    # itos = loaded_data[itos]
    dl = DataLoader(ds, batch_size=4, shuffle=True)
    # print(type(dl))
    x0, y0 = next(iter(dl))
    # print(''.join(itos[i] for i in x0[0]))