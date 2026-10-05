import pickle
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.loop import load_ckpt
from model.model import GPT
from data.preprocess import TokenDataset

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(__file__).absolute().parent
    with open(path / 'data' / 'dict.pkl', mode='rb') as f:
        loaded_data = pickle.load(f)
    vocab_size = loaded_data["vocab_size"]
    dtype = loaded_data["dtype"]
    itos = loaded_data["itos"]
    stoi = loaded_data["stoi"]
    ckpt = load_ckpt(str(path / 'ckpt_2000.pt'), device=device)
    model = ckpt["model"] 
    ds_val = TokenDataset(path / 'data' / 'val.bin', dtype=dtype, 
                          stride=512, block_size=512)
    gen_val = torch.Generator(device=device).manual_seed(2003)
    text, _ = ds_val[0]
    text = text.unsqueeze(0).to(device) # B维
    output_idx = model.generate(text, 10, 5, gen_val).tolist()[0]
    output = ''.join(itos[i] for i in output_idx)
    input = ''.join(itos[i] for i in text.squeeze(0).tolist())
    
    print(f'input is: {input}')    
    print(f'output is: {output}')