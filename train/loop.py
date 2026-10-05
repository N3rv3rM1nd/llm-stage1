import os
import sys
import math
import numpy as np

import torch
import torch.nn.functional as F
import torch.nn as nn

# 先第三方/标准库，再本项目
from model.model import GPT
from data.preprocess import TokenDataset

def get_batch(ds: TokenDataset, batch_size: int, generator: torch.Generator):
    
    idx = torch.randint(0, ds.num_samples, (batch_size, ), generator=generator).tolist() # generator可复现
    # 循环generator取数只会让每个batch样本一样
    batch_sam = [ds[i] for i in idx]
    xb = torch.stack([s[0] for s in batch_sam], dim=0)
    yb = torch.stack([s[1] for s in batch_sam], dim=0)
    return xb, yb

def get_lr(steps: int, warm_steps: int, total_steps: int, lr_min: float, lr_max: float) -> float:
    if steps < warm_steps:
        return float(lr_max * (steps + 1) / warm_steps)
    denom = max(1, total_steps - warm_steps)       
    progress = (steps - warm_steps) / denom
    progress = min(max(progress, 0.0), 1.0)         
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress)))

def train(model: nn.Module, ds: TokenDataset, ds_val: TokenDataset, steps: int, 
          lr_min: float, lr_max: float, betas: tuple[float, float], log_every: int, 
          weight_decay:float, eval_every: int, batch_size: int, micro_batch: int, 
          warm_steps: int, generator: torch.Generator, generator_val: torch.Generator, 
          save_every: int, save_path: str, device: torch.device, 
          resume_path: str | None = None):
    start_step = 0
    if resume_path is not None and os.path.exists(resume_path):
        ckpt = load_ckpt(resume_path, device=device)
        model = ckpt["model"]
        optimizer = ckpt["optimizer"]
        generator = ckpt["gen"]
        generator_val = ckpt["gen_val"]
        start_step = ckpt["step"]
        print(f'ckpt at {resume_path} is loaded at step {ckpt["step"]}')
    else:
        # optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        optimizer = GPT.configure_optimizers(model, lr=lr_min, betas=betas, weight_decay=weight_decay)
        # AdamW方法的权重衰减系数统一设定没法对所有参数产生正效应，
        # 需要分开指定，这一模块应该定义在模型侧（参数都要从模型侧取出）
    model.train()
    vocab_size = model.vocab_size
    config = {
                "vocab_size": model.vocab_size,
                "block_size": model.block_size,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_layers": model.n_layers,
                "d_ff": model.d_ff,
            }

    assert batch_size % micro_batch == 0, f'batch_size % micro_batch != 0'

    for step in range(start_step, steps):
        optimizer.zero_grad()
        
        # 更改optimizer参数直接访问param_groups
        lr = get_lr(step, warm_steps=warm_steps, total_steps=steps, 
                    lr_min=lr_min, lr_max=lr_max)
        for p in optimizer.param_groups:
            p["lr"] = lr

        total_loss = 0.0
        grad_accum = batch_size // micro_batch
        # micor_batch 用时间换显存；loss.backward()天然累积而非覆盖
        for _ in range(grad_accum):
            xb, yb = get_batch(ds, batch_size=micro_batch, generator=generator)
            xb = xb.to(device); yb = yb.to(device)
            outb = model(xb)
            # F.cross_entropy只对microbatch做了平均 总体相加还要再平均
            loss = F.cross_entropy(outb.reshape(-1, vocab_size), yb.reshape(-1)) / grad_accum
            total_loss += loss.item()
            loss.backward()
        optimizer.step()
        if step % log_every == 0:
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.norm() ** 2
            total_norm = total_norm ** 0.5
            print(f'step: {step} | loss: {total_loss} | total_norm: {total_norm.item()}')
        if step % eval_every == 0: # nograd 防止梯度图浪费
            with torch.no_grad():
                model.eval()
                loss_val_avg = 0.0
                for _ in range(5):
                    xb_val, yb_val = get_batch(ds_val, 
                                               batch_size=batch_size, 
                                               generator=generator_val)
                    xb_val = xb_val.to(device); yb_val = yb_val.to(device)
                    outb_val = model(xb_val)
                    loss_val = F.cross_entropy(outb_val.reshape(-1, vocab_size), yb_val.reshape(-1))
                    loss_val_avg += loss_val.item()
                print(f'step: {step} | train_loss: {total_loss} | val_loss: {loss_val_avg / 5}')
            model.train()
        if step % save_every == 0 or step == steps - 1:
            
            save_ckpt(save_path, model, optimizer, step, 
                      epoch=1, seed=2003, config=config, 
                      gen=generator, gen_val=generator_val)

def load_ckpt(path: str, device: torch.device, strict: bool = True):
    ckpt = torch.load(path, map_location=device)
    # torch.Generator()默认是CPU generator，set_state()只接受CPU数据
    cfg = ckpt["config"]

    model = GPT(vocab_size=cfg["vocab_size"],
                block_size=cfg["block_size"], 
                d_model=cfg["d_model"],
                n_heads=cfg["n_heads"],
                n_layers=cfg["n_layers"],
                d_ff=cfg["d_ff"],
                ).to(device)
    model.load_state_dict(ckpt["model"], strict=strict)    

    # optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
    optimizer = GPT.configure_optimizers(model, lr=0.0, betas=(0.95, 0.99), weight_decay=0.0)
    optimizer.load_state_dict(ckpt["optimizer"])

    gen = torch.Generator()
    gen.set_state(ckpt["gen_state"].cpu()) # set_state()返回None 不能合成一行
    gen_val = torch.Generator()
    gen_val.set_state(ckpt["gen_val_state"].cpu())

    return {
        "model": model,
        "optimizer": optimizer,
        "gen": gen,
        "gen_val": gen_val,
        "step": ckpt["step"] + 1,
        "epoch": ckpt["epoch"],
        "seed": ckpt["seed"],
        "config":ckpt["config"]
    }

def save_ckpt(path: str, model: nn.Module, optimizer: torch.optim.Optimizer, 
              step: int, epoch: int, seed: int, config: dict, 
              gen: torch.Generator, gen_val: torch.Generator):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "gen_state": gen.get_state(),
        "gen_val_state": gen_val.get_state(),
        "step": step,
        "epoch": epoch,
        "seed": seed,
        "config": config,
    }
    # 不直接用torch.save()的原因：os.replace是原子操作在缓存区中不会因为中断覆盖旧的checkpoint
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

    

def overfit_single_batch(model: nn.Module, x: torch.Tensor, y: torch.Tensor, 
                         steps: int, lr: float, log_every: int):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    vocab_size = model.vocab_size
    
    for step in range(steps):
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out.reshape(-1, vocab_size), y.reshape(-1)) # logits.shape x.shape哪一个能拿到vocab_size
        loss.backward()
        optimizer.step()
        if step % log_every == 0:
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.norm() ** 2
            total_norm = total_norm ** 0.5
            print(f'step: {step} | loss: {loss.item()} | total_norm: {total_norm.item()}')# loss是带grad_fn的张量

