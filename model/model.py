# 有参数的东西 = 类(Module);纯计算 = 函数
from __future__ import annotations

import numpy
import sys
import os 
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

def build_causal_mask(T: int, device: torch.device | None = None) -> torch.Tensor: #tensor vs Tensor
    '''
        Ture means the tokens kept 
    '''
    # torch.device加上None防止报错，自动匹配运行设备
    # assert T<=0, f"T<=0" # 放到__init__检查而不是forward中

    # 因果掩码的dtype怎么对齐模型侧，只输出bool
    m = torch.full((T, T), True, dtype=torch.bool, device=device)# .to(device) # 显式指定bool类型
    mask = torch.tril(m, diagonal=0)
    return mask

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, 
                                 v: torch.Tensor, mask: torch.Tensor | None = None, 
                                 ) -> torch.Tensor:
    scores = torch.einsum('bhqd,bhkd->bhqk', q, k)
    Dim = q.shape[-1]
    scores = scores * (Dim ** -0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min) # exp(0)=1
    scores_softmax = torch.softmax(scores, dim=-1)
    att = scores_softmax @ v
    return att

def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    B, T, _ = x.shape # 冗余变量扔弃
    x = torch.reshape(x, (B, T, n_heads, -1))
    return x.transpose(-2, -3)

def merge_heads(x: torch.Tensor) -> torch.Tensor:
    B, _, T, _ = x.shape
    return x.transpose(1, 2).reshape(B, T, -1)

# 结构沿数据流推导
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, 
                 ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model % n_heads != 0"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_heads = d_model // n_heads

        self.W_q = nn.Parameter(torch.empty((d_model, d_model)))
        self.W_k = nn.Parameter(torch.empty((d_model, d_model)))
        self.W_v = nn.Parameter(torch.empty((d_model, d_model)))
        self.W_o = nn.Parameter(torch.empty((d_model, d_model)))
        self.b_q = nn.Parameter(torch.zeros(d_model))
        self.b_k = nn.Parameter(torch.zeros(d_model))
        self.b_v = nn.Parameter(torch.zeros(d_model))
        self.b_o = nn.Parameter(torch.zeros(d_model))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.W_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_k, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_v, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_o, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.W_q)
        bound = 1 / math.sqrt(fan_in)
        if self.b_q is not None:
            nn.init.uniform_(self.b_q, -bound, bound)
        if self.b_k is not None:
            nn.init.uniform_(self.b_k, -bound, bound)  
        if self.b_v is not None:
            nn.init.uniform_(self.b_v, -bound, bound)  
        if self.b_o is not None:
            nn.init.uniform_(self.b_o, -bound, bound)  

    @classmethod # 自动把所在类作为第一个参数传入
    def from_torch_mha(cls, mha: nn.MultiheadAttention):
        d_heads = mha.head_dim
        n_heads = mha.num_heads

        M = cls(d_heads*n_heads, n_heads).to(mha.in_proj_weight.device)
        with torch.no_grad():
            W_q, W_k, W_v = mha.in_proj_weight.chunk(3, dim=0)
            b_q, b_k, b_v = mha.in_proj_bias.chunk(3, dim=0)

            M.W_q.copy_(W_q)
            M.W_k.copy_(W_k)
            M.W_v.copy_(W_v)
            M.b_q.copy_(b_q)
            M.b_k.copy_(b_k)
            M.b_v.copy_(b_v)
            M.W_o.copy_(mha.out_proj.weight.detach())
            M.b_o.copy_(mha.out_proj.bias.detach())
        return M

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        # print(x.shape)
        q = split_heads(F.linear(x, self.W_q, self.b_q), self.n_heads)
        k = split_heads(F.linear(x, self.W_k, self.b_k), self.n_heads)
        v = split_heads(F.linear(x, self.W_v, self.b_v), self.n_heads)
        att = scaled_dot_product_attention(q, k, v, mask)
        return F.linear(merge_heads(att), self.W_o, self.b_o)

class Block(nn.Module): # block.parameter(), block.state_dict(), block.to('cuda'), block.train(), block.eval()
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.attentionblock = MultiHeadAttention(d_model, n_heads)
        self.mlp_in = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.mlp_out = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = x + self.attentionblock(self.norm1(x), mask)
        out = h + self.mlp_out(self.gelu(self.mlp_in(self.norm2(h))))
        return out


class GPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, d_model: int, 
                 n_heads: int, n_layers: int, d_ff: int,
                 ):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.register_buffer("mask", build_causal_mask(block_size)) # nn.Parameter()是可训练会被更新，跟随设备更换，保存在parameters()中 
                                                                    # nn.register_buffer则不会更新 直接赋值则是python属性不记录在parameters()
                                                                    # mask需要跟随设备一起移动
                                                                    # register_buffer()返回None

        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(d_model) # Pre-LN的final norm
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[-1] # 生成时idx是变长
        mask = self.mask[:T, :T] # 需要适配变长的idx
        
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm_f(x)
        x = self.head(x) # 交叉熵损失让softmax合并到loss中更便捷
        return x

    def configure_optimizers(self, lr: float, betas: tuple[float, float], weight_decay: float):
        para_dict = {pn: p for pn, p in self.named_parameters()}
        para_dict = {pn: p for pn, p in para_dict.items() if p.requires_grad}

        decay = [p for _, p in para_dict.items() if len(p.shape) >= 2]
        no_decay = [p for _, p in para_dict.items() if len(p.shape) < 2]

        optim_groups = [
            {'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0},
        ]
        return torch.optim.AdamW(optim_groups, lr=lr, betas=betas)

    @torch.no_grad() # 防止占用显存
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 top_k: int | None = None, generator: torch.Generator | None = None):
        was_training = self.training # 可能是eval状态进来，不能无条件退出时转回
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)[:, -1, :] # self.forward()会调用__call__()
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = logits.softmax(dim=-1) # 输出是logits需要经过softmax 
                                           # 而训练时没有这一步是因为融入到cross_entropy中
            idx_next = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.concat([idx, idx_next], dim=1) 
        self.train(was_training) # 训练中途调用需要开启训练
        return idx

# 静态检查 -> 局部语义测试 -> 逐位对拍 -> 连接性 -> 端到端 -> 基准数字
def test():
    q, k, v = torch.randn((2, 2, 4, 12)).chunk(3, dim=-1)
    mask = build_causal_mask(4)
    # out = scaled_dot_product_attention(q, k ,v, mask)
    # print(f'out[:, :, 0, :] == v[:, :, 0, :]? {torch.equal(out[:, :, 0, :], v[:, :, 0, :])}') 

    x = torch.randn((2, 4, 8))
    mha = nn.MultiheadAttention(8, 2, dropout=0, batch_first=1, bias=True)
    model = MultiHeadAttention.from_torch_mha(mha)
    output = model(x, mask)
    ref, _ = mha(x, x, x, need_weights=False, attn_mask=~mask) # mha 传入矩阵语义True代表被遮掩部分
    print(f'Is output equal to ref? {(ref - output).abs().max() < 1e-5}')
    print(f'ref: {ref}, output: {output}')

def test_static():
    b = Block(8, 2, 32)
    print(f'num of parameters is {sum(p.numel() for p in b.parameters())}')

def test_shape():
    b = Block(8, 2, 32)
    x = torch.randn(2, 4, 8)
    mask = build_causal_mask(4)
    out = b(x, mask)
    print(out.shape)

def test_causal(): # 在forward中未传入mask参数导致mask未启用
    b = Block(8, 2, 32)
    b.eval()
    x1 = torch.randn(2, 4, 8)
    mask = build_causal_mask(4)
    out1 = b(x1, mask)
    x2 = x1.clone()
    x2[:, 1:, :] = torch.randn_like(x2[:, 1:, :])
    out2 = b(x2, mask)
    print(f'{out1[:, 0, :] == out2[:, 0, :]}')

def test_grad():
    b = Block(8, 2, 32)
    x = torch.randn(2, 4, 8)
    mask = build_causal_mask(4)
    out = b(x, mask)
    loss = (out + 1).pow(2).mean()
    loss.backward()

    for name, p in b.named_parameters():
        assert p.grad is not None, f'the grad of {name} is None'
        assert p.grad.abs().sum() is not None, f'all grads of {name} is None'

def test_static_GPT():
    g = GPT(vocab_size=100, block_size=16, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    print(f'g.mask is {g.mask}')
    print(f'g.mask.shape is {g.mask.shape}; g.mask.dtype is {g.mask.dtype}')
    print(f'g.buffers.key() are {g._buffers.keys()}')
    print(f'num of parameters are {sum(p.numel() for p in g.parameters())}')
    print(f'is any parameter Nan? {any(torch.isnan(p).any() for p in g.parameters())}')

def test_shape_GPT():
    g = GPT(vocab_size=100, block_size=16, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    x = torch.randint(0, 100, (2, 16))
    out = g(x)
    assert out.shape == (2, 16, 100), f'out.shape is wrong.'

def test_causal_GPT():
    g = GPT(vocab_size=100, block_size=16, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    x1 = torch.randint(0, 100, (2, 16))
    x2 = x1.clone()
    x2[:, 1:] = torch.randint(0, 100, x1[:, 1:].shape)
    out1 = g(x1)
    out2 = g(x2)
    assert (out1[:, 0] - out2[:, 0]).abs().max() < 1e-5, f"out1[:, 0] isn't equal to out2[:, 0]"

def test_grad_GPT():
    g = GPT(vocab_size=100, block_size=16, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    x = torch.randint(0, 100, (2, 16))
    out = g(x)
    lab = torch.randint(0, 100, (2, 16))
    loss = F.cross_entropy(out.reshape(-1, 100), lab.reshape(-1)) # (N, C) (N, )
    loss.backward()
    for name, p in g.named_parameters():
        assert p.grad is not None, f'grad of {name} is None'
        assert p.grad.abs().sum() is not None, f'all grads of {name} is None'

def test_benchmark_num():
    g = GPT(vocab_size=100, block_size=16, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    x = torch.randint(0, 100, (2, 16))
    y = torch.randint(0, 100, (2, 16))
    loss = F.cross_entropy(g(x).reshape(-1, 100), y.reshape(-1))
    print(loss.item())
