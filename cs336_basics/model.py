import torch
from torch import nn
from math import sqrt
from einops import rearrange, einsum

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()

        weight = torch.empty((out_features, in_features), device=device, dtype=dtype)
        self.weight = nn.Parameter(weight)
        # TODO 用 torch.nn.init.trunc_normal_ 初始化 self.weight
        std=sqrt(2.0 / (in_features + out_features))
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3*std, b=3*std)
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        weight = torch.empty(
            (num_embeddings, embedding_dim),
            device=device,
            dtype=dtype,
        )
        self.weight = nn.Parameter(weight)
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        # TODO 保存 eps，创建形状为 [d_model]、初值全 1 的可训练 weight。
        self.eps = eps
        weight = torch.ones(d_model, device=device, dtype=dtype)
        self.weight = nn.Parameter(weight)
    def forward(self, x):
        # TODO 转 float32，沿最后一维归一化，乘 weight，再转回输入 dtype。
        origin_xtype = x.dtype
        x = x.float()
        x = x * (x.pow(2).mean(-1, keepdim=True) + self.eps).rsqrt()
        x = x * self.weight
        return x.to(dtype=origin_xtype)


def silu(x):
    # TODO 用 x 和 torch.sigmoid(x) 实现。
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        # TODO 复用你的 Linear，创建 w1、w3: d_model -> d_ff
        # 以及 w2: d_ff -> d_model。
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x):
        # TODO 计算 w2(silu(w1(x)) * w3(x))。
        return self.w2(silu(self.w1(x)) * self.w3(x))


def softmax(x, dim):
    # TODO 沿 dim 减最大值、取 exp，再除以沿 dim 求出的总和。
    x = x - x.max(dim=dim, keepdim=True).values
    x = x.exp()
    return x / x.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(q, k, v, mask=None):
    # TODO 使用einstein notation 计算 QK^T / sqrt(d_k)，应用 mask，沿 key 轴做 softmax，再乘 V。
    d_k = q.size(-1)
    attn_weights = einsum(q,k, "... d_q d, ... d_k d-> ... d_q d_k") / (d_k ** 0.5)
    if mask is not None:
        attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
    attn_weights = softmax(attn_weights, dim=-1)
    return einsum(attn_weights, v, "... d_q d_k, ... d_k d_v -> ... d_q d_v")

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        # TODO 预计算各位置的 sin/cos，用 register_buffer 保存。
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        pair_dims = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
        inv_freq = theta ** (-pair_dims / d_k)

        angles = einsum(positions, inv_freq, "pos, pair -> pos pair")
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.register_buffer("cos", angles.cos(), persistent=False)
    def forward(self, x, token_positions):
        # TODO 用 token_positions 查表，旋转最后一维中相邻的分量对。
        c=self.cos[token_positions].to(x.dtype)
        s=self.sin[token_positions].to(x.dtype)
        even = x[..., ::2]
        odd = x[..., 1::2]
        rot_even = even * c - odd * s
        rot_odd = even * s + odd * c
        x = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
        return x


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, rope=None, device=None, dtype=None):
        super().__init__()
        # TODO 创建 q_proj、k_proj、v_proj、output_proj，保存 num_heads 和 rope。
        self.num_heads = num_heads
        self.rope = rope
        d_qk = d_model // num_heads
        d_v = d_model // num_heads
        self.q_proj = Linear(d_model, d_qk * num_heads, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_qk * num_heads, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_v * num_heads, device=device, dtype=dtype)
        self.output_proj = Linear(d_v * num_heads, d_model, device=device, dtype=dtype)
    def forward(self, x, token_positions=None):
        # TODO 投影 Q/K/V，拆头，给 Q/K 加 RoPE，构造因果 mask，
        # 调用 scaled_dot_product_attention，合头并做输出投影。
        seq_len = x.size(-2)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = rearrange(q, "... s (h d) -> ... h s d", h=self.num_heads)
        k = rearrange(k, "... s (h d) -> ... h s d", h=self.num_heads)
        v = rearrange(v, "... s (h d) -> ... h s d", h=self.num_heads)
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            positions=token_positions.unsqueeze(-2)
            q = self.rope(q, positions)
            k = self.rope(k, positions)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        attn_output = scaled_dot_product_attention(q, k, v, mask)
        attn_output = rearrange(attn_output, "... h s d -> ... s (h d)")
        output = self.output_proj(attn_output)
        return output

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta):
        super().__init__()

        rope = None
        if theta is not None:
            rope = RotaryPositionalEmbedding(
                theta=theta,
                d_k=d_model // num_heads,
                max_seq_len=max_seq_len,
            )

        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope=rope)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        # x 和输出的形状都是 [B, T, d_model]
        # TODO 先对 x 做 RMSNorm，再做 attention，最后加回 x 得到 h
        # TODO 对 h 做第二次 RMSNorm，再做 SwiGLU，最后加回 h
        h = x + self.attn(self.ln1(x))
        h = h + self.ffn(self.ln2(h))
        return h


class TransformerLM(nn.Module):
    def __init__(
        self, vocab_size, context_length, d_model,
        num_layers, num_heads, d_ff, rope_theta,
    ):
        super().__init__()

        self.token_embeddings = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                max_seq_len=context_length,
                theta=rope_theta,
            )
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, token_ids):
        # TODO 用 token_embeddings 把 [B, T] 变成 [B, T, d_model]
        x = self.token_embeddings(token_ids)
        # TODO 遍历 self.layers，每层的输出作为下一层的输入
        for layer in self.layers:
            x = layer(x)
        # TODO 经过 ln_final 和 lm_head，返回 [B, T, vocab_size] 的 logits
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x
