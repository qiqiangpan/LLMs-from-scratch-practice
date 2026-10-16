# GPTModel类：ch04/code/ch04.ipynb
# TransformerBlock类：ch04/code/ch04.ipynb
# LayerNorm类：ch04/code/ch04.ipynb
# FeedForward类：ch04/code/ch04.ipynb
# GELU类：ch04/code/ch04.ipynb
# MultiHeadAttention类：ch03/code/ch03.ipynb

# generate_text_simple方法：ch04/code/ch04.ipynb

# 便于 ch05/code/ch05.ipynb 导入相关类和方法

import torch
import torch.nn as nn

# GPTModel类
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        # `device=in_idx.device`：`torch.arange(seq_len)` 生成的位置索引序列（张量）
        # 和输入张量 `in_idx` 放在同一个设备上（同 CPU / 同一张 GPU 卡）
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

# TransformerBlock类
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x

# LayerNorm类
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5 # 归一化过程中加到方差上，防止出现除零错误
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

# FeedForward类
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)

# GELU类
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))

# MultiHeadAttention类
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out  # 2
        self.num_heads = num_heads  # 2
        self.head_dim = d_out // num_heads  # Reduce the projection dim(1d) to match desired output dim(2d)

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)  # [2, 3]
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)  # [2, 3]
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)  # [2, 3]
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape  # [2, 6, 3]
        # As in `CausalAttention`, for inputs where `num_tokens` exceeds `context_length`,
        # this will result in errors in the mask creation further below.
        # In practice, this is not a problem since the LLM (chapters 4-7) ensures that inputs
        # do not exceed `context_length` before reaching this forward method.

        keys = self.W_key(x)  # inputs[2, 6, 3] @ W_key.T --> [2, 6, 2 ]
        queries = self.W_query(x)  # inputs[2, 6, 3] @ W_query.T --> [2, 6, 2 ]
        values = self.W_value(x)  # inputs[2, 6, 3] @ W_value.T --> [2, 6, 2 ]

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)  # [2, 6, 2 ] --> [2, 6, 2, 1]
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)  # [2, 6, 2 ] --> [2, 6, 2, 1]
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)  # [2, 6, 2 ] --> [2, 6, 2, 1]

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)  # [2, 6, 2, 1] --> [2, 2, 6, 1]
        queries = queries.transpose(1, 2)  # [2, 6, 2, 1] --> [2, 2, 6, 1]
        values = values.transpose(1, 2)  # [2, 6, 2, 1] --> [2, 2, 6, 1]

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head [2, 2, 6, 6]

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf) # masked_fill_() 是原地（iin-place）版本 masked_fill是非原地版本

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)  # [2, 2, 6, 6]

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)  # 先[2, 2, 6, 1]后[2, 6,  2, 1]

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)  # [2, 6, 2]
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec

# 文本生成方法 贪心解码（greedy decoding）
def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx is (batch_size, n_tokens) array of indices in the current context
    for _ in range(max_new_tokens): # 一次循环生成 1 个新 token ID，一共生成 max_new_tokens 个 token IDs

        # Crop current context if it exceeds the supported context size
        # E.g., if LLM supports only 5 tokens, and the context size is 10
        # then only the last 5 tokens are used as context
        # idx是一个batch 当idx中每个sample长度小于context_size时会直接返回整个原始序列（即 batch 不 Crop）
        idx_cond = idx[:, -context_size:]

        # Get the predictions 输出 logits 张量，shape `[batch_size, seq_len, vocab_size]`
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step(即每个sample最后一个token对应的logits向量)
        # (batch_size, n_tokens, vocab_size) becomes (batch_size, vocab_size)
        logits = logits[:, -1, :]

        # Apply softmax to get probabilities
        # 贪心解码可以省略 softmax，因为 argmax 找最大值，softmax 不会改变最大值的位置，只是数值缩放。
        # probas = torch.softmax(logits, dim=-1)  # (batch_size, vocab_size)

        # Get the idx of the vocab entry with the highest probability value
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch_size, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch_size, n_tokens+1)

    return idx