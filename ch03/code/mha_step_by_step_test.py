import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # QKV 投影矩阵
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # 多头输出融合层
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # 注册因果掩码 buffer：上三角矩阵，对角线以上为1
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """
        x: [b, num_tokens, d_in]
        return: [b, num_tokens, d_out]
        """
        b, num_tokens, d_in = x.shape

        # ---------- 步骤1 QKV线性投影 ----------
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # ---------- 步骤2 view拆分多头 ----------
        # [b, num_tokens, d_out] -> [b, num_tokens, num_heads, head_dim]
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # ---------- 步骤3 transpose 将head维度提前 ----------
        # [b, num_tokens, num_heads, head_dim] -> [b, num_heads, num_tokens, head_dim]
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # ---------- 步骤4 计算注意力分数 Q @ K^T ----------
        attn_scores = queries @ keys.transpose(2, 3)

        # ---------- 步骤5 因果掩码：屏蔽未来位置 ----------
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # ---------- 步骤6 缩放 + softmax + dropout ----------
        scale_factor = keys.shape[-1] ** 0.5
        attn_weights = torch.softmax(attn_scores / scale_factor, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # ---------- 步骤7 加权values，再换回维度顺序 ----------
        # attn_weights @ values : [b, num_heads, num_tokens, head_dim]
        # transpose(1,2): -> [b, num_tokens, num_heads, head_dim]
        context_vec = (attn_weights @ values).transpose(1, 2)

        # ---------- 步骤8 contiguous + view 合并多头 ----------
        # transpose后内存不连续，必须contiguous才能view
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)

        # ---------- 步骤9 输出投影 ----------
        context_vec = self.out_proj(context_vec)
        return context_vec


if __name__ == "__main__":
    # 输入batch，2个样本，每个样本6个token，每个token3维
    batch = torch.tensor([
        [[0.4300, 0.1500, 0.8900],
         [0.5500, 0.8700, 0.6600],
         [0.5700, 0.8500, 0.6400],
         [0.2200, 0.5800, 0.3300],
         [0.7700, 0.2500, 0.1000],
         [0.0500, 0.8000, 0.5500]],
        [[0.4300, 0.1500, 0.8900],
         [0.5500, 0.8700, 0.6600],
         [0.5700, 0.8500, 0.6400],
         [0.2200, 0.5800, 0.3300],
         [0.7700, 0.2500, 0.1000],
         [0.0500, 0.8000, 0.5500]]
    ])

    torch.manual_seed(123)
    mha = MultiHeadAttention(
        d_in=3,
        d_out=2,
        context_length=6,
        dropout=0.0,
        num_heads=2,
        qkv_bias=False
    )
    output = mha(batch)
    print("final output shape:", output.shape)
    print(output)