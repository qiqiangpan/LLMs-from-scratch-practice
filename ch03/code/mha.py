# 把 ch03/code/ch03.ipynb中定义的MultiHeadAttention类提取到`mha.py`文件
# 便于ch04/code/ch04.ipynb导入MultiHeadAttention类
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out # 2
        self.num_heads = num_heads # 2
        self.head_dim = d_out // num_heads # Reduce the projection dim(1d) to match desired output dim(2d)

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias) # [2, 3]
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias) # [2, 3]
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias) # [2, 3]
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape # [2, 6, 3]
        # As in `CausalAttention`, for inputs where `num_tokens` exceeds `context_length`, 
        # this will result in errors in the mask creation further below. 
        # In practice, this is not a problem since the LLM (chapters 4-7) ensures that inputs  
        # do not exceed `context_length` before reaching this forward method.

        keys = self.W_key(x) # inputs[2, 6, 3] @ W_key.T --> [2, 6, 2 ]
        queries = self.W_query(x) # inputs[2, 6, 3] @ W_query.T --> [2, 6, 2 ]
        values = self.W_value(x) # inputs[2, 6, 3] @ W_value.T --> [2, 6, 2 ]

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim) # [2, 6, 2 ] --> [2, 6, 2, 1]
        values = values.view(b, num_tokens, self.num_heads, self.head_dim) # [2, 6, 2 ] --> [2, 6, 2, 1]
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim) # [2, 6, 2 ] --> [2, 6, 2, 1]

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2) # [2, 6, 2, 1] --> [2, 2, 6, 1]
        queries = queries.transpose(1, 2) # [2, 6, 2, 1] --> [2, 2, 6, 1]
        values = values.transpose(1, 2) # [2, 6, 2, 1] --> [2, 2, 6, 1]

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head [2, 2, 6, 6]

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights) # [2, 2, 6, 6]

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2) # 先[2, 2, 6, 1]后[2, 6,  2, 1]
        
        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out) # [2, 6, 2]
        context_vec = self.out_proj(context_vec) # optional projection

        return context_vec