# Multi‑Head‑Attention 完整演算笔记
> 实验条件
> - torch seed = 123
> - 输入 batch shape：`[2, 6, 3]`，2条完全相同样本，6个token，输入维度3
> - 超参：`d_in=3, d_out=2, num_heads=2, head_dim = d_out//num_heads = 1, context_length=6, dropout=0.0, qkv_bias=False`
> - 因果自注意力（带上三角掩码，不能看到未来token）

## 1、完整可运行 Python 代码
```python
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
```

## 2、代码逐块解释
### 2.1 `__init__`初始化
1. **权重校验**：`d_out % num_heads ==0`，保证可以均分每个头的维度`head_dim`。
2. **QKV三个Linear层**：把输入`d_in`映射到输出总维度`d_out`；不使用bias。
3. **`out_proj`输出投影层**：把拼接后的多头特征再次做线性变换，融合多头信息。
4. **因果掩码mask**：`torch.triu(..., diagonal=1)`生成上三角矩阵，`diagonal=1`代表主对角线上方全部为1；注册为buffer，不参与梯度更新。

### 2.2 forward前向传播逐行解释
|代码行|说明|
|---|---|
|`b, num_tokens, d_in = x.shape`|解析输入维度，batch大小、token数量、输入特征维度|
|`keys = W_key(x)`|QKV投影：每个token映射到`d_out`维度，输出`[b,num_tokens,d_out]`|
|`.view(b, num_tokens, num_heads, head_dim)`|把最后一维`d_out`拆分为`num_heads × head_dim`；**view只改变维度解释，不复制内存**|
|`.transpose(1,2)`|交换`num_tokens`和`num_heads`；维度变为`[b, num_heads, num_tokens, head_dim]`，把head放到靠近batch的维度，方便批量矩阵运算|
|`attn_scores = queries @ keys.transpose(2,3)`|`Q @ K^T`点积，得到每个头每个token之间的相似度分数，输出`[b,num_heads,N,N]`|
|`masked_fill_(mask_bool,-inf)`|掩码，未来token位置填充负无穷，softmax后权重趋近0，实现因果|
|`softmax(attn_scores/sqrt(head_dim), dim=-1)`|按key维度做softmax归一化；除以根号head_dim做缩放，防止点积数值过大梯度消失|
|`attn_weights @ values`|注意力权重对value加权求和，得到每个头的输出向量|
|`.transpose(1,2)`|把维度换回`[b, num_tokens, num_heads, head_dim]`|
|`contiguous()`|transpose后张量内存非连续；不做contiguous直接调用view会报错|
|`.view(b,num_tokens,d_out)`|把`num_heads × head_dim`重新合并回`d_out`维度|
|`out_proj(context_vec)`|多头结果融合，得到最终输出|

> ⚠️关键易错点
> 1. view不改变数据，只改变维度解读；transpose改变元素顺序，造成内存不连续。
> 2. 标准MHA不是concat拼接头，而是`view`折叠维度，总输出维度始终等于`d_out`，不会膨胀。
> 3. 因果掩码只作用于attention score阶段，**不能作用softmax之后**。

## 3、完整演算全过程（包含完整batch两个样本）
> 注意：输入两条样本完全一致，张量`batch[0]`与`batch[1]`每一步数值完全相同。

### 输入张量
shape：`torch.Size([2,6,3])`
```
tensor([[[0.4300, 0.1500, 0.8900],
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
         [0.0500, 0.8000, 0.5500]]])
```

### 初始化权重（seed=123）
```
W_query.weight:
[[-0.2354,  0.0191, -0.2867],
 [ 0.2177, -0.4919,  0.4232]]

W_key.weight:
[[-0.4196, -0.4590, -0.3648],
 [ 0.2615, -0.2133,  0.2161]]

W_value.weight:
[[-0.4900, -0.3503, -0.2120],
 [-0.1135, -0.4404,  0.3780]]

out_proj.weight:
[[-0.1668,  0.2270],
 [ 0.5000,  0.1317]]
out_proj.bias: [0.1934, 0.6825]
```

### 步骤1：QKV线性投影
```
keys = inputs @ W_key.T
queries = inputs @ W_query.T
values = inputs @ W_value.T
```
shape：`torch.Size([2, 6, 2])`
```
keys =
tensor([[[-0.5740,  0.2727],
         [-0.8709,  0.1008],
         [-0.8628,  0.1060],
         [-0.4789,  0.0051],
         [-0.4744,  0.1696],
         [-0.5888, -0.0388]],

        [[-0.5740,  0.2727],
         [-0.8709,  0.1008],
         [-0.8628,  0.1060],
         [-0.4789,  0.0051],
         [-0.4744,  0.1696],
         [-0.5888, -0.0388]]])

queries =
tensor([[[-0.3536,  0.3965],
         [-0.3021, -0.0289],
         [-0.3015, -0.0232],
         [-0.1353, -0.0978],
         [-0.2052,  0.0870],
         [-0.1542, -0.1499]],

        [[-0.3536,  0.3965],
         [-0.3021, -0.0289],
         [-0.3015, -0.0232],
         [-0.1353, -0.0978],
         [-0.2052,  0.0870],
         [-0.1542, -0.1499]]])

values =
tensor([[[-0.4519,  0.2216],
         [-0.7142, -0.1961],
         [-0.7127, -0.1971],
         [-0.3809, -0.1557],
         [-0.4861, -0.1597],
         [-0.4213, -0.1501]],

        [[-0.4519,  0.2216],
         [-0.7142, -0.1961],
         [-0.7127, -0.1971],
         [-0.3809, -0.1557],
         [-0.4861, -0.1597],
         [-0.4213, -0.1501]]])
```

### 步骤2：view拆分多头
shape：`torch.Size([2, 6, 2, 1])`
```
keys =
tensor([[[[-0.5740], [ 0.2727]],
         [[-0.8709], [ 0.1008]],
         [[-0.8628], [ 0.1060]],
         [[-0.4789], [ 0.0051]],
         [[-0.4744], [ 0.1696]],
         [[-0.5888], [-0.0388]]],

        [[[-0.5740], [ 0.2727]],
         [[-0.8709], [ 0.1008]],
         [[-0.8628], [ 0.1060]],
         [[-0.4789], [ 0.0051]],
         [[-0.4744], [ 0.1696]],
         [[-0.5888], [-0.0388]]]])
```
> queries、values结构、数值完全同上。

### 步骤3：transpose(1,2) 头维提前
shape：`torch.Size([2, 2, 6, 1])`
```
keys =
tensor([[[[-0.5740], [-0.8709], [-0.8628], [-0.4789], [-0.4744], [-0.5888]],
         [[ 0.2727], [ 0.1008], [ 0.1060], [ 0.0051], [ 0.1696], [-0.0388]]],

        [[[-0.5740], [-0.8709], [-0.8628], [-0.4789], [-0.4744], [-0.5888]],
         [[ 0.2727], [ 0.1008], [ 0.1060], [ 0.0051], [ 0.1696], [-0.0388]]]])
```
> queries、values结构数值同上。

### 步骤4：计算注意力分数 `queries @ keys.transpose(2,3)`
shape：`torch.Size([2, 2, 6, 6])`
`attn_scores[0]`与`attn_scores[1]`完全一致。
```
# head 0
[[ 0.2030,  0.3080,  0.3050,  0.1690,  0.1680,  0.2080],
 [ 0.1730,  0.2630,  0.2610,  0.1450,  0.1430,  0.1780],
 [ 0.1730,  0.2630,  0.2600,  0.1440,  0.1430,  0.1780],
 [ 0.0780,  0.1180,  0.1170,  0.0650,  0.0640,  0.0800],
 [ 0.1180,  0.1790,  0.1770,  0.0980,  0.0970,  0.1210],
 [ 0.0880,  0.1340,  0.1330,  0.0740,  0.0730,  0.0910]],
# head 1
[[ 0.1080,  0.0400,  0.0420,  0.0020,  0.0670, -0.0150],
 [-0.0080, -0.0030, -0.0030, -0.0000, -0.0050,  0.0010],
 [-0.0060, -0.0020, -0.0020, -0.0000, -0.0040,  0.0010],
 [-0.0270, -0.0100, -0.0100, -0.0000, -0.0170,  0.0040],
 [ 0.0240,  0.0090,  0.0090,  0.0000,  0.0150, -0.0030],
 [-0.0410, -0.0150, -0.0160, -0.0010, -0.0250,  0.0060]]
```

### 步骤5：因果掩码
掩码矩阵：
```
[[False,  True,  True,  True,  True,  True],
 [False, False,  True,  True,  True,  True],
 [False, False, False,  True,  True,  True],
 [False, False, False, False,  True,  True],
 [False, False, False, False, False,  True],
 [False, False, False, False, False, False]]
```
mask位置填充`-inf`；两个batch全部执行此操作。

### 步骤6：缩放 softmax（scale=√1=1，dropout=0）
shape：`torch.Size([2, 2, 6, 6])`，batch0与batch1完全相同。
```
# head0 attn_weights
[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
 [0.4780, 0.5220, 0.0000, 0.0000, 0.0000, 0.0000],
 [0.3140, 0.3430, 0.3430, 0.0000, 0.0000, 0.0000],
 [0.2460, 0.2560, 0.2560, 0.2430, 0.0000, 0.0000],
 [0.1970, 0.2090, 0.2090, 0.1930, 0.1930, 0.0000],
 [0.1650, 0.1730, 0.1720, 0.1630, 0.1620, 0.1650]],
# head1 attn_weights
[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
 [0.4990, 0.5010, 0.0000, 0.0000, 0.0000, 0.0000],
 [0.3330, 0.3340, 0.3340, 0.0000, 0.0000, 0.0000],
 [0.2460, 0.2510, 0.2500, 0.2530, 0.0000, 0.0000],
 [0.2030, 0.2000, 0.2000, 0.1980, 0.2010, 0.0000],
 [0.1630, 0.1670, 0.1670, 0.1690, 0.1650, 0.1700]]
```

### 步骤7：`attn_weights @ values` 加权value + transpose(1,2)
shape：`torch.Size([2, 6, 2, 1])`
```
context_vec =
tensor([[[[-0.4519], [ 0.2216]],
         [[-0.5889], [ 0.0122]],
         [[-0.6313], [-0.0576]],
         [[-0.5685], [-0.0832]],
         [[-0.5541], [-0.0964]],
         [[-0.5311], [-0.1077]]],

        [[[-0.4519], [ 0.2216]],
         [[-0.5889], [ 0.0122]],
         [[-0.6313], [-0.0576]],
         [[-0.5685], [-0.0832]],
         [[-0.5541], [-0.0964]],
         [[-0.5311], [-0.1077]]]])
```

### 步骤8：contiguous + view合并多头
shape：`torch.Size([2, 6, 2])`
```
context_vec =
tensor([[[-0.4519,  0.2216],
         [-0.5889,  0.0122],
         [-0.6313, -0.0576],
         [-0.5685, -0.0832],
         [-0.5541, -0.0964],
         [-0.5311, -0.1077]],

        [[-0.4519,  0.2216],
         [-0.5889,  0.0122],
         [-0.6313, -0.0576],
         [-0.5685, -0.0832],
         [-0.5541, -0.0964],
         [-0.5311, -0.1077]]])
```

### 步骤9：out_proj输出投影层（带bias）最终输出
shape：`torch.Size([2, 6, 2])`
```
tensor([[[0.3190, 0.4858],
         [0.2943, 0.3897],
         [0.2856, 0.3593],
         [0.2693, 0.3873],
         [0.2639, 0.3928],
         [0.2575, 0.4028]],

        [[0.3190, 0.4858],
         [0.2943, 0.3897],
         [0.2856, 0.3593],
         [0.2693, 0.3873],
         [0.2639, 0.3928],
         [0.2575, 0.4028]]])
```

## 4、完整shape流转汇总表
|步骤|操作|张量shape|
|---|---|---|
|输入|batch输入|`[2, 6, 3]`|
|1|QKV线性投影|`[2, 6, 2]`|
|2|view拆分多头|`[2, 6, 2, 1]`|
|3|transpose(1,2)头维提前|`[2, 2, 6, 1]`|
|4|Q@K^T注意力分数|`[2, 2, 6, 6]`|
|5|因果掩码 + softmax|`[2, 2, 6, 6]`|
|6|attn_weights @ values + transpose(1,2)|`[2, 6, 2, 1]`|
|7|contiguous + view合并多头|`[2, 6, 2]`|
|8|out_proj输出投影|`[2, 6, 2]`|

## 5、关键知识点总结
1. Batch维度独立运算：batch中每条样本完全并行，计算互不干扰；本实验输入两份一样样本，输出也完全复制。
2. view只是重新解释维度；transpose改变内存排布，必须`contiguous()`才能view。
3. 标准Multi‑Head‑Attention不是concat各个头，而是均分`d_out`，最后view折叠，输出维度不变。
4. 因果掩码：只在attn_scores阶段设置`‑inf`，经过softmax实现看不到未来token。
5. 缩放因子$\sqrt{head\_dim}$：控制点积幅值，防止softmax输出过度尖锐。
