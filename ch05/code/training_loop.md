# Training loop 流程图详细讲解：PyTorch 典型训练循环
![Training loop](./images/img_06.png)

这张图是一个**双层嵌套循环**：外层按 epoch 遍历，内层按 batch 遍历，每个 batch 内部完成 "清零→算损失→反向传播→更新权重"，跑完所有 batch 后做可选的进度追踪，再回到外层进入下一个 epoch。

## 整体结构（两层循环）

```
1) For each training epoch        ← 外层：一轮 = 完整遍历一遍训练集
   └─ 2) For each batch in training set   ← 内层：逐个batch取数据
        └─ 3~6) 每个batch的核心训练四步
   └─ 7~8) 可选：打印损失 / 生成样本查看
回到 1) 进入下一个epoch
```

## 逐层解释（配对应 PyTorch 代码）

### 1) For each training epoch（遍历每一轮）

外层循环，一个 epoch 就是把整个训练集完整过一遍（右侧注释：*One epoch is one complete pass over a training set*）。

```python
for epoch in range(num_epochs):
```

### 2) For each batch in training set（遍历每个批次）

内层循环，把训练集切成若干 batch 逐个取出。batch 数量 = 训练集样本数 ÷ batch_size（右侧注释）。

```python
for input_batch, target_batch in train_loader:
```

### 3) Reset loss gradients from previous batch（清零上一步梯度）

把上一个 batch 累积在参数上的梯度清零。PyTorch 梯度默认**累加**，不清零会把上一批的梯度叠加进来。

```python
optimizer.zero_grad()
```

> 
> 图里写 "from previous epoch" 是简略说法，实际是每个 batch 开始时清零上一个 batch 的梯度。

### 4) Calculate loss on current batch（在当前 batch 上计算损失）

前向传播算出 logits，和 target 算交叉熵损失。

```python
logits = model(input_batch)
loss = loss_fn(logits, target_batch)
```

### 5) Backward pass to calculate loss gradients（反向传播求梯度）

从 loss 出发反向传播，自动计算每个参数对 loss 的梯度，存入参数的 `.grad`。

```python
loss.backward()
```

### 6) Update model weights using loss gradients（用梯度更新权重）

优化器按梯度和学习率更新模型权重，完成一次参数调整。

```python
optimizer.step()
```

> 
> **步骤 3~6 被右侧大括号括起来，标注 "These are the usual steps used for training deep neural networks in PyTorch"**，这四步是每个 batch 的**核心必需动作**，缺一不可。

### 7) Print training and validation set losses（打印训练 / 验证损失）

每个 epoch 结束后（不是每个 batch），打印当前训练损失，并在验证集上算一次验证损失，观察 loss 是否下降、是否过拟合。**可选**，纯用于监控。

### 8) Generate sample text for visual inspection（生成样本人工查看）

让模型现场生成一段文本，肉眼检查输出是否逐渐通顺。**可选**，只用于直观观察训练效果。

> 
> **步骤 7、8 被右侧标注为 "Optional steps for tracking the training progress"**（追踪训练进度的可选步骤），不参与权重更新，删了也不影响训练本身。

## 右侧四个注释分别指向谁

表格

| 右侧注释 | 指向步骤 | 含义 |
| --- | --- | --- |
| One epoch is one complete pass over a training set | 步骤 1 | 一轮 = 完整遍历一遍训练集 |
| Number of batches = 训练集大小 ÷ 每个 batch 大小 | 步骤 2 | 一批有多少 batch 由 batch_size 决定 |
| These are the usual steps used for training ... in PyTorch | 步骤 3~6 | 核心训练四步 |
| Optional steps for tracking the training progress | 步骤 7~8 | 可选的进度监控 |

## 完整对应代码骨架

```python
for epoch in range(num_epochs):                 # 1) 外层 epoch
    model.train()
    for input_batch, target_batch in train_loader:   # 2) 内层 batch
        optimizer.zero_grad()                   # 3) 清零梯度
        logits = model(input_batch)             # 4) 前向
        loss = loss_fn(logits, target_batch)   # 4) 算损失
        loss.backward()                         # 5) 反向传播
        optimizer.step()                        # 6) 更新权重

    # 7) 可选：epoch结束后打印train/val损失
    # 8) 可选：生成样本文本查看
```

## 一句话总结

Training loop 流程图描述了标准训练循环：**外层 epoch、内层 batch，每个 batch 依次执行 "清零梯度→算交叉熵损失→反向传播→更新权重" 四步核心操作；每个 epoch 结束后可选地打印损失、生成样本来追踪进度，然后进入下一轮重复。**