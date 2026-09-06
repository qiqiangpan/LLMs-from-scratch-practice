# Chapter 2: 处理文本数据
**Data preparation & sampling**
1. Creat LLM Tokenizer 
    - 文本分词(将文本拆分为tokens)
    - 将tokens转换为token IDs
    - 添加特殊上下文token
    - 字节对编码
2. 实现一个采样和数据加载策略（token IDs --> samples --> batchs）
   - 使用滑动窗口进行数据采样
3. Embedding layers
   - 构建词嵌入层（token IDs --> 嵌入向量）
   - 位置编码
## Book Content
- 2.1 理解词嵌入
- 2.2 文本分词
- 2.3 将 tokens 转换为token IDs
- 2.4 添加特殊上下文token
- 2.5 字节对编码（Byte pair encoding）
- 2.6 使用滑动窗口进行数据采样
- 2.7 构建词嵌入层
- 2.8 位置编码
- 2.9 本章摘要

### 词嵌入
**静态词嵌入**：如Word2Vec,一个词永久固定一套向量；训练完成后查表就结束，不看句子上下文
1. 给每个单词分配一组**完全随机的数字向量**。
2. 拿句子玩猜词游戏：给上下文猜中间词 / 给中间词猜周边词。
3. 猜得不对，就一点点修改这些数字。
4. 海量文本反复迭代，经常出现在相似语境的单词，数字就自动变得接近。
5. 训练完成：查表，单词直接读出这串数字

**上下文词嵌入**：如GPT架构的大模型内部的词嵌入,同一个词，不同句子得到不同向量；依赖 Transformer 注意力融合上下文信息<br>
LLM 在嵌入层将token IDs转化为embeddings(嵌入向量)，并在训练过程中进行更新。<br>
自回归预训练，预测下一个 token，和整个 Transformer 一起端到端训练（**整套模型一起训练，不预先单独训练某一个子模块，直接输入问题，得到答案**。）