# Text → Token IDs 完整处理流程
Raw text(Unicode字符串): `Every effort moves you`

## 步骤 1：预分词 Pre-tokenization（Raw text --> text片段s）
正则表达式粗切，划定字节级合并边界<br>
**"Every effort moves you"** --> **["Every", " effort", " moves", " you"]**
> 说明：` effort` / ` moves` / ` you` 均**携带前置空格**，是 tiktoken 经典设计，空格绑定在单词前方。

## 步骤 2：逐个片段，独立转为 UTF-8 字节流(text片段s --> UTF-8 字节流s)

英文 ASCII 字符，1 字符对应 1 字节，4 组互相独立的字节序列：
1. `"Every"` → `[69,118,101,114,121]`
2. `" effort"` → `[32,101,102,102,111,114,116]`
3. `" moves"` → `[32,109,111,118,101,115]`
4. `" you"` → `[32,121,111,117]`

## 步骤 3：BBPE（Byte-level BPE）片段内部字节合并(UTF-8字节流 --> tokens)
BBPE 只在**每个text片段转化成的UTF-8字节流内部**，按照预训练 merges 优先级清单对字节流中每个字节所映射的字符执行合并；片段边界锁死，禁止跨片段合并。
1. 片段`Every`转化成的字节流`[69,118,101,114,121]` → 合并为子词 `"Every"`
2. 片段` effort`转化成的字节流`[32,101,102,102,111,114,116]` → 合并为子词 `" effort"`
3. 片段` moves`转化成的字节流`[32,109,111,118,101,115]` → 合并为子词 `" moves"`
4. 片段` you`转化成的字节流`[32,121,111,117]` → 合并为子词 `" you"`

合并完成，字节组转回 UTF-8 字符串，得到**子词 Token 列表（字符串形式 token）**
```
["Every", " effort", " moves", " you"]
```
> [!NOTE]<br>
> 疑问：<br>
> 在使用BBPE算法对每个text片段转化成的字节流内部的字节进行合并时，BBPE 并不会直接在十进制字节数组(字节流)上操作，而是先通过一个 字节到可打印字符的映射表（bytes_to_unicode）把每个字节映射成一个 Unicode 字符。比如Every[69,118,101,114,121]，映射结果恰好就是 ['E', 'v', 'e', 'r', 'y']，但具体的合成并是发生在字节流内部的字节还是发生在映射的Unicode表中的unicode字符呢？究竟是下面的哪种情况：
> - 字节流内部的字节合并，然后将合并的字节组转化成字符串（token）
> - Unicode表中的unicode字符合并，直接合成字符串（token）**目前的理解**

## 步骤 4：Vocab 词表查表，Token 字符串映射为 Token ID

GPT2 词表真实映射：

- `"Every"` → `6109`
- `" effort"` → `3627`
- `" moves"` → `6116`
- `" you"` → `345`

✅ 最终 Tokenized Text（送入 Embedding 层的整数序列）

```
[6109, 3627, 6116, 345]
```

# 完整链路汇总（BBPE和还原字节组部分参考疑问）

```
Raw原始Unicode字符串
    ↓
预分词（正则字符串粗切，划定合并边界）→ ["Every", " effort", " moves", " you"]
    ↓
逐个片段独立转为UTF-8字节流（4组隔离字节流）
    ↓
BBPE：仅片段内部执行字节合并，不能跨片段合并
    ↓
还原字节组 → 子词字符串token列表
    ↓
Vocab查表映射 → Token IDs：[6109, 3627, 6116, 345]
    ↓
Tokenized text送入GPT模型Embedding层
```

# 核心要点笔记

1. 预分词操作对象：Unicode 字符串，作用是划定 BBPE**合并禁区**，不属于 BBPE 算法本体。
2. BBPE 算法本体：**对 UTF-8 字节流里的字节单元执行合并**。
3. 术语区分：子词字符串 = token；查表得到的整数 = token ID；模型张量只接收 token ID。
4. 前置空格设计：`" effort"` 的空格是字节 32，保存在 token 内部，`"effort"` 和 `" effort"` 是两个完全不同的 token，token ID 不相同。