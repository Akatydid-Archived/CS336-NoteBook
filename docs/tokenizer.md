## Tokenizer

Tokenizer 是一种基于大规模语料统计**学习**得到的、可逆的序列压缩机制。
它通过自动构建一个高频子串的词典，将原文本映射为**更短的、模型能够学习和处理的离散整数序列**。

Tokenizer 常用的衡量指标是压缩比（Compression Ratio），表示平均每个 token 能编码多少字节信息。

$$
Compression\ Ratio = \frac{原始字节数(bytes)}{Token 数}
$$

同时，Tokenizer 必须要考虑 OOV（Out of Vocabulary）的问题，例如，现在的 tokenizer 已经学到 "I"、"love"、"cats"、"." 这几个 token，如果输入 "I love elephants."，则无法解析 "elephants"，即 OOV。

近年来，Meta 的 MEGABYTE [[1]](#ref-1)、Byte Latent Transformer [[2]](#ref-2)，以及莱斯大学的 ByteFlow [[3]](#ref-3) 等研究探索 Tokenizer-free 的建模方法，通过直接处理字节或动态学习文本分块来平衡 OOV 和词表过长的 trade-off。

尽管 Tokenizer-free 发展迅速，但是训练 Tokenizer 仍然是业界主流的方法。因此，本文后续根据  [CS336](https://cs336.stanford.edu/) 课程，介绍 Byte-pair Encoding (BPE) [[4]](#ref-4) 的原理、实现与优化。

### BPE Training Introduction

Tokenizer 的训练过程通常分为以下六步。

（1）构建数据集；

（2）文本归一化预处理；

（3）定义最小编码单元（例如，Word / Character / Byte 等）；

（4）初始化词表 Vocabulary；

（5）训练，学习新 Token；

（6）得到最终的 Vocabulary + Tokenization Rule，用于模型训练。

本文采用 TinyStories[[5]](#ref-5) 和部分 OpenWebText[[6]](#ref-6) 数据集进行训练；BPE 本身依赖 Byte 级编码，词表最长初始至 256 即可；而整体训练的过程十分 Naive，查找 Token pair 并将最高频率的 pair 合并和加入词表，直至结束。

**Tips：**
* 优化合并步骤：Naive BPE 实现需要遍历整个 Vocabulary，如何增量更新？或如何并行计算？
* 定位并优化瓶颈：使用像 `cProfile` 或 `scalene` 等性能分析工具来找出瓶颈，并专注于优化这些瓶颈。
* Downscaling 低资源验证技巧：尽可能通过“**少量资源，快速验证**”的方法来加快开发速度，比如使用更小的数据集、更小的模型规模等。

**整体需求：**

<img src="images/requirement-assignment-1.png" alt="ra1" style="width: 60%;">

### Naive BPE Implementation

“merge 不应该跨越语言学的边界”

```python

```

```python

```

```python

```

### BPE Optimization

### Reference
<span id="ref-1"></span>[1] Yu L, Simig D, Flaherty C, et al. Megabyte: Predicting million-byte sequences with multiscale transformers[C]. Advances in Neural Information Processing Systems, 2023, 36: 78808-78823.

<span id="ref-2"></span>[2] Pagnoni A, Pasunuru R, Rodriguez P, et al. Byte latent transformer: Patches scale better than tokens[C]//Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2025: 9238-9258

<span id="ref-3"></span>[3] Deng C, Lokegaonkar S, Lockard C, et al. ByteFlow: Language modeling through adaptive byte compression without a tokenizer[EB/OL]. arXiv preprint arXiv:2603.03583, 2026.

<span id="ref-4"></span>[4] Gage P. A new algorithm for data compression[J]. The C Users Journal, 1994, 12(2): 23-38.

<span id="ref-5"></span>[5] Eldan R, Li Y. Tinystories: How small can language models be and still speak coherent english?[EB/OL]. arXiv preprint arXiv:2305.07759, 2023.

<span id="ref-6"></span>[6] A. Gokaslan, V. Cohen, E. Pavlick, and S. Tellex, “OpenWebText corpus.”[EB/OL]. 2019.
