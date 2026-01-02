# 数据准备指南

本指南详细介绍如何为 LoRA 微调准备训练数据。

## 目录

- [数据格式](#数据格式)
- [数据准备流程](#数据准备流程)
- [数据质量要求](#数据质量要求)
- [常见数据集](#常见数据集)
- [数据增强技巧](#数据增强技巧)

---

## 数据格式

### 推荐格式：JSONL

每行一个 JSON 对象，包含以下字段：

```json
{"instruction": "任务描述", "input": "输入内容（可选）", "output": "期望输出"}
```

#### 示例 1：翻译任务

```json
{"instruction": "将以下句子翻译成英文", "input": "今天天气很好", "output": "The weather is nice today"}
{"instruction": "将以下句子翻译成英文", "input": "我喜欢编程", "output": "I love programming"}
```

#### 示例 2：问答任务

```json
{"instruction": "回答以下问题", "input": "什么是机器学习？", "output": "机器学习是人工智能的一个子领域，使计算机能够从数据中学习并改进。"}
{"instruction": "回答以下问题", "input": "Python 的主要特点是什么？", "output": "Python 的主要特点包括：简洁易读、动态类型、丰富的库支持等。"}
```

#### 示例 3：文本生成（无输入）

```json
{"instruction": "写一首关于春天的诗", "input": "", "output": "春风拂面暖，花开满山岗。\n燕子归来时，万物皆生长。"}
{"instruction": "生成一个科幻故事开头", "input": "", "output": "2157年，人类殖民火星已经三十年了..."}
```

### 字段说明

| 字段 | 必需 | 说明 | 示例 |
|------|------|------|------|
| instruction | ✅ | 任务指令 | "将以下文本翻译成英文" |
| input | ❌ | 输入内容 | "今天天气很好" |
| output | ✅ | 期望输出 | "The weather is nice today" |

---

## 数据准备流程

### 第一步：收集原始数据

#### 方法 1：使用公开数据集

```python
from datasets import load_dataset

# 加载 Hugging Face 数据集
dataset = load_dataset("squad", split="train")

# 转换为标准格式
data = []
for item in dataset:
    data.append({
        "instruction": "根据上下文回答问题",
        "input": f"上下文：{item['context']}\n问题：{item['question']}",
        "output": item['answers']['text'][0]
    })
```

#### 方法 2：爬取网络数据

```python
import requests
from bs4 import BeautifulSoup

# 示例：爬取问答网站
# 注意：请遵守网站的 robots.txt 和使用条款
```

#### 方法 3：人工标注

使用标注工具如：
- [Label Studio](https://labelstud.io/)
- [Doccano](https://github.com/doccano/doccano)
- [Prodigy](https://prodi.gy/)

### 第二步：数据清洗

```python
import re

def clean_text(text):
    """清洗文本"""
    # 去除多余空白
    text = re.sub(r'\s+', ' ', text)

    # 去除特殊字符（根据需求调整）
    # text = re.sub(r'[^\w\s\u4e00-\u9fff]', '', text)

    # 去除首尾空格
    text = text.strip()

    return text

# 应用清洗
for item in data:
    item['instruction'] = clean_text(item['instruction'])
    item['input'] = clean_text(item.get('input', ''))
    item['output'] = clean_text(item['output'])
```

### 第三步：数据验证

```bash
# 使用提供的脚本验证数据
python scripts/prepare_data.py \
    --input_file raw_data.jsonl \
    --output_dir data/processed \
    --train_ratio 0.9
```

**脚本会自动：**
- ✅ 检查必需字段
- ✅ 验证数据格式
- ✅ 统计数据分布
- ✅ 分割训练/验证集
- ✅ 保存处理后的数据

### 第四步：数据分析

```python
# 分析数据长度分布
import matplotlib.pyplot as plt

lengths = [len(item['output']) for item in data]

plt.hist(lengths, bins=50)
plt.xlabel('输出长度（字符）')
plt.ylabel('样本数量')
plt.title('输出长度分布')
plt.savefig('output_length_distribution.png')
```

---

## 数据质量要求

### 数量要求

| 任务类型 | 最少样本 | 推荐样本 | 说明 |
|---------|---------|---------|------|
| 简单任务（分类、翻译） | 100-500 | 1000+ | 任务单一，模式简单 |
| 中等任务（QA、摘要） | 500-1000 | 5000+ | 需要理解和生成 |
| 复杂任务（对话、创作） | 1000+ | 10000+ | 需要复杂推理 |

### 质量标准

#### ✅ 高质量数据特征

1. **一致性**
   ```json
   // 好：格式统一
   {"instruction": "翻译成英文", "input": "你好", "output": "Hello"}
   {"instruction": "翻译成英文", "input": "谢谢", "output": "Thank you"}

   // 差：格式不一致
   {"instruction": "翻译", "input": "你好", "output": "Hello"}
   {"instruction": "请将下面的中文翻译成英文", "input": "谢谢", "output": "英文：Thank you"}
   ```

2. **准确性**
   - 输出必须正确
   - 避免事实性错误
   - 避免逻辑矛盾

3. **多样性**
   ```json
   // 好：覆盖多种场景
   {"instruction": "翻译成英文", "input": "今天天气很好", "output": "..."}
   {"instruction": "翻译成英文", "input": "我在学习编程", "output": "..."}
   {"instruction": "翻译成英文", "input": "这本书很有趣", "output": "..."}

   // 差：样本重复
   {"instruction": "翻译成英文", "input": "你好", "output": "Hello"}
   {"instruction": "翻译成英文", "input": "你好", "output": "Hello"}
   ```

4. **长度适中**
   - 输入：建议不超过 512 tokens
   - 输出：建议 50-200 tokens
   - 过长会增加训练难度和显存消耗

#### ❌ 常见数据问题

1. **标注错误**
   ```json
   // 错误示例
   {"instruction": "翻译成英文", "input": "你好", "output": "再见"}  // 输出不匹配
   ```

2. **格式不规范**
   ```json
   // 错误示例
   {"instruction": "", "input": "你好", "output": "Hello"}  // instruction 为空
   {"instruction": "翻译", "output": "Hello"}  // 缺少 input
   ```

3. **数据泄露**
   ```json
   // 错误示例：验证集数据在训练集中出现
   ```

---

## 常见数据集

### 中文数据集

| 数据集 | 任务类型 | 样本数 | 链接 |
|-------|---------|-------|------|
| BELLE | 通用指令 | 100万+ | [GitHub](https://github.com/LianjiaTech/BELLE) |
| Chinese-LLaMA-Alpaca | 通用指令 | 5万+ | [GitHub](https://github.com/ymcui/Chinese-LLaMA-Alpaca) |
| COIG | 通用指令 | 19万+ | [Hugging Face](https://huggingface.co/datasets/BAAI/COIG) |
| WebQA | 问答 | 4.2万+ | [GitHub](https://github.com/WebQA) |

### 英文数据集

| 数据集 | 任务类型 | 样本数 | 链接 |
|-------|---------|-------|------|
| Alpaca | 通用指令 | 5.2万 | [GitHub](https://github.com/tatsu-lab/stanford_alpaca) |
| Dolly | 通用指令 | 1.5万 | [Hugging Face](https://huggingface.co/datasets/databricks/databricks-dolly-15k) |
| OpenOrca | 通用指令 | 100万+ | [Hugging Face](https://huggingface.co/datasets/Open-Orca/OpenOrca) |
| SQuAD | 问答 | 10万+ | [官网](https://rajpurkar.github.io/SQuAD-explorer/) |

### 加载示例

```python
from datasets import load_dataset

# 加载 BELLE 数据集
dataset = load_dataset("BelleGroup/train_1M_CN", split="train")

# 转换格式
data = []
for item in dataset[:1000]:  # 取前1000条
    data.append({
        "instruction": item.get("instruction", ""),
        "input": item.get("input", ""),
        "output": item.get("output", "")
    })

# 保存为 JSONL
import json
with open("belle_sample.jsonl", "w", encoding="utf-8") as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
```

---

## 数据增强技巧

### 1. 回译（Back Translation）

```python
from transformers import pipeline

# 中文 -> 英文 -> 中文
translator_zh2en = pipeline("translation", model="Helsinki-NLP/opus-mt-zh-en")
translator_en2zh = pipeline("translation", model="Helsinki-NLP/opus-mt-en-zh")

original = "今天天气很好"
english = translator_zh2en(original)[0]['translation_text']
augmented = translator_en2zh(english)[0]['translation_text']

print(f"原文: {original}")
print(f"增强: {augmented}")
```

### 2. 同义词替换

```python
import synonyms

def synonym_replacement(text, n=3):
    """随机替换 n 个词为同义词"""
    words = list(text)
    for _ in range(n):
        idx = random.randint(0, len(words)-1)
        word = words[idx]
        syns = synonyms.nearby(word)[0]
        if syns:
            words[idx] = random.choice(syns)
    return ''.join(words)
```

### 3. 改写指令

```python
# 原始
instruction = "将以下句子翻译成英文"

# 变体
variants = [
    "翻译成英文",
    "请把下面的中文翻译成英文",
    "转换为英语",
    "用英语表达以下内容"
]
```

### 4. 使用 GPT 生成

```python
from openai import OpenAI

client = OpenAI(api_key="your-api-key")

def generate_similar_samples(example, n=5):
    """基于示例生成相似样本"""
    prompt = f"""
    基于以下示例，生成 {n} 个类似的训练样本：

    示例：
    {json.dumps(example, ensure_ascii=False)}

    要求：保持相同的任务类型，但改变具体内容。
    输出格式：每行一个 JSON 对象
    """

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
```

---

## 数据平衡

### 问题：类别不平衡

```python
from collections import Counter

# 统计类别分布
categories = [item['instruction'] for item in data]
counter = Counter(categories)

print("类别分布:")
for cat, count in counter.most_common():
    print(f"  {cat}: {count}")
```

### 解决方案 1：过采样

```python
def oversample(data, target_size):
    """对少数类进行过采样"""
    grouped = {}
    for item in data:
        key = item['instruction']
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(item)

    balanced = []
    for items in grouped.values():
        # 重复采样到目标大小
        while len(items) < target_size:
            items.extend(items)
        balanced.extend(items[:target_size])

    return balanced
```

### 解决方案 2：欠采样

```python
def undersample(data, target_size):
    """对多数类进行欠采样"""
    grouped = {}
    for item in data:
        key = item['instruction']
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(item)

    balanced = []
    for items in grouped.values():
        # 随机采样到目标大小
        sampled = random.sample(items, min(len(items), target_size))
        balanced.extend(sampled)

    return balanced
```

---

## 最佳实践

### ✅ 推荐做法

1. **从小规模开始**：先用 100-500 条数据验证流程
2. **保留测试集**：单独保留一部分数据用于最终评估
3. **版本控制**：记录数据处理的每个步骤
4. **持续迭代**：根据模型表现不断优化数据

### ❌ 避免错误

1. **不要过度清洗**：保留必要的格式和标点
2. **不要数据泄露**：训练集和验证集严格分离
3. **不要忽视质量**：少量高质量 > 大量低质量
4. **不要盲目增强**：确保增强后的数据仍然正确

---

## 检查清单

在开始训练前，确保：

- [ ] 数据格式正确（包含必需字段）
- [ ] 数据质量高（无明显错误）
- [ ] 数据量充足（满足最低要求）
- [ ] 数据平衡（类别分布合理）
- [ ] 数据已分割（训练集/验证集/测试集）
- [ ] 数据已清洗（去除噪声）
- [ ] 数据已保存（JSONL 格式）

---

## 下一步

数据准备完成后：

1. 查看 [训练教程](../README.md#详细教程)
2. 运行 [快速开始示例](../README.md#快速开始)
3. 尝试 [实践案例](../examples/)

---

## 获取帮助

遇到数据问题？

1. 查看 [故障排查指南](TROUBLESHOOTING.md)
2. 在 Issues 中搜索相似问题
3. 提交新的 Issue
