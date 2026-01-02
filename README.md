# LoRA 模型微调完整教程

> 从零开始学习使用 LoRA (Low-Rank Adaptation) 技术微调大语言模型

## 📚 目录

- [简介](#简介)
- [什么是 LoRA](#什么是-lora)
- [环境准备](#环境准备)
- [快速开始](#快速开始)
- [详细教程](#详细教程)
- [实践案例](#实践案例)
- [常见问题](#常见问题)
- [参考资料](#参考资料)

---

## 简介

本教程将带你从零开始学习如何使用 LoRA 技术微调大语言模型。LoRA 是一种高效的模型微调方法，可以在保持基础模型不变的情况下，通过训练少量参数来适应特定任务。

### 为什么选择 LoRA？

- **参数效率高**：只训练 0.1% - 1% 的参数
- **显存占用低**：相比全量微调节省 60-80% 显存
- **训练速度快**：训练时间缩短 2-3 倍
- **便于部署**：LoRA 权重文件通常只有几十 MB
- **易于切换**：可以快速切换不同的 LoRA 适配器

---

## 什么是 LoRA

### 核心原理

LoRA (Low-Rank Adaptation) 通过在预训练模型的权重矩阵旁添加低秩分解矩阵来实现高效微调。

#### 数学原理

假设预训练权重矩阵为 `W ∈ R^(d×k)`，LoRA 通过两个低秩矩阵 `A ∈ R^(d×r)` 和 `B ∈ R^(r×k)` 来表示权重更新：

```
W' = W + ΔW = W + BA
```

其中 `r << min(d, k)` 是 LoRA 的秩(rank)，通常设置为 4-128。

#### 架构示意图

```
原始模型层
    ↓
┌─────────────────────────────┐
│   预训练权重 W (冻结)        │
│   +                         │
│   LoRA 权重 ΔW = B × A      │
│   (可训练，低秩)             │
└─────────────────────────────┘
    ↓
输出
```

### LoRA vs 全量微调对比

| 特性 | 全量微调 | LoRA 微调 |
|------|---------|----------|
| 可训练参数 | 100% | 0.1-1% |
| 显存占用 | 100% | 30-40% |
| 训练速度 | 慢 | 快 2-3x |
| 模型大小 | 完整模型 | 基础模型 + 小适配器 |
| 适用场景 | 大规模数据 | 小样本、多任务 |

---

## 环境准备

详细的环境配置请查看 [INSTALLATION.md](./docs/INSTALLATION.md)

### 快速安装

```bash
# 克隆仓库
git clone <your-repo-url>
cd lora-finetuning-tutorial

# 安装依赖
pip install -r requirements.txt
```

### 硬件要求

| 模型规模 | 最低显存 | 推荐显存 | 示例模型 |
|---------|---------|---------|---------|
| 小型 (< 1B) | 6GB | 8GB | GPT-2, DistilBERT |
| 中型 (1-7B) | 12GB | 16GB | LLaMA-7B, ChatGLM-6B |
| 大型 (7-13B) | 24GB | 40GB | LLaMA-13B, Baichuan-13B |

---

## 快速开始

### 5 分钟上手示例

```python
# 1. 导入必要的库
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

# 2. 加载基础模型
model_name = "gpt2"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 3. 配置 LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                    # LoRA 秩
    lora_alpha=32,         # LoRA 缩放参数
    lora_dropout=0.1,      # Dropout 概率
    target_modules=["c_attn"]  # 应用 LoRA 的模块
)

# 4. 应用 LoRA 到模型
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出: trainable params: 294,912 || all params: 124,734,720 || trainable%: 0.2364

# 5. 开始训练！
# 详细训练代码见 examples/basic_training.py
```

---

## 详细教程

### 第一步：数据准备

#### 数据格式

支持多种数据格式，推荐使用 JSON Lines 格式：

```json
{"instruction": "将以下句子翻译成英文", "input": "今天天气很好", "output": "The weather is nice today"}
{"instruction": "总结以下文章", "input": "...", "output": "..."}
```

#### 数据准备脚本

```bash
# 运行数据准备脚本
python scripts/prepare_data.py \
    --input_file data/raw/your_data.jsonl \
    --output_dir data/processed \
    --train_ratio 0.9
```

查看详细说明：[数据准备指南](./docs/DATA_PREPARATION.md)

---

### 第二步：配置训练参数

创建配置文件 `config/training_config.yaml`：

```yaml
# 模型配置
model_name: "gpt2"
use_flash_attention: false

# LoRA 配置
lora_r: 8
lora_alpha: 32
lora_dropout: 0.1
target_modules:
  - "c_attn"
  - "c_proj"

# 训练参数
batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 3e-4
num_epochs: 3
warmup_steps: 100
max_length: 512

# 优化器
optimizer: "adamw_torch"
weight_decay: 0.01
lr_scheduler: "cosine"

# 保存与日志
output_dir: "./outputs"
save_steps: 500
logging_steps: 10
```

---

### 第三步：开始训练

#### 使用命令行

```bash
python train.py \
    --config config/training_config.yaml \
    --data_path data/processed/train.jsonl \
    --model_name gpt2 \
    --output_dir outputs/lora-gpt2
```

#### 使用 Python 脚本

```python
from train import LoRATrainer

trainer = LoRATrainer(
    model_name="gpt2",
    config_path="config/training_config.yaml",
    data_path="data/processed/train.jsonl"
)

trainer.train()
```

#### 训练监控

训练过程中会显示：

```
Epoch 1/3
Step 10/1000 | Loss: 2.456 | LR: 0.00030 | Time: 12.3s
Step 20/1000 | Loss: 2.123 | LR: 0.00030 | Time: 11.8s
...
```

使用 TensorBoard 查看详细指标：

```bash
tensorboard --logdir outputs/lora-gpt2/logs
```

---

### 第四步：模型推理

#### 加载微调后的模型

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 加载 LoRA 权重
model = PeftModel.from_pretrained(base_model, "outputs/lora-gpt2")

# 推理
prompt = "翻译成英文：今天天气很好"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=100)
print(tokenizer.decode(outputs[0]))
```

#### 批量推理

```bash
python inference.py \
    --model_path outputs/lora-gpt2 \
    --input_file test_data.jsonl \
    --output_file predictions.jsonl \
    --batch_size 8
```

---

### 第五步：模型合并与导出

#### 合并 LoRA 权重到基础模型

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

# 加载模型
base_model = AutoModelForCausalLM.from_pretrained("gpt2")
lora_model = PeftModel.from_pretrained(base_model, "outputs/lora-gpt2")

# 合并权重
merged_model = lora_model.merge_and_unload()

# 保存完整模型
merged_model.save_pretrained("outputs/merged-model")
```

#### 导出为 GGUF 格式（用于 llama.cpp）

```bash
python scripts/export_gguf.py \
    --model_path outputs/merged-model \
    --output_path outputs/model.gguf
```

---

## 实践案例

### 案例 1：中文情感分析

```bash
cd examples/sentiment_analysis
python train_sentiment.py
```

详细说明：[情感分析案例](./examples/sentiment_analysis/README.md)

### 案例 2：多轮对话微调

```bash
cd examples/dialogue
python train_dialogue.py
```

详细说明：[对话系统案例](./examples/dialogue/README.md)

### 案例 3：代码生成

```bash
cd examples/code_generation
python train_codegen.py
```

详细说明：[代码生成案例](./examples/code_generation/README.md)

---

## 常见问题

### Q1: 显存不足怎么办？

**解决方案：**

1. **减小 batch size**
   ```python
   batch_size = 1
   gradient_accumulation_steps = 16
   ```

2. **使用 8-bit 量化**
   ```python
   model = AutoModelForCausalLM.from_pretrained(
       model_name,
       load_in_8bit=True,
       device_map="auto"
   )
   ```

3. **降低序列长度**
   ```python
   max_length = 256  # 从 512 降低到 256
   ```

4. **使用 gradient checkpointing**
   ```python
   model.gradient_checkpointing_enable()
   ```

### Q2: 如何选择 LoRA 的 rank (r) 参数？

| Rank | 适用场景 | 效果 |
|------|---------|------|
| 4-8 | 简单任务、小数据集 | 训练快，可能欠拟合 |
| 16-32 | 中等复杂度任务 | 平衡效果与效率 |
| 64-128 | 复杂任务、大数据集 | 效果好，训练慢 |

**建议**：从 r=8 开始，观察效果后调整。

### Q3: 训练损失不下降？

**检查清单：**

- [ ] 学习率是否过大或过小（推荐 1e-4 到 5e-4）
- [ ] 数据是否正确加载和预处理
- [ ] 模型输出格式是否与标签匹配
- [ ] 是否使用了正确的 target_modules

### Q4: 如何评估模型效果？

```python
from evaluate import load

# 加载评估指标
metric = load("accuracy")  # 或 "bleu", "rouge" 等

# 在验证集上评估
predictions = model.predict(val_dataset)
results = metric.compute(predictions=predictions, references=labels)
print(results)
```

更多问题请查看：[故障排查指南](./docs/TROUBLESHOOTING.md)

---

## 高级技巧

### 1. QLoRA：量化 + LoRA

QLoRA 结合 4-bit 量化和 LoRA，可以在消费级 GPU 上微调 65B 模型：

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto"
)
```

### 2. 多 LoRA 适配器管理

```python
# 训练多个适配器
model.load_adapter("lora-task1", adapter_name="task1")
model.load_adapter("lora-task2", adapter_name="task2")

# 切换适配器
model.set_adapter("task1")  # 使用任务1的适配器
predictions_1 = model.generate(...)

model.set_adapter("task2")  # 切换到任务2
predictions_2 = model.generate(...)
```

### 3. 参数高效搜索

使用自动化工具搜索最佳 LoRA 配置：

```bash
python scripts/hyperparameter_search.py \
    --config config/search_space.yaml \
    --n_trials 20
```

---

## 性能对比

### 训练效率对比（LLaMA-7B，A100 40GB）

| 方法 | 可训练参数 | 显存占用 | 训练时间/epoch |
|------|-----------|---------|---------------|
| 全量微调 | 6.7B (100%) | 39GB | 8.5小时 |
| LoRA (r=8) | 4.2M (0.06%) | 14GB | 2.1小时 |
| QLoRA (4-bit) | 4.2M (0.06%) | 9.8GB | 3.2小时 |

### 模型效果对比（MMLU 基准测试）

| 模型配置 | 准确率 | 训练数据量 |
|---------|-------|----------|
| LLaMA-7B (预训练) | 35.1% | - |
| 全量微调 | 42.3% | 50k样本 |
| LoRA (r=16) | 41.8% | 50k样本 |
| LoRA (r=8) | 40.9% | 50k样本 |

---

## 项目结构

```
lora-finetuning-tutorial/
├── README.md                 # 主文档（本文件）
├── requirements.txt          # Python 依赖
├── config/                   # 配置文件
│   ├── training_config.yaml
│   └── model_configs/
├── scripts/                  # 工具脚本
│   ├── prepare_data.py      # 数据准备
│   ├── export_gguf.py       # 模型导出
│   └── hyperparameter_search.py
├── src/                      # 核心代码
│   ├── train.py             # 训练主程序
│   ├── inference.py         # 推理脚本
│   ├── models/              # 模型相关
│   ├── data/                # 数据处理
│   └── utils/               # 工具函数
├── examples/                 # 实践案例
│   ├── sentiment_analysis/
│   ├── dialogue/
│   └── code_generation/
├── docs/                     # 文档
│   ├── INSTALLATION.md
│   ├── DATA_PREPARATION.md
│   └── TROUBLESHOOTING.md
└── data/                     # 数据目录
    ├── raw/
    └── processed/
```

---

## 参考资料

### 论文

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023)

### 工具库

- [Hugging Face PEFT](https://github.com/huggingface/peft)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes)

### 教程资源

- [Hugging Face LoRA 官方文档](https://huggingface.co/docs/peft/conceptual_guides/lora)
- [LoRA From Scratch](https://lightning.ai/pages/community/lora-from-scratch/)

---

## 贡献指南

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

---

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

## 联系方式

如有问题或建议，请提交 Issue 或联系维护者。

**Happy Fine-tuning! 🚀**
