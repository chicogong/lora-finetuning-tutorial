# 故障排查指南

本文档列出了 LoRA 微调过程中常见的问题和解决方案。

## 目录

- [环境问题](#环境问题)
- [显存问题](#显存问题)
- [训练问题](#训练问题)
- [数据问题](#数据问题)
- [推理问题](#推理问题)
- [性能问题](#性能问题)

---

## 环境问题

### ❌ CUDA 不可用

**症状：**
```python
torch.cuda.is_available()  # 返回 False
```

**诊断步骤：**

1. **检查 NVIDIA 驱动**
   ```bash
   nvidia-smi
   ```
   如果命令失败，需要安装/更新驱动

2. **检查 PyTorch CUDA 版本**
   ```python
   import torch
   print(f"PyTorch: {torch.__version__}")
   print(f"CUDA: {torch.version.cuda}")
   ```

3. **检查系统 CUDA 版本**
   ```bash
   nvcc --version
   ```

**解决方案：**

- **CUDA 版本不匹配**：重新安装匹配的 PyTorch
  ```bash
  # 卸载现有版本
  pip uninstall torch torchvision torchaudio

  # 安装匹配版本（例如 CUDA 11.8）
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  ```

- **驱动过旧**：更新 NVIDIA 驱动
  ```bash
  # Ubuntu
  sudo ubuntu-drivers autoinstall
  sudo reboot
  ```

### ❌ transformers 导入错误

**症状：**
```
ModuleNotFoundError: No module named 'transformers'
```

**解决方案：**
```bash
# 安装或升级
pip install --upgrade transformers

# 验证安装
python -c "import transformers; print(transformers.__version__)"
```

### ❌ bitsandbytes 编译失败

**症状：**
```
ERROR: Failed building wheel for bitsandbytes
```

**解决方案：**

**Linux:**
```bash
# 安装编译工具
sudo apt-get install build-essential

# 重新安装
pip install bitsandbytes --no-cache-dir
```

**Windows:**
```bash
# 使用预编译版本
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.41.1-py3-none-win_amd64.whl
```

---

## 显存问题

### ❌ CUDA Out of Memory (OOM)

**症状：**
```
RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB
```

**诊断：**
```bash
# 查看 GPU 使用情况
nvidia-smi

# 实时监控
watch -n 1 nvidia-smi
```

**解决方案（按优先级）：**

#### 1. 减小批次大小

```python
# 训练配置
batch_size = 1  # 从 4 降到 1
gradient_accumulation_steps = 16  # 增加累积步数保持有效批次大小
```

#### 2. 启用梯度检查点

```python
model.gradient_checkpointing_enable()
```

或在训练参数中：
```python
training_args = TrainingArguments(
    gradient_checkpointing=True,
    ...
)
```

#### 3. 降低序列长度

```python
max_length = 256  # 从 512 降到 256
```

#### 4. 使用 8-bit 量化

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)
```

#### 5. 使用 4-bit 量化（QLoRA）

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
```

#### 6. CPU Offloading

```python
model.enable_model_cpu_offload()
```

#### 7. 降低精度

```python
training_args = TrainingArguments(
    fp16=True,  # 使用半精度
    ...
)
```

### ❌ 显存泄漏

**症状：**
- 训练时显存持续增长
- 多次推理后 OOM

**解决方案：**

```python
import torch
import gc

# 手动清理
torch.cuda.empty_cache()
gc.collect()

# 在推理循环中定期清理
for i, batch in enumerate(dataloader):
    output = model(batch)

    if i % 10 == 0:
        torch.cuda.empty_cache()
```

---

## 训练问题

### ❌ 损失不下降

**症状：**
```
Step 100 | Loss: 2.456
Step 200 | Loss: 2.452
Step 300 | Loss: 2.448
...
```

**诊断步骤：**

1. **检查学习率**
   ```python
   # 学习率过大或过小
   learning_rate = 3e-4  # 推荐范围：1e-5 到 5e-4
   ```

2. **检查数据**
   ```python
   # 打印几个训练样本
   for i, batch in enumerate(train_dataloader):
       if i < 3:
           print(batch)
   ```

3. **检查梯度**
   ```python
   # 添加梯度监控
   for name, param in model.named_parameters():
       if param.requires_grad:
           print(f"{name}: {param.grad.norm() if param.grad is not None else 'None'}")
   ```

**解决方案：**

- **调整学习率**
  ```python
  learning_rate = 1e-4  # 尝试降低
  ```

- **增加 warmup**
  ```python
  warmup_steps = 500  # 从 100 增加到 500
  ```

- **检查 target_modules**
  ```python
  # 确保选择了正确的模块
  lora_config = LoraConfig(
      target_modules=["q_proj", "v_proj"],  # 根据模型调整
      ...
  )
  ```

- **增加 LoRA rank**
  ```python
  lora_r = 16  # 从 8 增加到 16
  ```

### ❌ 损失突然爆炸 (NaN/Inf)

**症状：**
```
Step 100 | Loss: 2.456
Step 101 | Loss: nan
```

**解决方案：**

1. **降低学习率**
   ```python
   learning_rate = 1e-4  # 从 3e-4 降低
   ```

2. **使用梯度裁剪**
   ```python
   training_args = TrainingArguments(
       max_grad_norm=1.0,  # 裁剪梯度
       ...
   )
   ```

3. **检查数据异常值**
   ```python
   # 移除异常长度的样本
   data = [item for item in data if len(item['output']) < 1000]
   ```

4. **使用更稳定的优化器**
   ```python
   training_args = TrainingArguments(
       optim="adamw_torch",  # 或 "adafactor"
       ...
   )
   ```

### ❌ 过拟合

**症状：**
```
Train Loss: 0.1
Val Loss: 2.5
```

**解决方案：**

1. **增加数据**
   - 收集更多训练样本
   - 使用数据增强

2. **增加正则化**
   ```python
   lora_config = LoraConfig(
       lora_dropout=0.2,  # 从 0.1 增加到 0.2
       ...
   )
   ```

3. **降低模型复杂度**
   ```python
   lora_r = 4  # 从 8 降低到 4
   ```

4. **Early Stopping**
   ```python
   from transformers import EarlyStoppingCallback

   trainer = Trainer(
       callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
       ...
   )
   ```

---

## 数据问题

### ❌ 数据加载失败

**症状：**
```
ValueError: Unable to create dataset
```

**解决方案：**

1. **检查文件格式**
   ```bash
   # 验证 JSONL 格式
   head -n 5 data.jsonl

   # 每行应该是有效的 JSON
   cat data.jsonl | while read line; do echo "$line" | python -m json.tool; done
   ```

2. **检查编码**
   ```python
   # 确保使用 UTF-8
   with open('data.jsonl', 'r', encoding='utf-8') as f:
       data = f.readlines()
   ```

3. **检查字段名**
   ```python
   import json

   with open('data.jsonl', 'r') as f:
       first_line = json.loads(f.readline())
       print(f"字段: {first_line.keys()}")
       # 应该包含 'instruction' 和 'output'
   ```

### ❌ Tokenization 错误

**症状：**
```
Token indices sequence length is longer than the specified maximum sequence length
```

**解决方案：**

```python
# 截断长序列
tokenizer(
    text,
    truncation=True,
    max_length=512,
    padding="max_length"
)
```

---

## 推理问题

### ❌ 加载模型失败

**症状：**
```
OSError: Unable to load weights from pytorch model file
```

**解决方案：**

1. **检查路径**
   ```python
   import os
   print(os.path.exists("path/to/model"))
   print(os.listdir("path/to/model"))
   ```

2. **分别加载基础模型和 LoRA**
   ```python
   # 正确方式
   base_model = AutoModelForCausalLM.from_pretrained("gpt2")
   model = PeftModel.from_pretrained(base_model, "path/to/lora")

   # 错误方式
   model = AutoModelForCausalLM.from_pretrained("path/to/lora")  # ❌
   ```

### ❌ 生成质量差

**症状：**
- 输出重复
- 输出不相关
- 输出格式错误

**解决方案：**

1. **调整采样参数**
   ```python
   outputs = model.generate(
       **inputs,
       max_length=200,
       temperature=0.7,      # 降低以减少随机性
       top_p=0.9,           # nucleus sampling
       top_k=50,            # top-k sampling
       repetition_penalty=1.2,  # 惩罚重复
       do_sample=True,
   )
   ```

2. **使用 beam search**
   ```python
   outputs = model.generate(
       **inputs,
       num_beams=5,
       do_sample=False,
   )
   ```

3. **增加训练数据**
   - 更多高质量样本
   - 更长的训练时间

---

## 性能问题

### ❌ 训练速度慢

**解决方案：**

1. **使用混合精度训练**
   ```python
   training_args = TrainingArguments(
       fp16=True,  # 或 bf16=True（如果支持）
       ...
   )
   ```

2. **增加批次大小**
   ```python
   batch_size = 8
   gradient_accumulation_steps = 2
   ```

3. **使用 Flash Attention**
   ```bash
   pip install flash-attn --no-build-isolation
   ```

   ```python
   model = AutoModelForCausalLM.from_pretrained(
       model_name,
       use_flash_attention_2=True
   )
   ```

4. **使用 DataLoader 多进程**
   ```python
   training_args = TrainingArguments(
       dataloader_num_workers=4,
       ...
   )
   ```

### ❌ 推理速度慢

**解决方案：**

1. **批量推理**
   ```python
   # 一次处理多个样本
   batch_size = 8
   ```

2. **减少生成长度**
   ```python
   max_length = 100  # 从 512 降低
   ```

3. **使用 KV 缓存**
   ```python
   outputs = model.generate(
       **inputs,
       use_cache=True,  # 默认开启
   )
   ```

4. **模型量化**
   ```python
   # 使用 8-bit 推理
   model = AutoModelForCausalLM.from_pretrained(
       model_name,
       load_in_8bit=True,
       device_map="auto"
   )
   ```

---

## 诊断工具

### GPU 监控

```bash
# 实时监控
nvidia-smi -l 1

# 详细信息
nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv
```

### 性能分析

```python
import torch.profiler as profiler

with profiler.profile(
    activities=[
        profiler.ProfilerActivity.CPU,
        profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True,
) as prof:
    # 运行训练步骤
    trainer.train()

print(prof.key_averages().table(sort_by="cuda_time_total"))
```

### 内存分析

```python
import torch

# 当前显存使用
print(f"分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"缓存: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

# 显存摘要
print(torch.cuda.memory_summary())
```

---

## 日志调试

### 启用详细日志

```python
import logging

# 设置日志级别
logging.basicConfig(level=logging.INFO)

# transformers 日志
logging.getLogger("transformers").setLevel(logging.INFO)
```

### 保存训练日志

```python
training_args = TrainingArguments(
    logging_dir="./logs",
    logging_steps=10,
    report_to=["tensorboard"],
)
```

查看日志：
```bash
tensorboard --logdir logs
```

---

## 常见错误代码

| 错误 | 原因 | 解决方案 |
|------|------|---------|
| `RuntimeError: CUDA out of memory` | 显存不足 | 减小批次、启用量化 |
| `ValueError: Target modules not found` | LoRA 模块配置错误 | 检查 target_modules |
| `KeyError: 'output'` | 数据格式错误 | 检查数据字段 |
| `AssertionError: Torch not compiled with CUDA` | PyTorch 无 CUDA | 重装 CUDA 版本 PyTorch |

---

## 获取帮助

如果以上方法都无法解决问题：

1. **查看完整错误堆栈**
   ```python
   import traceback
   traceback.print_exc()
   ```

2. **搜索 Issues**
   - [Hugging Face PEFT Issues](https://github.com/huggingface/peft/issues)
   - [Transformers Issues](https://github.com/huggingface/transformers/issues)

3. **提交 Issue**
   包含：
   - 完整错误信息
   - 环境信息（`python --version`, `pip list`）
   - 最小可复现代码
   - 训练配置

4. **社区求助**
   - [Hugging Face 论坛](https://discuss.huggingface.co/)
   - [Stack Overflow](https://stackoverflow.com/questions/tagged/huggingface)

---

## 预防措施

### ✅ 最佳实践

1. **小规模测试**
   - 先用少量数据（100条）验证流程
   - 训练几个 epoch 确保能运行

2. **版本锁定**
   ```txt
   # requirements.txt
   torch==2.1.0
   transformers==4.36.0
   peft==0.7.1
   ```

3. **定期保存检查点**
   ```python
   training_args = TrainingArguments(
       save_steps=500,
       save_total_limit=3,
   )
   ```

4. **监控指标**
   - 训练/验证损失
   - 显存使用
   - 训练速度

---

**祝你训练顺利！遇到问题不要慌，按步骤排查即可解决。🚀**
