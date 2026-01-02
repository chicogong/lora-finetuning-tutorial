# 安装配置指南

本文档详细说明如何配置 LoRA 微调环境。

## 目录

- [系统要求](#系统要求)
- [环境安装](#环境安装)
- [常见问题](#常见问题)
- [验证安装](#验证安装)

---

## 系统要求

### 硬件要求

#### 最低配置
- **CPU**: 4核心及以上
- **内存**: 16GB RAM
- **显卡**: NVIDIA GPU（6GB+ 显存）
- **存储**: 50GB 可用空间

#### 推荐配置
- **CPU**: 8核心及以上
- **内存**: 32GB RAM
- **显卡**: NVIDIA GPU（24GB+ 显存，如 RTX 3090/4090, A100）
- **存储**: 100GB+ SSD

### 软件要求

- **操作系统**:
  - Linux (Ubuntu 20.04+, CentOS 7+)
  - Windows 10/11 (WSL2)
  - macOS (仅 CPU 训练)

- **Python**: 3.8 - 3.11
- **CUDA**: 11.7+ (推荐 11.8 或 12.1)
- **cuDNN**: 8.5+

---

## 环境安装

### 方法一：使用 Conda（推荐）

#### 1. 安装 Anaconda/Miniconda

```bash
# 下载 Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# 安装
bash Miniconda3-latest-Linux-x86_64.sh

# 初始化
conda init bash
source ~/.bashrc
```

#### 2. 创建虚拟环境

```bash
# 创建 Python 3.10 环境
conda create -n lora python=3.10 -y

# 激活环境
conda activate lora
```

#### 3. 安装 PyTorch

根据你的 CUDA 版本选择：

**CUDA 11.8:**
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

**CUDA 12.1:**
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

**CPU 版本（仅测试用）:**
```bash
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```

#### 4. 安装核心依赖

```bash
# 克隆仓库
git clone <your-repo-url>
cd lora-finetuning-tutorial

# 安装依赖
pip install -r requirements.txt
```

#### 5. 安装可选组件

**量化训练（QLoRA）:**
```bash
pip install bitsandbytes
```

**FlashAttention（加速训练）:**
```bash
pip install flash-attn --no-build-isolation
```

**分布式训练:**
```bash
pip install deepspeed
pip install accelerate
```

---

### 方法二：使用 Docker（推荐生产环境）

#### 1. 安装 Docker 和 NVIDIA Container Toolkit

```bash
# 安装 Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# 安装 NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

#### 2. 构建 Docker 镜像

```bash
cd lora-finetuning-tutorial
docker build -t lora-tutorial .
```

#### 3. 运行容器

```bash
docker run --gpus all -it \
  -v $(pwd):/workspace \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lora-tutorial bash
```

---

### 方法三：手动安装（高级用户）

#### 1. 安装 Python 3.10

```bash
sudo apt update
sudo apt install python3.10 python3.10-venv python3.10-dev
```

#### 2. 创建虚拟环境

```bash
python3.10 -m venv lora-env
source lora-env/bin/activate
```

#### 3. 升级 pip

```bash
pip install --upgrade pip setuptools wheel
```

#### 4. 安装依赖（按顺序）

```bash
# 安装 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Transformers 生态
pip install transformers==4.36.0
pip install peft==0.7.1
pip install datasets==2.16.0
pip install accelerate==0.25.0

# 安装训练工具
pip install sentencepiece
pip install protobuf
pip install tensorboard
pip install wandb

# 安装评估工具
pip install scikit-learn
pip install rouge-score
pip install nltk
pip install evaluate

# 安装其他依赖
pip install tqdm
pip install pyyaml
pip install pandas
```

---

## 依赖包说明

### requirements.txt

```txt
# 核心框架
torch>=2.0.0
transformers>=4.36.0
peft>=0.7.1

# 数据处理
datasets>=2.16.0
pandas>=1.5.0
numpy>=1.24.0

# 训练加速
accelerate>=0.25.0
sentencepiece>=0.1.99
protobuf>=3.20.0

# 可视化与日志
tensorboard>=2.14.0
wandb>=0.16.0
tqdm>=4.66.0

# 评估工具
scikit-learn>=1.3.0
rouge-score>=0.1.2
nltk>=3.8.0
evaluate>=0.4.0

# 配置管理
pyyaml>=6.0.1

# 可选：量化训练
# bitsandbytes>=0.41.0

# 可选：Flash Attention
# flash-attn>=2.3.0

# 可选：分布式训练
# deepspeed>=0.12.0
```

---

## 常见问题

### Q1: PyTorch 安装后无法识别 GPU

**检查 CUDA 是否安装:**
```bash
nvidia-smi
nvcc --version
```

**检查 PyTorch CUDA 版本:**
```python
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
print(f"CUDA版本: {torch.version.cuda}")
print(f"GPU数量: {torch.cuda.device_count()}")
```

**解决方案:**
- 确保 PyTorch 的 CUDA 版本与系统 CUDA 版本匹配
- 重新安装对应 CUDA 版本的 PyTorch

### Q2: bitsandbytes 安装失败

**Linux 解决方案:**
```bash
# 预先安装编译工具
sudo apt-get install build-essential

# 重新安装
pip install bitsandbytes --no-cache-dir
```

**Windows 解决方案:**
```bash
# 使用预编译版本
pip install bitsandbytes-windows
```

### Q3: Flash Attention 编译错误

Flash Attention 需要较新的 GPU（Compute Capability >= 7.5）：

**检查 GPU 兼容性:**
```python
import torch
print(f"GPU名称: {torch.cuda.get_device_name(0)}")
print(f"计算能力: {torch.cuda.get_device_capability(0)}")
```

**兼容 GPU 列表:**
- RTX 20 系列及以上
- A100, A10, V100
- T4 及以上

**不兼容时的替代方案:**
在训练配置中禁用 Flash Attention。

### Q4: 显存不足

**解决方案:**

1. **使用梯度检查点:**
```python
model.gradient_checkpointing_enable()
```

2. **降低批次大小:**
```yaml
batch_size: 1
gradient_accumulation_steps: 16
```

3. **使用 8-bit 或 4-bit 量化:**
```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True
)
```

4. **使用 CPU Offload:**
```python
model.enable_model_cpu_offload()
```

### Q5: 网络问题导致模型下载失败

**方案 1: 使用镜像站**
```bash
# 设置 Hugging Face 镜像
export HF_ENDPOINT=https://hf-mirror.com
```

**方案 2: 手动下载模型**
```bash
# 使用 git-lfs
git lfs install
git clone https://huggingface.co/gpt2
```

**方案 3: 使用本地模型**
```python
model = AutoModelForCausalLM.from_pretrained("/path/to/local/model")
```

---

## 验证安装

### 快速测试脚本

创建 `test_installation.py`:

```python
#!/usr/bin/env python3
"""验证环境安装是否正确"""

import sys

def check_python_version():
    """检查 Python 版本"""
    version = sys.version_info
    print(f"✓ Python 版本: {version.major}.{version.minor}.{version.micro}")
    assert version.major == 3 and version.minor >= 8, "需要 Python 3.8+"

def check_pytorch():
    """检查 PyTorch"""
    try:
        import torch
        print(f"✓ PyTorch 版本: {torch.__version__}")

        if torch.cuda.is_available():
            print(f"✓ CUDA 可用: {torch.version.cuda}")
            print(f"✓ GPU 数量: {torch.cuda.device_count()}")
            print(f"✓ GPU 型号: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA 不可用（仅 CPU 模式）")
    except ImportError:
        print("✗ PyTorch 未安装")
        raise

def check_transformers():
    """检查 Transformers"""
    try:
        import transformers
        print(f"✓ Transformers 版本: {transformers.__version__}")
    except ImportError:
        print("✗ Transformers 未安装")
        raise

def check_peft():
    """检查 PEFT"""
    try:
        import peft
        print(f"✓ PEFT 版本: {peft.__version__}")
    except ImportError:
        print("✗ PEFT 未安装")
        raise

def check_optional_packages():
    """检查可选包"""
    optional = {
        'bitsandbytes': 'bitsandbytes',
        'flash_attn': 'flash-attention',
        'deepspeed': 'deepspeed',
    }

    for module, name in optional.items():
        try:
            __import__(module)
            print(f"✓ {name} 已安装")
        except ImportError:
            print(f"○ {name} 未安装（可选）")

def test_simple_model():
    """测试加载简单模型"""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM

        print("\n测试加载模型...")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2")

        # 简单推理测试
        text = "Hello, world!"
        inputs = tokenizer(text, return_tensors="pt")
        outputs = model.generate(**inputs, max_length=20)

        print(f"✓ 模型测试成功")
        print(f"  输入: {text}")
        print(f"  输出: {tokenizer.decode(outputs[0])}")

    except Exception as e:
        print(f"✗ 模型测试失败: {e}")

def main():
    print("=" * 50)
    print("LoRA 微调环境检查")
    print("=" * 50)

    try:
        check_python_version()
        check_pytorch()
        check_transformers()
        check_peft()
        check_optional_packages()
        test_simple_model()

        print("\n" + "=" * 50)
        print("✓ 环境检查完成！所有核心组件已就绪。")
        print("=" * 50)

    except Exception as e:
        print("\n" + "=" * 50)
        print(f"✗ 环境检查失败: {e}")
        print("=" * 50)
        sys.exit(1)

if __name__ == "__main__":
    main()
```

### 运行验证

```bash
python test_installation.py
```

**预期输出:**
```
==================================================
LoRA 微调环境检查
==================================================
✓ Python 版本: 3.10.12
✓ PyTorch 版本: 2.1.0+cu118
✓ CUDA 可用: 11.8
✓ GPU 数量: 1
✓ GPU 型号: NVIDIA GeForce RTX 4090
✓ Transformers 版本: 4.36.0
✓ PEFT 版本: 0.7.1
○ bitsandbytes 未安装（可选）
○ flash-attention 未安装（可选）
○ deepspeed 未安装（可选）

测试加载模型...
✓ 模型测试成功
  输入: Hello, world!
  输出: Hello, world! I'm a new user

==================================================
✓ 环境检查完成！所有核心组件已就绪。
==================================================
```

---

## 下一步

环境安装完成后，请查看：

1. [数据准备指南](DATA_PREPARATION.md)
2. [快速开始教程](../README.md#快速开始)
3. [实践案例](../examples/)

---

## 获取帮助

如遇到安装问题，请：

1. 查看 [故障排查指南](TROUBLESHOOTING.md)
2. 在 Issues 中搜索相似问题
3. 提交新的 Issue 并附带：
   - 操作系统和版本
   - Python 版本
   - 错误日志
   - `test_installation.py` 输出
