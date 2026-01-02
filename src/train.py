#!/usr/bin/env python3
"""
LoRA 微调训练主程序
"""

import os
import sys
import argparse
import yaml
import torch
from typing import Dict, Optional
from dataclasses import dataclass
from pathlib import Path

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
)
from datasets import load_dataset


@dataclass
class LoRATrainingConfig:
    """LoRA 训练配置"""

    # 模型配置
    model_name: str = "gpt2"
    model_max_length: int = 512

    # LoRA 配置
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: list = None

    # 训练参数
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    num_epochs: int = 3
    warmup_steps: int = 100
    max_steps: int = -1

    # 优化器
    optimizer: str = "adamw_torch"
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"

    # 数据
    data_path: str = "data/processed/train.jsonl"
    val_data_path: Optional[str] = None

    # 输出与日志
    output_dir: str = "./outputs"
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 3

    # 其他
    seed: int = 42
    fp16: bool = True
    gradient_checkpointing: bool = False
    use_8bit: bool = False

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = ["c_attn"]


class LoRATrainer:
    """LoRA 训练器"""

    def __init__(
        self,
        model_name: str,
        config_path: Optional[str] = None,
        data_path: Optional[str] = None,
        **kwargs
    ):
        """
        初始化训练器

        Args:
            model_name: 预训练模型名称或路径
            config_path: 配置文件路径
            data_path: 训练数据路径
            **kwargs: 其他配置参数
        """
        # 加载配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
                config_dict.update(kwargs)
        else:
            config_dict = kwargs

        config_dict['model_name'] = model_name
        if data_path:
            config_dict['data_path'] = data_path

        self.config = LoRATrainingConfig(**config_dict)

        # 初始化组件
        self.tokenizer = None
        self.model = None
        self.trainer = None

    def setup(self):
        """设置模型和数据"""
        print("=" * 60)
        print("开始设置 LoRA 训练环境")
        print("=" * 60)

        # 加载分词器
        print(f"\n📝 加载分词器: {self.config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型
        print(f"\n🤖 加载基础模型: {self.config.model_name}")
        model_kwargs = {"torch_dtype": torch.float16} if self.config.fp16 else {}

        if self.config.use_8bit:
            print("  使用 8-bit 量化加载")
            model_kwargs["load_in_8bit"] = True
            model_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            **model_kwargs
        )

        # 配置 LoRA
        print("\n🔧 配置 LoRA 适配器")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            bias="none",
        )

        self.model = get_peft_model(self.model, lora_config)

        # 启用梯度检查点
        if self.config.gradient_checkpointing:
            print("  启用梯度检查点（节省显存）")
            self.model.gradient_checkpointing_enable()

        # 打印可训练参数
        print("\n📊 模型参数统计:")
        self.model.print_trainable_parameters()

    def load_data(self):
        """加载和预处理数据"""
        print(f"\n📂 加载训练数据: {self.config.data_path}")

        # 加载数据集
        dataset = load_dataset('json', data_files=self.config.data_path)
        train_dataset = dataset['train']

        # 加载验证集
        if self.config.val_data_path:
            val_dataset = load_dataset('json', data_files=self.config.val_data_path)['train']
        else:
            # 从训练集分割
            split = train_dataset.train_test_split(test_size=0.1, seed=self.config.seed)
            train_dataset = split['train']
            val_dataset = split['test']

        print(f"  训练样本数: {len(train_dataset)}")
        print(f"  验证样本数: {len(val_dataset)}")

        # 预处理函数
        def preprocess_function(examples):
            """预处理数据"""
            texts = []
            for instruction, input_text, output in zip(
                examples.get('instruction', ['']*len(examples['output'])),
                examples.get('input', ['']*len(examples['output'])),
                examples['output']
            ):
                if input_text:
                    text = f"指令：{instruction}\n输入：{input_text}\n输出：{output}"
                else:
                    text = f"指令：{instruction}\n输出：{output}"
                texts.append(text)

            return self.tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=self.config.model_max_length,
            )

        # 应用预处理
        print("\n🔄 预处理数据...")
        train_dataset = train_dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=train_dataset.column_names,
        )

        val_dataset = val_dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=val_dataset.column_names,
        )

        return train_dataset, val_dataset

    def train(self):
        """开始训练"""
        # 设置环境
        self.setup()

        # 加载数据
        train_dataset, val_dataset = self.load_data()

        # 配置训练参数
        print("\n⚙️  配置训练参数")
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_steps=self.config.warmup_steps,
            max_steps=self.config.max_steps,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            evaluation_strategy="steps",
            eval_steps=self.config.save_steps,
            fp16=self.config.fp16,
            optim=self.config.optimizer,
            lr_scheduler_type=self.config.lr_scheduler_type,
            report_to=["tensorboard"],
            load_best_model_at_end=True,
            seed=self.config.seed,
        )

        # 数据整理器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )

        # 创建训练器
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
        )

        # 开始训练
        print("\n" + "=" * 60)
        print("🚀 开始训练")
        print("=" * 60)

        self.trainer.train()

        # 保存最终模型
        print("\n💾 保存模型...")
        self.model.save_pretrained(os.path.join(self.config.output_dir, "final_model"))
        self.tokenizer.save_pretrained(os.path.join(self.config.output_dir, "final_model"))

        print("\n" + "=" * 60)
        print("✅ 训练完成！")
        print(f"模型保存在: {os.path.join(self.config.output_dir, 'final_model')}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="LoRA 微调训练")

    parser.add_argument("--model_name", type=str, default="gpt2", help="模型名称或路径")
    parser.add_argument("--config", type=str, help="配置文件路径")
    parser.add_argument("--data_path", type=str, help="训练数据路径")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="输出目录")

    # LoRA 参数
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")

    # 训练参数
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="学习率")
    parser.add_argument("--num_epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--use_8bit", action="store_true", help="使用8-bit量化")

    args = parser.parse_args()

    # 创建训练器
    trainer = LoRATrainer(
        model_name=args.model_name,
        config_path=args.config,
        data_path=args.data_path,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        use_8bit=args.use_8bit,
    )

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
