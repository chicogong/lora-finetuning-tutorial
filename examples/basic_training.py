#!/usr/bin/env python3
"""
基础训练示例

这是一个最简单的 LoRA 微调示例，展示核心流程。
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset


def create_sample_data():
    """创建示例数据"""
    data = [
        {"text": "问题：什么是机器学习？\n回答：机器学习是人工智能的一个子领域，使计算机能够从数据中学习。"},
        {"text": "问题：Python 的优点是什么？\n回答：Python 简洁易读，拥有丰富的库支持。"},
        {"text": "问题：什么是深度学习？\n回答：深度学习是机器学习的一个分支，使用多层神经网络。"},
        {"text": "问题：如何学习编程？\n回答：从基础语法开始，多写代码，多实践项目。"},
        {"text": "问题：什么是 GPU？\n回答：GPU 是图形处理器，也常用于深度学习加速计算。"},
    ] * 20  # 重复以增加数据量

    return Dataset.from_list(data)


def main():
    print("=" * 60)
    print("LoRA 基础训练示例")
    print("=" * 60)

    # 1. 加载分词器和模型
    print("\n📝 加载模型...")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # 设置 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 配置 LoRA
    print("\n🔧 配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,  # LoRA 秩
        lora_alpha=32,  # LoRA 缩放
        lora_dropout=0.1,
        target_modules=["c_attn"],  # GPT-2 的注意力模块
        bias="none",
    )

    # 应用 LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. 准备数据
    print("\n📂 准备数据...")
    dataset = create_sample_data()

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )

    # 分割训练集和验证集
    split_dataset = tokenized_dataset.train_test_split(test_size=0.2, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    print(f"  训练样本: {len(train_dataset)}")
    print(f"  验证样本: {len(eval_dataset)}")

    # 4. 配置训练参数
    print("\n⚙️  配置训练参数...")
    training_args = TrainingArguments(
        output_dir="./outputs/basic_example",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=3e-4,
        warmup_steps=10,
        logging_steps=5,
        save_steps=50,
        eval_steps=50,
        evaluation_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),  # 如果有 GPU 则使用混合精度
    )

    # 5. 创建训练器
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # 6. 开始训练
    print("\n🚀 开始训练...")
    print("=" * 60)
    trainer.train()

    # 7. 保存模型
    print("\n💾 保存模型...")
    model.save_pretrained("./outputs/basic_example/final_model")
    tokenizer.save_pretrained("./outputs/basic_example/final_model")

    # 8. 测试推理
    print("\n🧪 测试推理...")
    test_prompt = "问题：什么是 LoRA？\n回答："
    inputs = tokenizer(test_prompt, return_tensors="pt")

    # 移到 GPU（如果可用）
    if torch.cuda.is_available():
        model = model.to("cuda")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=100,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n输入: {test_prompt}")
    print(f"输出: {generated_text}")

    print("\n" + "=" * 60)
    print("✅ 训练完成！")
    print(f"模型保存在: ./outputs/basic_example/final_model")
    print("=" * 60)


if __name__ == "__main__":
    main()
