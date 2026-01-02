#!/usr/bin/env python3
"""
LoRA 模型推理脚本
"""

import argparse
import json
import torch
from typing import List, Dict
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


class LoRAInference:
    """LoRA 推理器"""

    def __init__(
        self,
        base_model_name: str,
        lora_model_path: str,
        device: str = "auto"
    ):
        """
        初始化推理器

        Args:
            base_model_name: 基础模型名称或路径
            lora_model_path: LoRA 适配器路径
            device: 设备 (cuda/cpu/auto)
        """
        print("=" * 60)
        print("初始化 LoRA 推理器")
        print("=" * 60)

        # 加载分词器
        print(f"\n📝 加载分词器: {base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载基础模型
        print(f"\n🤖 加载基础模型: {base_model_name}")
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16,
            device_map=device if device == "auto" else None,
        )

        # 加载 LoRA 权重
        print(f"\n🔧 加载 LoRA 适配器: {lora_model_path}")
        self.model = PeftModel.from_pretrained(self.base_model, lora_model_path)
        self.model.eval()

        # 设置设备
        if device != "auto":
            self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
            self.model = self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device

        print(f"\n✅ 模型加载完成，使用设备: {self.device}")

    def generate(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        num_return_sequences: int = 1,
        do_sample: bool = True,
    ) -> List[str]:
        """
        生成文本

        Args:
            prompt: 输入提示
            max_length: 最大生成长度
            temperature: 温度参数
            top_p: nucleus sampling 参数
            top_k: top-k sampling 参数
            num_return_sequences: 返回序列数量
            do_sample: 是否采样

        Returns:
            生成的文本列表
        """
        # 编码输入
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_return_sequences=num_return_sequences,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # 解码输出
        results = []
        for output in outputs:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            results.append(text)

        return results

    def batch_generate(
        self,
        prompts: List[str],
        batch_size: int = 8,
        **generate_kwargs
    ) -> List[str]:
        """
        批量生成

        Args:
            prompts: 输入提示列表
            batch_size: 批次大小
            **generate_kwargs: 生成参数

        Returns:
            生成的文本列表
        """
        results = []

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]

            # 编码批次
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 生成
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    **generate_kwargs,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # 解码
            for output in outputs:
                text = self.tokenizer.decode(output, skip_special_tokens=True)
                results.append(text)

            print(f"已处理 {min(i + batch_size, len(prompts))}/{len(prompts)} 个样本")

        return results


def main():
    parser = argparse.ArgumentParser(description="LoRA 模型推理")

    parser.add_argument("--base_model", type=str, required=True, help="基础模型名称或路径")
    parser.add_argument("--lora_model", type=str, required=True, help="LoRA 模型路径")
    parser.add_argument("--prompt", type=str, help="单个输入提示")
    parser.add_argument("--input_file", type=str, help="输入文件路径 (JSONL)")
    parser.add_argument("--output_file", type=str, help="输出文件路径 (JSONL)")
    parser.add_argument("--batch_size", type=int, default=8, help="批次大小")
    parser.add_argument("--max_length", type=int, default=512, help="最大生成长度")
    parser.add_argument("--temperature", type=float, default=0.7, help="温度")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k")
    parser.add_argument("--device", type=str, default="auto", help="设备 (cuda/cpu/auto)")

    args = parser.parse_args()

    # 初始化推理器
    inference = LoRAInference(
        base_model_name=args.base_model,
        lora_model_path=args.lora_model,
        device=args.device,
    )

    # 单个提示
    if args.prompt:
        print("\n" + "=" * 60)
        print("生成结果")
        print("=" * 60)
        print(f"\n输入: {args.prompt}")

        results = inference.generate(
            args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

        print(f"\n输出: {results[0]}")

    # 批量处理
    elif args.input_file and args.output_file:
        print("\n" + "=" * 60)
        print("批量处理")
        print("=" * 60)

        # 读取输入
        prompts = []
        with open(args.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                if 'prompt' in data:
                    prompts.append(data['prompt'])
                elif 'instruction' in data:
                    instruction = data['instruction']
                    input_text = data.get('input', '')
                    if input_text:
                        prompt = f"指令：{instruction}\n输入：{input_text}\n输出："
                    else:
                        prompt = f"指令：{instruction}\n输出："
                    prompts.append(prompt)

        print(f"\n读取了 {len(prompts)} 个样本")

        # 批量生成
        results = inference.batch_generate(
            prompts,
            batch_size=args.batch_size,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

        # 保存结果
        with open(args.output_file, 'w', encoding='utf-8') as f:
            for prompt, result in zip(prompts, results):
                output = {
                    'prompt': prompt,
                    'generated': result,
                }
                f.write(json.dumps(output, ensure_ascii=False) + '\n')

        print(f"\n✅ 结果已保存到: {args.output_file}")

    else:
        print("❌ 请提供 --prompt 或 (--input_file 和 --output_file)")


if __name__ == "__main__":
    main()
