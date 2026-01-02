#!/usr/bin/env python3
"""
数据准备脚本

支持多种格式的数据转换和预处理
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict
from collections import Counter


class DataPreparator:
    """数据准备工具"""

    def __init__(self, seed: int = 42):
        random.seed(seed)

    def load_data(self, input_file: str, format: str = "auto") -> List[Dict]:
        """
        加载数据

        Args:
            input_file: 输入文件路径
            format: 数据格式 (auto/jsonl/json/csv)

        Returns:
            数据列表
        """
        print(f"📂 加载数据: {input_file}")

        if format == "auto":
            # 根据文件扩展名自动判断
            suffix = Path(input_file).suffix.lower()
            if suffix == ".jsonl":
                format = "jsonl"
            elif suffix == ".json":
                format = "json"
            elif suffix == ".csv":
                format = "csv"
            else:
                raise ValueError(f"无法识别文件格式: {suffix}")

        data = []

        if format == "jsonl":
            with open(input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    data.append(json.loads(line))

        elif format == "json":
            with open(input_file, 'r', encoding='utf-8') as f:
                content = json.load(f)
                if isinstance(content, list):
                    data = content
                else:
                    data = [content]

        elif format == "csv":
            import csv
            with open(input_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                data = list(reader)

        print(f"  加载了 {len(data)} 条数据")
        return data

    def validate_data(self, data: List[Dict]) -> bool:
        """
        验证数据格式

        Args:
            data: 数据列表

        Returns:
            是否有效
        """
        print("\n🔍 验证数据格式...")

        required_fields = {"instruction", "output"}
        optional_fields = {"input"}

        valid_count = 0
        invalid_examples = []

        for i, item in enumerate(data):
            # 检查必需字段
            if not all(field in item for field in required_fields):
                invalid_examples.append(f"第 {i+1} 条数据缺少必需字段")
                continue

            # 检查空值
            if not item.get("instruction") or not item.get("output"):
                invalid_examples.append(f"第 {i+1} 条数据包含空值")
                continue

            valid_count += 1

        if invalid_examples:
            print(f"  ⚠️  发现 {len(invalid_examples)} 条无效数据:")
            for example in invalid_examples[:5]:  # 只显示前5个
                print(f"    - {example}")
            if len(invalid_examples) > 5:
                print(f"    ... 还有 {len(invalid_examples) - 5} 条")

        print(f"  ✅ 有效数据: {valid_count}/{len(data)}")

        return valid_count > 0

    def analyze_data(self, data: List[Dict]):
        """
        分析数据统计信息

        Args:
            data: 数据列表
        """
        print("\n📊 数据分析:")

        # 统计长度
        instruction_lengths = [len(item.get("instruction", "")) for item in data]
        input_lengths = [len(item.get("input", "")) for item in data]
        output_lengths = [len(item.get("output", "")) for item in data]

        print(f"\n  指令长度:")
        print(f"    平均: {sum(instruction_lengths) / len(instruction_lengths):.1f} 字符")
        print(f"    最大: {max(instruction_lengths)} 字符")
        print(f"    最小: {min(instruction_lengths)} 字符")

        print(f"\n  输入长度:")
        print(f"    平均: {sum(input_lengths) / len(input_lengths):.1f} 字符")
        print(f"    最大: {max(input_lengths)} 字符")

        print(f"\n  输出长度:")
        print(f"    平均: {sum(output_lengths) / len(output_lengths):.1f} 字符")
        print(f"    最大: {max(output_lengths)} 字符")
        print(f"    最小: {min(output_lengths)} 字符")

        # 统计有输入的样本数量
        with_input = sum(1 for item in data if item.get("input"))
        print(f"\n  包含输入字段: {with_input}/{len(data)} ({with_input/len(data)*100:.1f}%)")

    def split_data(
        self,
        data: List[Dict],
        train_ratio: float = 0.9,
        shuffle: bool = True
    ) -> tuple:
        """
        分割训练集和验证集

        Args:
            data: 数据列表
            train_ratio: 训练集比例
            shuffle: 是否打乱

        Returns:
            (train_data, val_data)
        """
        print(f"\n✂️  分割数据集 (训练集比例: {train_ratio})")

        if shuffle:
            data = data.copy()
            random.shuffle(data)

        split_idx = int(len(data) * train_ratio)
        train_data = data[:split_idx]
        val_data = data[split_idx:]

        print(f"  训练集: {len(train_data)} 条")
        print(f"  验证集: {len(val_data)} 条")

        return train_data, val_data

    def save_data(self, data: List[Dict], output_file: str):
        """
        保存数据

        Args:
            data: 数据列表
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"  保存到: {output_file}")

    def create_sample_data(self, output_file: str, num_samples: int = 100):
        """
        创建示例数据

        Args:
            output_file: 输出文件路径
            num_samples: 样本数量
        """
        print(f"\n🎲 生成示例数据 ({num_samples} 条)")

        # 示例任务模板
        templates = [
            {
                "instruction": "将以下句子翻译成英文",
                "input": "今天天气很好",
                "output": "The weather is nice today"
            },
            {
                "instruction": "总结以下内容",
                "input": "人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。",
                "output": "人工智能是创建智能系统的计算机科学分支。"
            },
            {
                "instruction": "回答问题",
                "input": "什么是机器学习？",
                "output": "机器学习是人工智能的一个子领域，使计算机能够从数据中学习并改进，而无需明确编程。"
            },
            {
                "instruction": "改写句子",
                "input": "这个问题很难解决",
                "output": "解决这个问题具有挑战性"
            },
            {
                "instruction": "生成故事开头",
                "input": "",
                "output": "在一个遥远的星球上，有一座漂浮在云端的城市..."
            },
        ]

        data = []
        for i in range(num_samples):
            template = templates[i % len(templates)]
            # 添加一些变化
            item = {
                "instruction": template["instruction"],
                "input": template["input"],
                "output": template["output"] + f" [示例-{i+1}]"
            }
            data.append(item)

        self.save_data(data, output_file)


def main():
    parser = argparse.ArgumentParser(description="数据准备工具")

    parser.add_argument("--input_file", type=str, help="输入文件路径")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="输出目录")
    parser.add_argument("--format", type=str, default="auto", choices=["auto", "jsonl", "json", "csv"], help="输入格式")
    parser.add_argument("--train_ratio", type=float, default=0.9, help="训练集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--create_sample", action="store_true", help="创建示例数据")
    parser.add_argument("--num_samples", type=int, default=100, help="示例数据数量")

    args = parser.parse_args()

    preparator = DataPreparator(seed=args.seed)

    print("=" * 60)
    print("数据准备工具")
    print("=" * 60)

    # 创建示例数据
    if args.create_sample:
        sample_file = Path(args.output_dir) / "sample_data.jsonl"
        preparator.create_sample_data(str(sample_file), args.num_samples)
        print(f"\n✅ 示例数据已创建: {sample_file}")
        return

    # 加载数据
    if not args.input_file:
        print("❌ 请提供 --input_file 或使用 --create_sample 创建示例数据")
        return

    data = preparator.load_data(args.input_file, args.format)

    # 验证数据
    if not preparator.validate_data(data):
        print("\n❌ 数据验证失败")
        return

    # 分析数据
    preparator.analyze_data(data)

    # 分割数据
    train_data, val_data = preparator.split_data(data, args.train_ratio)

    # 保存数据
    print("\n💾 保存处理后的数据:")
    output_dir = Path(args.output_dir)
    preparator.save_data(train_data, str(output_dir / "train.jsonl"))
    preparator.save_data(val_data, str(output_dir / "val.jsonl"))

    print("\n" + "=" * 60)
    print("✅ 数据准备完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
