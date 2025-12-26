#!/usr/bin/env python3
"""
基础训练与测试脚本
支持单模型的训练与测试
修复了evaluate函数的参数问题
"""

import argparse
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# 导入项目模块
from tokenizers import load_dataset, create_tokenizer
from transformer_model import create_transformer
from mamba_model import create_mamba_transformer
from hybrid_model import create_hybrid_model


class TranslationDataset(Dataset):
    """翻译数据集类"""

    def __init__(self, de_texts: List[str], en_texts: List[str],
                 src_tokenizer, tgt_tokenizer, max_len: int = 100):
        self.de_texts = de_texts
        self.en_texts = en_texts
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len

        # 验证数据
        assert len(de_texts) == len(en_texts), "源语言和目标语言数据长度不一致"

    def __len__(self) -> int:
        return len(self.de_texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 编码源文本
        src_text = self.de_texts[idx]
        src_ids = self.src_tokenizer.encode(src_text, add_special_tokens=True)
        src_ids = src_ids[:self.max_len]

        # 编码目标文本
        tgt_text = self.en_texts[idx]
        tgt_ids = self.tgt_tokenizer.encode(tgt_text, add_special_tokens=True)
        tgt_ids = tgt_ids[:self.max_len]

        # 创建decoder输入和输出（teacher forcing）
        decoder_input = tgt_ids[:-1]
        decoder_output = tgt_ids[1:]

        # 填充到相同长度
        src_ids = self._pad_sequence(src_ids, self.max_len)
        decoder_input = self._pad_sequence(decoder_input, self.max_len - 1)
        decoder_output = self._pad_sequence(decoder_output, self.max_len - 1)

        return {
            'src': torch.tensor(src_ids, dtype=torch.long),
            'tgt_input': torch.tensor(decoder_input, dtype=torch.long),
            'tgt_output': torch.tensor(decoder_output, dtype=torch.long)
        }

    def _pad_sequence(self, sequence: List[int], max_len: int) -> List[int]:
        """填充序列到指定长度"""
        pad_token = self.src_tokenizer.word2idx.get('<pad>', 0)
        if len(sequence) < max_len:
            sequence = sequence + [pad_token] * (max_len - len(sequence))
        else:
            sequence = sequence[:max_len]
        return sequence


def train_epoch(model: nn.Module, dataloader: DataLoader,
                criterion: nn.Module, optimizer: optim.Optimizer,
                device: torch.device) -> float:
    """训练一个epoch"""
    model.train()
    total_loss = 0

    for batch in dataloader:
        src = batch['src'].to(device)
        tgt_input = batch['tgt_input'].to(device)
        tgt_output = batch['tgt_output'].to(device)

        # 前向传播
        optimizer.zero_grad()
        output = model(src, tgt_input)

        # 计算损失
        loss = criterion(
            output.reshape(-1, output.shape[-1]),
            tgt_output.reshape(-1)
        )

        # 反向传播
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model: nn.Module, dataloader: DataLoader,
             criterion: nn.Module, device: torch.device) -> float:
    """评估模型"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            src = batch['src'].to(device)
            tgt_input = batch['tgt_input'].to(device)
            tgt_output = batch['tgt_output'].to(device)

            # 前向传播
            output = model(src, tgt_input)

            # 计算损失
            loss = criterion(
                output.reshape(-1, output.shape[-1]),
                tgt_output.reshape(-1)
            )

            total_loss += loss.item()

    return total_loss / len(dataloader)


# def translate_example(model: nn.Module, src_text: str,
#                       src_tokenizer, tgt_tokenizer,
#                       device: torch.device, max_len: int = 50) -> str:
#     """翻译单个示例"""
#     model.eval()
#
#     # 编码源文本
#     src_ids = src_tokenizer.encode(src_text, add_special_tokens=True)
#     src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)
#
#     # 生成翻译
#     if hasattr(model, 'generate'):
#         # Mamba模型有generate方法
#         tgt_ids = model.generate(src_tensor, max_len=max_len)[0].tolist()
#     else:
#         # Transformer模型使用自回归生成
#         sos_token = tgt_tokenizer.word2idx.get('<sos>', 1)
#         eos_token = tgt_tokenizer.word2idx.get('<eos>', 2)
#
#         tgt_ids = [sos_token]
#         for _ in range(max_len - 1):
#             tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long).to(device)
#             output = model(src_tensor, tgt_tensor)
#             next_token = output[0, -1, :].argmax().item()
#             tgt_ids.append(next_token)
#
#             if next_token == eos_token:
#                 break
#
#     # 解码为目标文本
#     tgt_text = tgt_tokenizer.decode(tgt_ids)
#
#     return tgt_text

def translate_example(model: nn.Module, src_text: str,
                      src_tokenizer, tgt_tokenizer,
                      device: torch.device, max_len: int = 50) -> str:
    """翻译单个示例 - 兼容Mamba模型"""
    model.eval()

    # 编码源文本
    src_ids = src_tokenizer.encode(src_text, add_special_tokens=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)

    # 生成翻译
    try:
        # 检查模型是否有generate方法
        if hasattr(model, 'generate'):
            # Mamba模型有generate方法
            tgt_ids = model.generate(src_tensor, max_len=max_len)[0].tolist()
        else:
            # Transformer模型使用自回归生成
            sos_token = tgt_tokenizer.word2idx.get('<sos>', 1)
            eos_token = tgt_tokenizer.word2idx.get('<eos>', 2)

            tgt_ids = [sos_token]
            for _ in range(max_len - 1):
                tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long).to(device)
                output = model(src_tensor, tgt_tensor)
                next_token = output[0, -1, :].argmax().item()
                tgt_ids.append(next_token)

                if next_token == eos_token:
                    break
    except Exception as e:
        print(f"翻译生成失败: {e}")
        # 返回空字符串
        return ""

    # 解码为目标文本
    tgt_text = tgt_tokenizer.decode(tgt_ids)

    return tgt_text


def train_model(config: Dict, device: torch.device = torch.device('cpu')) -> Dict:
    """训练模型的主函数"""
    print(f"使用设备: {device}")
    print(f"配置: {json.dumps(config, indent=2, ensure_ascii=False)}")

    # 加载数据
    data_path = Path("./data/wmt14/processed")
    train_file = data_path / "train.txt"
    test_file = data_path / "test.txt"

    if not train_file.exists() or not test_file.exists():
        print("数据集不存在，请先运行 download_dataset.py")
        return {}

    de_train, en_train = load_dataset(train_file)
    de_test, en_test = load_dataset(test_file)

    print(f"训练集: {len(de_train)} 条，测试集: {len(de_test)} 条")

    # 创建分词器
    print(f"创建 {config['tokenizer_type']} 分词器...")

    # 合并训练文本用于构建词汇表
    all_de_texts = de_train + de_test
    all_en_texts = en_train + en_test

    src_tokenizer = create_tokenizer(
        config['tokenizer_type'],
        config.get('vocab_size', 1000),
        all_de_texts
    )

    tgt_tokenizer = create_tokenizer(
        config['tokenizer_type'],
        config.get('vocab_size', 1000),
        all_en_texts
    )

    print(f"源语言词汇表大小: {src_tokenizer.get_vocab_size()}")
    print(f"目标语言词汇表大小: {tgt_tokenizer.get_vocab_size()}")

    # 创建数据集
    train_dataset = TranslationDataset(
        de_train, en_train, src_tokenizer, tgt_tokenizer,
        max_len=config.get('max_seq_len', 100)
    )

    test_dataset = TranslationDataset(
        de_test, en_test, src_tokenizer, tgt_tokenizer,
        max_len=config.get('max_seq_len', 100)
    )

    # 创建数据加载器
    batch_size = config.get('batch_size', 8)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # CPU环境设为0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # 创建模型
    model_config = {
        'src_vocab_size': src_tokenizer.get_vocab_size(),
        'tgt_vocab_size': tgt_tokenizer.get_vocab_size(),
        'd_model': config.get('d_model', 64),
        'n_heads': config.get('n_heads', 4),
        'd_ff': config.get('d_ff', 128),
        'n_layers': config.get('n_layers', 2),
        'dropout': config.get('dropout', 0.1),
        'max_seq_len': config.get('max_seq_len', 100),
        'pos_encoding': config.get('pos_encoding', 'sinusoidal'),
        'use_rope': config.get('use_rope', False)
    }

    if config['model_type'] == 'hybrid':
        model = create_hybrid_model(model_config)
    elif config['model_type'] == 'mamba':
        model = create_mamba_transformer(model_config)
    else:
        model = create_transformer(model_config)

    model.to(device)

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=src_tokenizer.word2idx.get('<pad>', 0))
    optimizer = optim.Adam(model.parameters(), lr=config.get('learning_rate', 0.0001))

    # 训练循环
    epochs = config.get('epochs', 5)
    train_losses = []
    test_losses = []

    print(f"\n开始训练 ({epochs} epochs)...")
    start_time = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()

        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)

        # 评估 - 修复：使用正确的参数
        test_loss = evaluate(model, test_loader, criterion, device)
        test_losses.append(test_loss)

        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch + 1}/{epochs} | "
              f"训练损失: {train_loss:.4f} | "
              f"测试损失: {test_loss:.4f} | "
              f"时间: {epoch_time:.2f}s")

    total_time = time.time() - start_time

    # 示例翻译
    # print("\n示例翻译:")
    # examples = [
    #     "Das ist ein Beispielsatz auf Deutsch.",
    #     "Ich möchte einen Kaffee trinken.",
    #     "Guten Morgen, wie geht es Ihnen?"
    # ]
    #
    # for example in examples:
    #     translation = translate_example(
    #         model, example, src_tokenizer, tgt_tokenizer, device
    #     )
    #     print(f"  原文: {example}")
    #     print(f"  翻译: {translation}")
    #     print()

    # 保存结果
    results = {
        'model_type': config['model_type'],
        'tokenizer_type': config['tokenizer_type'],
        'pos_encoding': config.get('pos_encoding', 'sinusoidal'),
        'use_rope': config.get('use_rope', False),
        'total_params': total_params,
        'trainable_params': trainable_params,
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': config.get('learning_rate', 0.0001),
        'training_time': total_time,
        'final_train_loss': train_losses[-1],
        'final_test_loss': test_losses[-1],
        'train_losses': train_losses,
        'test_losses': test_losses
    }

    return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Transformer模型训练与测试')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda', 'mps'],
                        help='训练设备 (默认: cpu)')
    parser.add_argument('--model', type=str, default='transformer',
                        choices=['transformer', 'mamba'],
                        help='模型类型 (默认: transformer)')
    parser.add_argument('--tokenizer', type=str, default='bpe',
                        choices=['bpe', 'sentencepiece', 'base'],
                        help='分词器类型 (默认: bpe)')
    parser.add_argument('--pos_encoding', type=str, default='sinusoidal',
                        choices=['sinusoidal', 'learned'],
                        help='位置编码类型 (默认: sinusoidal)')
    parser.add_argument('--use_rope', action='store_true',
                        help='是否使用RoPE位置编码')
    parser.add_argument('--epochs', type=int, default=5,
                        help='训练轮次 (默认: 5)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小 (默认: 8)')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='学习率 (默认: 0.0001)')
    parser.add_argument('--save_results', action='store_true',
                        help='保存结果到文件')

    args = parser.parse_args()

    # 设置设备
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    elif args.device == 'mps' and hasattr(torch, 'mps') and torch.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    # 配置
    config = {
        'model_type': args.model,
        'tokenizer_type': args.tokenizer,
        'pos_encoding': args.pos_encoding,
        'use_rope': args.use_rope,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'd_model': 64,  # 简化模型大小
        'n_heads': 4,
        'd_ff': 128,
        'n_layers': 2,
        'max_seq_len': 50,
        'vocab_size': 1000
    }

    # 训练模型
    results = train_model(config, device)

    # 保存结果
    if args.save_results and results:
        results_dir = Path("./results")
        results_dir.mkdir(exist_ok=True)

        model_name = f"{args.model}_{args.tokenizer}"
        if args.use_rope:
            model_name += "_rope"
        model_name += f"_{args.pos_encoding}"

        results_file = results_dir / f"{model_name}_results.json"

        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存到: {results_file}")

    return results


if __name__ == "__main__":
    main()