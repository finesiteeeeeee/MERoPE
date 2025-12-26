#!/usr/bin/env python3
"""
分词器实现
包含BPE和SentencePiece分词器
修复了SentencePiece在Windows上的问题
"""

import re
import json
import os
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
import sentencepiece as spm
import numpy as np
from torchtext.data.utils import get_tokenizer


class BaseTokenizer:
    """基础分词器（基于空格分词）"""

    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self.special_tokens = {
            '<pad>': 0,
            '<sos>': 1,
            '<eos>': 2,
            '<unk>': 3
        }
        self.tokenizer = get_tokenizer('basic_english')

    def build_vocab(self, texts: List[str]):
        """构建词汇表"""
        # 统计词频
        word_freq = Counter()
        for text in texts:
            tokens = self._tokenize(text)
            word_freq.update(tokens)

        # 保留前vocab_size个词（不包括特殊标记）
        most_common = word_freq.most_common(self.vocab_size - len(self.special_tokens))

        # 构建词汇表
        self.word2idx = {token: idx for idx, token in enumerate(self.special_tokens)}
        self.idx2word = {idx: token for token, idx in self.word2idx.items()}

        for word, _ in most_common:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def _tokenize(self, text: str) -> List[str]:
        """基础分词：转换为小写并分词"""
        text = text.lower()
        return self.tokenizer(text)

    def encode(self, text: str, add_special_tokens=True) -> List[int]:
        """编码文本为token IDs"""
        tokens = self._tokenize(text)
        token_ids = []

        if add_special_tokens:
            token_ids.append(self.word2idx['<sos>'])

        for token in tokens:
            token_ids.append(self.word2idx.get(token, self.word2idx['<unk>']))

        if add_special_tokens:
            token_ids.append(self.word2idx['<eos>'])

        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        """解码token IDs为文本"""
        tokens = []
        for token_id in token_ids:
            if token_id in [self.word2idx['<sos>'], self.word2idx['<pad>']]:
                continue
            if token_id == self.word2idx['<eos>']:
                break
            tokens.append(self.idx2word.get(token_id, '<unk>'))

        return ' '.join(tokens)

    def get_vocab_size(self) -> int:
        """获取词汇表大小"""
        return len(self.word2idx)


class BPETokenizer(BaseTokenizer):
    """BPE分词器"""

    def __init__(self, vocab_size=10000):
        super().__init__(vocab_size)
        self.bpe_codes = {}
        self.bpe_rank = {}

    def _get_stats(self, vocab: Dict[str, int]) -> Dict[Tuple[str, str], int]:
        """统计字符对频率"""
        pairs = defaultdict(int)
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def _merge_vocab(self, pair: Tuple[str, str], vocab: Dict[str, int]) -> Dict[str, int]:
        """合并字符对"""
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        new_vocab = {}
        pattern = re.compile(r'(?<!\S)' + re.escape(bigram) + r'(?!\S)')

        for word in vocab:
            new_word = pattern.sub(replacement, word)
            new_vocab[new_word] = vocab[word]

        return new_vocab

    def build_vocab(self, texts: List[str]):
        """构建BPE词汇表"""
        # 初始词汇：字符级
        vocab = Counter()
        for text in texts:
            text = text.lower()
            # 在字符间添加空格，最后合并空格
            tokens = ' '.join(list(text.replace(' ', '▁')))
            vocab[tokens] += 1

        # 转换为字典
        vocab_dict = dict(vocab)

        # 应用BPE合并
        merges = []
        num_merges = min(self.vocab_size - len(self.special_tokens) - 256,  # 保留ASCII字符
                         len(vocab_dict) - 1)

        for i in range(num_merges):
            pairs = self._get_stats(vocab_dict)
            if not pairs:
                break

            best_pair = max(pairs, key=pairs.get)
            merges.append(best_pair)
            vocab_dict = self._merge_vocab(best_pair, vocab_dict)

        # 保存BPE合并规则
        self.bpe_codes = {pair: idx for idx, pair in enumerate(merges)}
        self.bpe_rank = {pair: idx for idx, pair in enumerate(merges)}

        # 构建最终词汇表
        self.word2idx = {token: idx for idx, token in enumerate(self.special_tokens)}

        # 添加ASCII字符
        for i in range(256):
            self.word2idx[chr(i)] = len(self.word2idx)

        # 添加BPE合并后的token
        for pair in merges:
            token = ''.join(pair)
            self.word2idx[token] = len(self.word2idx)

        self.idx2word = {idx: token for token, idx in self.word2idx.items()}

    def _tokenize(self, text: str) -> List[str]:
        """BPE分词"""
        text = text.lower()

        # 将空格替换为特殊符号
        text = text.replace(' ', '▁')

        # 字符级分割
        tokens = list(text)

        # 应用BPE合并
        while True:
            # 查找可合并的字符对
            min_pair = None
            min_rank = float('inf')

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                if pair in self.bpe_rank and self.bpe_rank[pair] < min_rank:
                    min_rank = self.bpe_rank[pair]
                    min_pair = pair

            if min_pair is None:
                break

            # 合并字符对
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == min_pair:
                    new_tokens.append(''.join(min_pair))
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return tokens


class SentencePieceTokenizer(BaseTokenizer):
    """SentencePiece分词器包装 - 修复Windows兼容性问题"""

    def __init__(self, vocab_size=10000, model_prefix="spm_model"):
        super().__init__(vocab_size)
        self.model_prefix = model_prefix
        self.sp_model = None

    def build_vocab(self, texts: List[str]):
        """训练SentencePiece模型"""
        print("训练SentencePiece模型...")

        # 保存文本到临时文件
        temp_file = f"{self.model_prefix}_input.txt"
        with open(temp_file, 'w', encoding='utf-8') as f:
            for text in texts[:min(10000, len(texts))]:  # 限制训练数据量
                f.write(text.lower() + '\n')

        # SentencePiece训练参数 - 使用字典参数而不是字符串
        train_args = {
            'input': temp_file,
            'model_prefix': self.model_prefix,
            'vocab_size': self.vocab_size,
            'character_coverage': 1.0,
            'model_type': 'bpe',
            'pad_id': 0,
            'bos_id': 1,
            'eos_id': 2,
            'unk_id': 3
        }

        # 训练模型
        try:
            spm.SentencePieceTrainer.Train(**train_args)
        except Exception as e:
            print(f"SentencePiece训练失败: {e}")
            print("尝试使用命令行参数格式...")
            # 备选方案：使用命令行字符串格式
            train_args_str = f'--input={temp_file} --model_prefix={self.model_prefix} --vocab_size={self.vocab_size} --character_coverage=1.0 --model_type=bpe --pad_id=0 --bos_id=1 --eos_id=2 --unk_id=3'
            spm.SentencePieceTrainer.Train(train_args_str)

        # 加载模型
        self.sp_model = spm.SentencePieceProcessor()
        model_file = f"{self.model_prefix}.model"
        if os.path.exists(model_file):
            self.sp_model.Load(model_file)
        else:
            raise FileNotFoundError(f"模型文件未找到: {model_file}")

        # 构建词汇表映射
        self.word2idx = {self.sp_model.IdToPiece(i): i for i in range(self.sp_model.GetPieceSize())}
        self.idx2word = {i: piece for piece, i in self.word2idx.items()}

        # 添加特殊标记映射
        self.special_tokens = {
            '<pad>': self.sp_model.pad_id(),
            '<sos>': self.sp_model.bos_id(),
            '<eos>': self.sp_model.eos_id(),
            '<unk>': self.sp_model.unk_id()
        }

        # 清理临时文件
        try:
            os.remove(temp_file)
            vocab_file = f"{self.model_prefix}.vocab"
            if os.path.exists(vocab_file):
                os.remove(vocab_file)
        except:
            pass

    def encode(self, text: str, add_special_tokens=True) -> List[int]:
        """编码文本为token IDs"""
        if self.sp_model is None:
            raise ValueError("SentencePiece模型未训练")

        text = text.lower()
        if add_special_tokens:
            return self.sp_model.EncodeAsIds(text, enable_sampling=False, add_bos=True, add_eos=True)
        else:
            return self.sp_model.EncodeAsIds(text, enable_sampling=False, add_bos=False, add_eos=False)

    def decode(self, token_ids: List[int]) -> str:
        """解码token IDs为文本"""
        if self.sp_model is None:
            raise ValueError("SentencePiece模型未训练")

        # 移除特殊标记
        filtered_ids = []
        for token_id in token_ids:
            if token_id in [self.sp_model.bos_id(), self.sp_model.pad_id()]:
                continue
            if token_id == self.sp_model.eos_id():
                break
            filtered_ids.append(token_id)

        return self.sp_model.DecodeIds(filtered_ids)

    def get_vocab_size(self) -> int:
        """获取词汇表大小"""
        if self.sp_model:
            return self.sp_model.GetPieceSize()
        return len(self.word2idx)


def load_dataset(file_path: str, max_samples=None) -> Tuple[List[str], List[str]]:
    """加载WMT14格式的数据集"""
    de_texts = []
    en_texts = []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"文件未找到: {file_path}")
        print("请先运行 download_dataset.py 下载数据集")
        return [], []

    current_lang = None
    count = 0

    for line in lines:
        if max_samples and count >= max_samples:
            break

        line = line.strip()
        if line.startswith('de:'):
            de_texts.append(line[3:].strip())
            current_lang = 'de'
        elif line.startswith('en:'):
            if current_lang == 'de':  # 确保有对应的德文
                en_texts.append(line[3:].strip())
                count += 1
            current_lang = 'en'

    # 确保两个列表长度相同
    min_len = min(len(de_texts), len(en_texts))
    de_texts = de_texts[:min_len]
    en_texts = en_texts[:min_len]

    print(f"从 {file_path} 加载了 {len(de_texts)} 条数据")
    return de_texts, en_texts


def create_tokenizer(tokenizer_type: str, vocab_size: int, train_texts: List[str]):
    """创建指定类型的分词器"""
    print(f"创建 {tokenizer_type} 分词器，词汇表大小: {vocab_size}")

    if tokenizer_type == 'bpe':
        tokenizer = BPETokenizer(vocab_size=vocab_size)
    elif tokenizer_type == 'sentencepiece':
        tokenizer = SentencePieceTokenizer(vocab_size=vocab_size)
    else:
        tokenizer = BaseTokenizer(vocab_size=vocab_size)

    print(f"正在构建词汇表...")
    tokenizer.build_vocab(train_texts)
    print(f"词汇表构建完成，大小: {tokenizer.get_vocab_size()}")

    return tokenizer


# 添加简单的测试函数
def test_sentencepiece():
    """测试SentencePiece分词器"""
    print("测试SentencePiece分词器...")

    # 创建测试数据
    test_texts = [
        "Hello world! This is a test.",
        "Another example sentence for testing.",
        "The quick brown fox jumps over the lazy dog."
    ]

    try:
        # 创建分词器
        tokenizer = SentencePieceTokenizer(vocab_size=100)
        tokenizer.build_vocab(test_texts)

        # 测试编码解码
        text = "Hello world!"
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        print(f"原文: {text}")
        print(f"编码: {encoded}")
        print(f"解码: {decoded}")
        print(f"词汇表大小: {tokenizer.get_vocab_size()}")
        print("SentencePiece测试成功!")

    except Exception as e:
        print(f"SentencePiece测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 测试分词器
    test_texts = [
        "Hello world! This is a test.",
        "Another example sentence for testing.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine translation is an interesting field."
    ]

    print("测试BaseTokenizer:")
    base_tokenizer = BaseTokenizer(vocab_size=100)
    base_tokenizer.build_vocab(test_texts)
    encoded = base_tokenizer.encode(test_texts[0])
    print(f"  原文: {test_texts[0]}")
    print(f"  编码: {encoded[:10]}...")  # 只显示前10个token
    print(f"  解码: {base_tokenizer.decode(encoded)}")
    print(f"  词汇表大小: {base_tokenizer.get_vocab_size()}")

    # 测试SentencePiece
    test_sentencepiece()