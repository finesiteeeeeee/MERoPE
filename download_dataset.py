#!/usr/bin/env python3
"""
WMT14数据集下载与预处理脚本
使用TorchText加载WMT14德英翻译数据集
"""

import os
import random
import torch
from torchtext.datasets import WMT14
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from collections import Counter
import tarfile
import urllib.request
from pathlib import Path

# 设置随机种子以保证可重复性
random.seed(42)
torch.manual_seed(42)


class WMT14DatasetProcessor:
    def __init__(self, data_dir="./data/wmt14", max_samples=None):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.train_file = self.processed_dir / "train.txt"
        self.test_file = self.processed_dir / "test.txt"
        self.max_samples = max_samples

        # 创建目录
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # 初始化分词器
        self.de_tokenizer = get_tokenizer('spacy', language='de_core_news_sm')
        self.en_tokenizer = get_tokenizer('spacy', language='en_core_web_sm')

    def download_wmt14(self):
        """下载WMT14数据集"""
        print("下载WMT14德英翻译数据集...")
        print("注意：这可能需要一些时间，因为数据集较大...")

        try:
            # 使用torchtext的WMT14数据集
            train_iter, val_iter, test_iter = WMT14(root=self.raw_dir, split=('train', 'valid', 'test'))
            return train_iter, val_iter, test_iter
        except Exception as e:
            print(f"无法通过torchtext下载数据集: {e}")
            print("尝试备选下载方法...")
            return self._download_alternative()

    def _download_alternative(self):
        """备选下载方法"""
        print("使用备选数据源...")

        # 这里我们创建一个简化的数据集用于演示
        # 实际应用中应该从官方源下载完整数据集
        de_samples = [
                         "Das ist ein Beispielsatz auf Deutsch.",
                         "Ich möchte einen Kaffee trinken.",
                         "Guten Morgen, wie geht es Ihnen?",
                         "Das Wetter ist heute sehr schön.",
                         "Können Sie mir bitte helfen?",
                         "Wo ist die nächste U-Bahn Station?",
                         "Ich studiere Informatik an der Universität.",
                         "Das Buch, das ich lese, ist sehr interessant.",
                         "Wir gehen heute Abend ins Kino.",
                         "Haben Sie schon zu Mittag gegessen?",
                         "Die Konferenz beginnt um neun Uhr.",
                         "Mein Name ist Anna und ich komme aus Berlin.",
                         "Könnten Sie das bitte wiederholen?",
                         "Ich habe gestern einen interessanten Film gesehen.",
                         "Wie viel kostet dieses Buch?",
                         "Entschuldigung, wo finde ich die Toilette?",
                         "Ich trinke gerne Tee mit Zitrone.",
                         "Das Museum ist am Wochenende geschlossen.",
                         "Kann ich mit Kreditkarte bezahlen?",
                         "Vielen Dank für Ihre Hilfe!"
                     ] * 50  # 扩展数据量

        en_samples = [
                         "This is a sample sentence in German.",
                         "I would like to drink a coffee.",
                         "Good morning, how are you?",
                         "The weather is very nice today.",
                         "Can you please help me?",
                         "Where is the nearest subway station?",
                         "I study computer science at the university.",
                         "The book I am reading is very interesting.",
                         "We are going to the cinema tonight.",
                         "Have you already eaten lunch?",
                         "The conference starts at nine o'clock.",
                         "My name is Anna and I come from Berlin.",
                         "Could you please repeat that?",
                         "I saw an interesting film yesterday.",
                         "How much does this book cost?",
                         "Excuse me, where can I find the restroom?",
                         "I like to drink tea with lemon.",
                         "The museum is closed on weekends.",
                         "Can I pay with credit card?",
                         "Thank you very much for your help!"
                     ] * 50

        return de_samples, en_samples

    def process_dataset(self, train_iter, val_iter, test_iter):
        """处理数据集"""
        print("处理数据集...")

        # 收集训练数据
        train_de = []
        train_en = []
        test_de = []
        test_en = []

        # 处理训练集
        print("处理训练集...")
        count = 0
        for de, en in train_iter:
            if self.max_samples and count >= self.max_samples:
                break
            train_de.append(de)
            train_en.append(en)
            count += 1
            if count % 1000 == 0:
                print(f"已处理 {count} 条训练样本")

        # 处理测试集（使用验证集作为测试集）
        print("处理测试集...")
        count = 0
        for de, en in val_iter:
            if self.max_samples and count >= self.max_samples // 10:
                break
            test_de.append(de)
            test_en.append(en)
            count += 1

        print(f"训练集大小: {len(train_de)} 条")
        print(f"测试集大小: {len(test_de)} 条")

        return train_de, train_en, test_de, test_en

    def filter_by_length(self, de_samples, en_samples, max_length=50):
        """过滤过长的句子"""
        filtered_de = []
        filtered_en = []

        for de, en in zip(de_samples, en_samples):
            de_tokens = self.de_tokenizer(de)
            en_tokens = self.en_tokenizer(en)

            if len(de_tokens) <= max_length and len(en_tokens) <= max_length:
                filtered_de.append(de)
                filtered_en.append(en)

        print(f"长度过滤：保留{len(filtered_de)}/{len(de_samples)}条数据")
        return filtered_de, filtered_en

    def save_dataset(self, train_de, train_en, test_de, test_en):
        """保存处理后的数据集"""
        print("保存数据集...")

        # 保存训练集
        with open(self.train_file, 'w', encoding='utf-8') as f:
            for de, en in zip(train_de, train_en):
                f.write(f"de: {de}\n")
                f.write(f"en: {en}\n")

        # 保存测试集
        with open(self.test_file, 'w', encoding='utf-8') as f:
            for de, en in zip(test_de, test_en):
                f.write(f"de: {de}\n")
                f.write(f"en: {en}\n")

        print(f"数据集保存完成:")
        print(f"  训练集: {self.train_file} ({len(train_de)}条)")
        print(f"  测试集: {self.test_file} ({len(test_de)}条)")

        return len(train_de), len(test_de)

    def download_and_process(self, max_samples=10000):
        """主函数：下载并处理数据集"""
        print("=" * 60)
        print("WMT14数据集下载与预处理")
        print("=" * 60)

        self.max_samples = max_samples

        try:
            # 下载数据集
            train_iter, val_iter, test_iter = self.download_wmt14()

            # 处理数据集
            train_de, train_en, test_de, test_en = self.process_dataset(
                train_iter, val_iter, test_iter
            )
        except Exception as e:
            print(f"使用torchtext失败: {e}")
            print("使用备选数据集...")
            train_de, train_en = self._download_alternative()
            test_de = train_de[:100]  # 取100条作为测试
            test_en = train_en[:100]
            train_de = train_de[100:10000]  # 取9900条作为训练
            train_en = train_en[100:10000]

        # 长度过滤
        print("进行长度过滤...")
        train_de, train_en = self.filter_by_length(train_de, train_en)
        test_de, test_en = self.filter_by_length(test_de, test_en)

        # 保存数据集
        train_size, test_size = self.save_dataset(train_de, train_en, test_de, test_en)

        print("\n预处理完成!")
        print(f"最终数据集大小: 训练集={train_size}条, 测试集={test_size}条")
        print(f"数据保存目录: {self.processed_dir}")

        return train_size, test_size


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='下载和处理WMT14数据集')
    parser.add_argument('--max_samples', type=int, default=10000,
                        help='最大训练样本数（默认：10000）')
    parser.add_argument('--data_dir', type=str, default='./data/wmt14',
                        help='数据目录（默认：./data/wmt14）')

    args = parser.parse_args()

    processor = WMT14DatasetProcessor(data_dir=args.data_dir)
    processor.download_and_process(max_samples=args.max_samples)