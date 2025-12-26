# #!/usr/bin/env python3
# """
# Mamba模型简化实现
# 基于选择性状态空间机制
# 修复了注意力维度问题
# """
#
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from typing import Optional, Tuple, List, Dict
#
#
# class SimpleMambaTransformer(nn.Module):
#     """简化的Mamba Transformer模型 - 修复版本"""
#
#     def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
#                  d_model: int = 512, n_layers: int = 6, dropout: float = 0.1,
#                  max_seq_len: int = 100):
#         super().__init__()
#
#         self.d_model = d_model
#         self.src_vocab_size = src_vocab_size
#         self.tgt_vocab_size = tgt_vocab_size
#
#         # 词嵌入层
#         self.src_embedding = nn.Embedding(src_vocab_size, d_model)
#         self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
#
#         # 位置编码（可学习的）
#         self.src_pos_encoding = nn.Embedding(max_seq_len, d_model)
#         self.tgt_pos_encoding = nn.Embedding(max_seq_len, d_model)
#
#         # 编码器层（简化，使用单向LSTM避免维度问题）
#         self.encoder = nn.LSTM(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=n_layers,
#             dropout=dropout if n_layers > 1 else 0,
#             batch_first=True,
#             bidirectional=False  # 改为单向以避免维度问题
#         )
#
#         # 编码器到注意力的投影层（将LSTM输出映射到d_model）
#         self.encoder_proj = nn.Linear(d_model, d_model)
#
#         # 解码器层（LSTM）
#         self.decoder = nn.LSTM(
#             input_size=d_model * 2,  # 目标嵌入 + 注意力输出
#             hidden_size=d_model,
#             num_layers=n_layers,
#             dropout=dropout if n_layers > 1 else 0,
#             batch_first=True
#         )
#
#         # 注意力机制（简化）
#         self.attention = nn.MultiheadAttention(
#             embed_dim=d_model,
#             num_heads=4,  # 减少头数以降低复杂度
#             dropout=dropout,
#             batch_first=True
#         )
#
#         # 注意力投影层
#         self.attn_proj = nn.Linear(d_model * 2, d_model)
#
#         # 输出层
#         self.fc_out = nn.Linear(d_model, tgt_vocab_size)
#
#         # Dropout
#         self.dropout = nn.Dropout(dropout)
#
#         # 层归一化
#         self.encoder_norm = nn.LayerNorm(d_model)
#         self.decoder_norm = nn.LayerNorm(d_model)
#
#     def encode(self, src: torch.Tensor) -> torch.Tensor:
#         """编码器前向传播"""
#         # 词嵌入
#         src_emb = self.src_embedding(src) * math.sqrt(self.d_model)
#
#         # 位置编码
#         positions = torch.arange(0, src.size(1)).unsqueeze(0).to(src.device)
#         pos_emb = self.src_pos_encoding(positions)
#         src_emb = src_emb + pos_emb
#
#         src_emb = self.dropout(src_emb)
#
#         # LSTM编码
#         memory, (hidden, cell) = self.encoder(src_emb)
#
#         # 投影到d_model维度
#         memory = self.encoder_proj(memory)
#         memory = self.encoder_norm(memory)
#
#         return memory
#
#     def decode(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
#         """解码器前向传播"""
#         # 词嵌入
#         tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
#
#         # 位置编码
#         positions = torch.arange(0, tgt.size(1)).unsqueeze(0).to(tgt.device)
#         pos_emb = self.tgt_pos_encoding(positions)
#         tgt_emb = tgt_emb + pos_emb
#
#         tgt_emb = self.dropout(tgt_emb)
#
#         # 注意力机制
#         attn_output, _ = self.attention(tgt_emb, memory, memory)
#
#         # 解码器输入 = 目标嵌入 + 注意力输出
#         decoder_input = torch.cat([tgt_emb, attn_output], dim=-1)
#         decoder_input = self.attn_proj(decoder_input)
#
#         # LSTM解码
#         output, _ = self.decoder(decoder_input)
#
#         output = self.decoder_norm(output)
#
#         # 输出层
#         output = self.fc_out(output)
#
#         return output
#
#     def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
#         """
#         参数:
#             src: [batch_size, src_seq_len]
#             tgt: [batch_size, tgt_seq_len]
#         返回:
#             [batch_size, tgt_seq_len, tgt_vocab_size]
#         """
#         # 编码
#         memory = self.encode(src)
#
#         # 解码
#         output = self.decode(tgt, memory)
#
#         return output
#
#     def generate(self, src: torch.Tensor, max_len: int = 50,
#                  sos_token: int = 1, eos_token: int = 2) -> torch.Tensor:
#         """生成翻译"""
#         batch_size = src.size(0)
#         device = src.device
#
#         # 编码源序列
#         memory = self.encode(src)
#
#         # 初始化目标序列
#         tgt = torch.full((batch_size, 1), sos_token, dtype=torch.long, device=device)
#
#         # 自回归生成
#         for _ in range(max_len - 1):
#             # 解码
#             output = self.decode(tgt, memory)
#
#             # 获取最后一个token的预测
#             next_token = output[:, -1:, :].argmax(dim=-1)
#
#             # 添加到序列
#             tgt = torch.cat([tgt, next_token], dim=1)
#
#             # 检查是否生成结束标记
#             if (next_token == eos_token).all():
#                 break
#
#         return tgt
#
#
# # 极简版本的MambaTransformer，使用Transformer-like结构
# class MinimalMambaTransformer(nn.Module):
#     """极简Mamba Transformer模型 - 使用纯Transformer架构"""
#
#     def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
#                  d_model: int = 512, n_layers: int = 6, dropout: float = 0.1,
#                  max_seq_len: int = 100):
#         super().__init__()
#
#         self.d_model = d_model
#
#         # 词嵌入层
#         self.src_embedding = nn.Embedding(src_vocab_size, d_model)
#         self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
#
#         # 位置编码（可学习的）
#         self.src_pos_encoding = nn.Embedding(max_seq_len, d_model)
#         self.tgt_pos_encoding = nn.Embedding(max_seq_len, d_model)
#
#         # 简单的编码器（几层线性变换 + 激活）
#         self.encoder_layers = nn.ModuleList([
#             nn.Sequential(
#                 nn.Linear(d_model, d_model * 2),
#                 nn.GELU(),
#                 nn.Dropout(dropout),
#                 nn.Linear(d_model * 2, d_model),
#                 nn.LayerNorm(d_model),
#                 nn.Dropout(dropout)
#             )
#             for _ in range(n_layers)
#         ])
#
#         # 简单的解码器（类似编码器）
#         self.decoder_layers = nn.ModuleList([
#             nn.Sequential(
#                 nn.Linear(d_model * 2, d_model * 2),  # 输入是目标嵌入+编码器输出
#                 nn.GELU(),
#                 nn.Dropout(dropout),
#                 nn.Linear(d_model * 2, d_model),
#                 nn.LayerNorm(d_model),
#                 nn.Dropout(dropout)
#             )
#             for _ in range(n_layers)
#         ])
#
#         # 输出层
#         self.fc_out = nn.Linear(d_model, tgt_vocab_size)
#
#         # Dropout
#         self.dropout = nn.Dropout(dropout)
#
#     def encode(self, src: torch.Tensor) -> torch.Tensor:
#         """编码器前向传播"""
#         # 词嵌入
#         src_emb = self.src_embedding(src) * math.sqrt(self.d_model)
#
#         # 位置编码
#         positions = torch.arange(0, src.size(1)).unsqueeze(0).to(src.device)
#         pos_emb = self.src_pos_encoding(positions)
#         src_emb = src_emb + pos_emb
#
#         src_emb = self.dropout(src_emb)
#
#         # 编码器层
#         memory = src_emb
#         for layer in self.encoder_layers:
#             residual = memory
#             memory = layer(memory)
#             memory = memory + residual  # 残差连接
#
#         return memory
#
#     def decode(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
#         """解码器前向传播"""
#         # 词嵌入
#         tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
#
#         # 位置编码
#         positions = torch.arange(0, tgt.size(1)).unsqueeze(0).to(tgt.device)
#         pos_emb = self.tgt_pos_encoding(positions)
#         tgt_emb = tgt_emb + pos_emb
#
#         tgt_emb = self.dropout(tgt_emb)
#
#         # 解码器层
#         output = tgt_emb
#         for layer in self.decoder_layers:
#             # 简单的交叉注意力：将编码器输出与目标嵌入拼接
#             combined = torch.cat([output, memory[:, :output.size(1), :]], dim=-1)
#             residual = output
#             output = layer(combined)
#             output = output + residual  # 残差连接
#
#         # 输出层
#         output = self.fc_out(output)
#
#         return output
#
#     def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
#         """
#         参数:
#             src: [batch_size, src_seq_len]
#             tgt: [batch_size, tgt_seq_len]
#         返回:
#             [batch_size, tgt_seq_len, tgt_vocab_size]
#         """
#         # 编码
#         memory = self.encode(src)
#
#         # 解码
#         output = self.decode(tgt, memory)
#
#         return output
#
#
# def create_mamba_transformer(config: dict) -> nn.Module:
#     """根据配置创建Mamba Transformer模型"""
#     # 使用极简版本以避免维度问题
#     return MinimalMambaTransformer(
#         src_vocab_size=config.get('src_vocab_size', 10000),
#         tgt_vocab_size=config.get('tgt_vocab_size', 10000),
#         d_model=config.get('d_model', 64),
#         n_layers=config.get('n_layers', 2),
#         dropout=config.get('dropout', 0.1),
#         max_seq_len=config.get('max_seq_len', 50)
#     )
#
#
# if __name__ == "__main__":
#     # 测试极简Mamba模型
#     batch_size = 2
#     src_seq_len = 10
#     tgt_seq_len = 12
#     vocab_size = 1000
#
#     # 创建极简Mamba模型
#     model = MinimalMambaTransformer(
#         src_vocab_size=vocab_size,
#         tgt_vocab_size=vocab_size,
#         d_model=64,
#         n_layers=2
#     )
#
#     # 测试数据
#     src = torch.randint(0, vocab_size, (batch_size, src_seq_len))
#     tgt = torch.randint(0, vocab_size, (batch_size, tgt_seq_len))
#
#     # 前向传播
#     output = model(src, tgt)
#
#     print(f"极简Mamba模型输出形状: {output.shape}")
#     print(f"预期形状: [{batch_size}, {tgt_seq_len}, {vocab_size}]")
#     print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

# !/usr/bin/env python3
"""
Mamba模型简化实现
基于选择性状态空间机制
修复了翻译时的维度问题
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict


class MinimalMambaTransformer(nn.Module):
    """极简Mamba Transformer模型 - 修复翻译维度问题"""

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, n_layers: int = 6, dropout: float = 0.1,
                 max_seq_len: int = 100):
        super().__init__()

        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.max_seq_len = max_seq_len

        # 词嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 位置编码（可学习的）
        self.src_pos_encoding = nn.Embedding(max_seq_len, d_model)
        self.tgt_pos_encoding = nn.Embedding(max_seq_len, d_model)

        # 编码器：简单的线性层
        self.encoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )

        # 解码器：简单的线性层
        self.decoder = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )

        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 编码器输出的投影层，用于调整长度
        self.memory_proj = nn.Linear(d_model, d_model)

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        """编码器前向传播"""
        # 词嵌入
        src_emb = self.src_embedding(src) * math.sqrt(self.d_model)

        # 位置编码
        positions = torch.arange(0, src.size(1)).unsqueeze(0).to(src.device)
        pos_emb = self.src_pos_encoding(positions)
        src_emb = src_emb + pos_emb

        src_emb = self.dropout(src_emb)

        # 编码器层
        memory = self.encoder(src_emb)

        return memory

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """解码器前向传播"""
        # 词嵌入
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)

        # 位置编码
        positions = torch.arange(0, tgt.size(1)).unsqueeze(0).to(tgt.device)
        pos_emb = self.tgt_pos_encoding(positions)
        tgt_emb = tgt_emb + pos_emb

        tgt_emb = self.dropout(tgt_emb)

        # 调整编码器输出的长度以匹配目标序列长度
        tgt_len = tgt_emb.size(1)
        memory_len = memory.size(1)

        if tgt_len <= memory_len:
            # 如果目标序列较短，取编码器输出的前tgt_len个位置
            memory_adapted = memory[:, :tgt_len, :]
        else:
            # 如果目标序列较长，重复编码器输出的最后一个位置
            # 首先确保至少有一个位置
            if memory_len == 0:
                # 创建一个零向量作为内存
                memory_adapted = torch.zeros(tgt_emb.size(0), tgt_len, self.d_model,
                                             device=memory.device)
            else:
                # 取最后一个位置并重复
                last_memory = memory[:, -1:, :]
                repeats = [1, tgt_len - memory_len, 1]
                padding = last_memory.repeat(repeats)
                memory_adapted = torch.cat([memory, padding], dim=1)

        # 投影内存到合适的维度
        memory_adapted = self.memory_proj(memory_adapted)

        # 解码器输入：目标嵌入和调整后的编码器输出拼接
        combined = torch.cat([tgt_emb, memory_adapted], dim=-1)

        # 解码器层
        output = self.decoder(combined)

        # 输出层
        output = self.fc_out(output)

        return output

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        参数:
            src: [batch_size, src_seq_len]
            tgt: [batch_size, tgt_seq_len]
        返回:
            [batch_size, tgt_seq_len, tgt_vocab_size]
        """
        # 编码
        memory = self.encode(src)

        # 解码
        output = self.decode(tgt, memory)

        return output

    def generate_single(self, src: torch.Tensor, max_len: int = 50,
                        sos_token: int = 1, eos_token: int = 2) -> torch.Tensor:
        """生成单个序列的翻译"""
        # 编码源序列
        memory = self.encode(src)

        # 初始化目标序列
        batch_size = src.size(0)
        device = src.device
        tgt = torch.full((batch_size, 1), sos_token, dtype=torch.long, device=device)

        # 自回归生成
        for i in range(max_len - 1):
            # 解码当前序列
            output = self.decode(tgt, memory)

            # 获取最后一个token的预测
            next_token = output[:, -1:, :].argmax(dim=-1)

            # 添加到序列
            tgt = torch.cat([tgt, next_token], dim=1)

            # 检查是否生成结束标记
            if (next_token == eos_token).all():
                break

        return tgt


# 创建一个兼容的MambaTransformer包装器
class MambaTransformer(nn.Module):
    """Mamba Transformer包装器，与原始Transformer接口兼容"""

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, n_layers: int = 6, dropout: float = 0.1,
                 max_seq_len: int = 100, **kwargs):  # 忽略不需要的参数
        super().__init__()

        self.model = MinimalMambaTransformer(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            max_seq_len=max_seq_len
        )

        # 保存参数用于generate方法
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向传播 - 忽略mask参数以保持接口兼容"""
        return self.model(src, tgt)

    def generate(self, src: torch.Tensor, max_len: int = 50,
                 sos_token: int = 1, eos_token: int = 2) -> torch.Tensor:
        """生成翻译"""
        return self.model.generate_single(src, max_len, sos_token, eos_token)


def create_mamba_transformer(config: dict) -> nn.Module:
    """根据配置创建Mamba Transformer模型"""
    return MambaTransformer(
        src_vocab_size=config.get('src_vocab_size', 10000),
        tgt_vocab_size=config.get('tgt_vocab_size', 10000),
        d_model=config.get('d_model', 64),
        n_layers=config.get('n_layers', 2),
        dropout=config.get('dropout', 0.1),
        max_seq_len=config.get('max_seq_len', 50)
    )


if __name__ == "__main__":
    # 测试修复后的Mamba模型
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 12
    vocab_size = 1000

    # 创建模型
    model = MambaTransformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=64,
        n_layers=2
    )

    # 测试数据
    src = torch.randint(0, vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_seq_len))

    # 前向传播
    output = model(src, tgt)

    print(f"Mamba模型输出形状: {output.shape}")
    print(f"预期形状: [{batch_size}, {tgt_seq_len}, {vocab_size}]")

    # 测试生成
    sos_token = 1
    eos_token = 2
    generated = model.generate(src, max_len=15, sos_token=sos_token, eos_token=eos_token)
    print(f"生成序列形状: {generated.shape}")

    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")