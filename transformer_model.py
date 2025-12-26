#!/usr/bin/env python3
"""
Transformer模型核心实现
包含原始Transformer、RoPE位置编码等
简化RoPE实现
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """原始Transformer的正弦位置编码"""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )

        # 正弦余弦交替
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # [max_len, 1, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: [seq_len, batch_size, d_model]
        返回:
            [seq_len, batch_size, d_model]
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class RotaryPositionalEncoding(nn.Module):
    """旋转位置编码 (RoPE) - 简化实现"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model

        # 预计算旋转矩阵
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        position = torch.arange(max_len).float().reshape(-1, 1)
        sinusoid = torch.matmul(position, inv_freq.reshape(1, -1))

        # 正弦和余弦值
        sin = torch.sin(sinusoid)
        cos = torch.cos(sinusoid)

        # 注册为buffer
        self.register_buffer('sin', sin)  # [max_len, d_model/2]
        self.register_buffer('cos', cos)  # [max_len, d_model/2]

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        参数:
            x: [batch_size, seq_len, d_model] 或 [batch_size, n_heads, seq_len, d_k]
        返回:
            旋转后的张量
        """
        seq_len = x.size(-2)

        # 获取旋转矩阵
        sin = self.sin[start_pos:start_pos + seq_len]
        cos = self.cos[start_pos:start_pos + seq_len]

        # 重塑x以应用旋转
        x_rotated = x.clone()
        shape = x_rotated.shape

        # 重塑为[..., seq_len, d_model]，其中d_model应该是偶数
        x_rotated = x_rotated.view(*shape[:-1], -1, 2)  # [..., seq_len, d_model/2, 2]

        # 重塑sin和cos以匹配
        sin = sin.view(*([1] * (x_rotated.dim() - 3)), seq_len, -1, 1)  # [..., seq_len, d_model/2, 1]
        cos = cos.view(*([1] * (x_rotated.dim() - 3)), seq_len, -1, 1)  # [..., seq_len, d_model/2, 1]

        # 应用旋转
        x0 = x_rotated[..., 0]
        x1 = x_rotated[..., 1]

        x_rotated[..., 0] = x0 * cos.squeeze(-1) - x1 * sin.squeeze(-1)
        x_rotated[..., 1] = x0 * sin.squeeze(-1) + x1 * cos.squeeze(-1)

        # 恢复原始形状
        x_rotated = x_rotated.view(shape)

        return x_rotated


class MultiHeadAttention(nn.Module):
    """多头注意力机制 - 简化版本"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, use_rope: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_rope = use_rope

        # 线性变换层
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # RoPE编码（如果使用）
        if use_rope:
            self.rope = RotaryPositionalEncoding(self.d_k)

        # 缩放因子
        self.scale = math.sqrt(self.d_k)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
            query, key, value: [batch_size, seq_len, d_model]
            mask: [batch_size, seq_len, seq_len] 或 [seq_len, seq_len]
        返回:
            [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, _ = query.shape

        # 线性变换并分头
        Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, key.size(1), self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, value.size(1), self.n_heads, self.d_k).transpose(1, 2)

        # 应用RoPE位置编码（只在Q和K上应用）
        if self.use_rope:
            Q = self.rope(Q)
            K = self.rope(K)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # 应用mask
        if mask is not None:
            # 确保mask的形状与scores兼容
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # [batch_size, 1, seq_len, seq_len]
            elif mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]

            # 确保mask是布尔类型
            if mask.dtype != torch.bool:
                mask = mask.bool()

            scores = scores.masked_fill(mask, -1e9)

        # Softmax和Dropout
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        # 注意力加权
        x = torch.matmul(attention, V)

        # 合并多头
        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # 输出线性变换
        return self.w_o(x)


class PositionwiseFeedForward(nn.Module):
    """位置前馈网络"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.activation(self.w_1(x))))


class TransformerEncoderLayer(nn.Module):
    """Transformer编码器层"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 dropout: float = 0.1, use_rope: bool = False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, use_rope)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 自注意力 + 残差连接 + 层归一化
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # 前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))

        return x


class TransformerDecoderLayer(nn.Module):
    """Transformer解码器层"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 dropout: float = 0.1, use_rope: bool = False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, use_rope)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout, use_rope)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 自注意力 + 残差连接 + 层归一化
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # 交叉注意力 + 残差连接 + 层归一化
        cross_output = self.cross_attn(x, memory, memory, memory_mask)
        x = self.norm2(x + self.dropout2(cross_output))

        # 前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))

        return x


class Transformer(nn.Module):
    """完整的Transformer模型"""

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, n_heads: int = 8, d_ff: int = 2048,
                 n_layers: int = 6, dropout: float = 0.1,
                 max_seq_len: int = 100, pos_encoding: str = 'sinusoidal',
                 use_rope: bool = False):
        super().__init__()

        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.use_rope = use_rope

        # 词嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 位置编码
        if pos_encoding == 'sinusoidal':
            self.src_pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
            self.tgt_pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        elif pos_encoding == 'learned':
            self.src_pos_encoding = nn.Embedding(max_seq_len, d_model)
            self.tgt_pos_encoding = nn.Embedding(max_seq_len, d_model)
        else:
            raise ValueError(f"未知的位置编码类型: {pos_encoding}")

        self.pos_encoding_type = pos_encoding

        # 编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, use_rope)
            for _ in range(n_layers)
        ])

        # 解码器层
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, n_heads, d_ff, dropout, use_rope)
            for _ in range(n_layers)
        ])

        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 初始化参数
        self._init_parameters()

    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        """生成因果mask"""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask

    def encode(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """编码器前向传播"""
        # 词嵌入
        src_emb = self.src_embedding(src) * math.sqrt(self.d_model)

        # 位置编码
        if self.pos_encoding_type == 'sinusoidal':
            src_emb = src_emb.transpose(0, 1)  # [seq_len, batch_size, d_model]
            src_emb = self.src_pos_encoding(src_emb)
            src_emb = src_emb.transpose(0, 1)  # [batch_size, seq_len, d_model]
        else:
            positions = torch.arange(0, src.size(1)).unsqueeze(0).to(src.device)
            pos_emb = self.src_pos_encoding(positions)
            src_emb = src_emb + pos_emb

        src_emb = self.dropout(src_emb)

        # 编码器层
        memory = src_emb
        for layer in self.encoder_layers:
            memory = layer(memory, src_mask)

        return memory

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor,
               tgt_mask: Optional[torch.Tensor] = None,
               memory_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """解码器前向传播"""
        # 词嵌入
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)

        # 位置编码
        if self.pos_encoding_type == 'sinusoidal':
            tgt_emb = tgt_emb.transpose(0, 1)  # [seq_len, batch_size, d_model]
            tgt_emb = self.tgt_pos_encoding(tgt_emb)
            tgt_emb = tgt_emb.transpose(0, 1)  # [batch_size, seq_len, d_model]
        else:
            positions = torch.arange(0, tgt.size(1)).unsqueeze(0).to(tgt.device)
            pos_emb = self.tgt_pos_encoding(positions)
            tgt_emb = tgt_emb + pos_emb

        tgt_emb = self.dropout(tgt_emb)

        # 解码器层
        output = tgt_emb
        for layer in self.decoder_layers:
            output = layer(output, memory, tgt_mask, memory_mask)

        # 输出层
        output = self.fc_out(output)

        return output

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
            src: [batch_size, src_seq_len]
            tgt: [batch_size, tgt_seq_len]
        返回:
            [batch_size, tgt_seq_len, tgt_vocab_size]
        """
        # 生成mask
        if src_mask is None:
            # 创建padding mask
            src_mask = (src == 0).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, src_seq_len]

        if tgt_mask is None:
            # 填充mask
            tgt_padding_mask = (tgt == 0).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, tgt_seq_len]
            # 因果mask
            tgt_seq_len = tgt.size(1)
            tgt_subsequent_mask = self.generate_square_subsequent_mask(tgt_seq_len).to(
                tgt.device)  # [tgt_seq_len, tgt_seq_len]
            # 合并mask（填充或因果）
            tgt_mask = tgt_padding_mask | tgt_subsequent_mask.unsqueeze(0).unsqueeze(0)

        # 编码
        memory = self.encode(src, src_mask)

        # 解码
        output = self.decode(tgt, memory, tgt_mask)

        return output


class NewPositionalEncoding(nn.Module):
    """自定义位置编码（实验指南中的示例）"""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()

        # 实现基于正弦余弦的改进编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-torch.log(torch.tensor(10000.0)) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播逻辑：将位置编码注入输入嵌入"""
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


def create_transformer(config: dict) -> Transformer:
    """根据配置创建Transformer模型"""
    return Transformer(
        src_vocab_size=config.get('src_vocab_size', 10000),
        tgt_vocab_size=config.get('tgt_vocab_size', 10000),
        d_model=config.get('d_model', 512),
        n_heads=config.get('n_heads', 8),
        d_ff=config.get('d_ff', 2048),
        n_layers=config.get('n_layers', 6),
        dropout=config.get('dropout', 0.1),
        max_seq_len=config.get('max_seq_len', 100),
        pos_encoding=config.get('pos_encoding', 'sinusoidal'),
        use_rope=config.get('use_rope', False)
    )


if __name__ == "__main__":
    # 测试模型
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 12
    vocab_size = 1000

    # 创建模型
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_layers=2
    )

    # 测试数据
    src = torch.randint(0, vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_seq_len))

    # 前向传播
    output = model(src, tgt)

    print(f"模型输出形状: {output.shape}")
    print(f"预期形状: [{batch_size}, {tgt_seq_len}, {vocab_size}]")

    # 测试RoPE版本
    model_rope = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_layers=2,
        use_rope=True
    )

    output_rope = model_rope(src, tgt)
    print(f"RoPE模型输出形状: {output_rope.shape}")