#!/usr/bin/env python3
"""
混合模型：结合Mamba效率与RoPE准确性的优化模型
在编码器使用轻量化的Mamba-like结构，解码器使用RoPE注意力
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from transformer_model import RotaryPositionalEncoding, MultiHeadAttention


# class EfficientEncoderBlock(nn.Module):
#     """高效编码器块：结合卷积和轻量注意力"""
#
#     def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
#                  expand: int = 2, dropout: float = 0.1):
#         super().__init__()
#
#         self.d_model = d_model
#         self.d_state = d_state
#         self.d_conv = d_conv
#         self.d_inner = int(expand * d_model)
#
#         # 轻量化的卷积层（类似Mamba的卷积）
#         self.conv1d = nn.Conv1d(
#             in_channels=d_model,
#             out_channels=self.d_inner,
#             kernel_size=d_conv,
#             padding=d_conv - 1,
#             groups=1,  # 不使用分组卷积以保持性能
#             bias=True
#         )
#
#         # 简化的门控机制
#         self.gate_proj = nn.Linear(self.d_inner, self.d_inner)
#
#         # 状态传递相关的投影层
#         self.state_proj = nn.Linear(d_state, self.d_inner)
#         self.state_norm = nn.LayerNorm(self.d_inner)
#
#         # 局部注意力（仅关注附近位置）
#         self.local_attn = nn.MultiheadAttention(
#             embed_dim=self.d_inner,
#             num_heads=2,  # 少量头数以提高效率
#             dropout=dropout,
#             batch_first=True
#         )
#
#         # 输出投影
#         self.out_proj = nn.Linear(self.d_inner, d_model)
#
#         # 层归一化和Dropout
#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout = nn.Dropout(dropout)
#
#         # 激活函数
#         self.activation = nn.GELU()
#
#         # 初始化状态缓冲区
#         self.register_buffer('state_buffer', None)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         参数:
#             x: [batch_size, seq_len, d_model]
#         返回:
#             [batch_size, seq_len, d_model]
#         """
#         batch_size, seq_len, _ = x.shape
#         residual = x
#
#         # 卷积处理
#         x_conv = x.transpose(1, 2)  # [batch, d_model, seq_len]
#         x_conv = self.conv1d(x_conv)[:, :, :seq_len]  # 因果卷积
#         x_conv = x_conv.transpose(1, 2)  # [batch, seq_len, d_inner]
#
#         # 门控机制
#         gate = torch.sigmoid(self.gate_proj(x_conv))
#         x_gated = x_conv * gate
#
#         # 状态传递（简化版）
#         if self.state_buffer is None:
#             # 初始化状态
#             state = torch.zeros(batch_size, self.d_state, device=x.device)
#         else:
#             # 使用之前的状态
#             state = self.state_buffer
#
#         # 投影状态到内部维度
#         state_proj = self.state_proj(state).unsqueeze(1)  # [batch_size, 1, d_inner]
#         state_proj = state_proj.expand(-1, seq_len, -1)  # 扩展到序列长度 [batch_size, seq_len, d_inner]
#
#         # 局部注意力（仅关注附近的token）
#         # 创建局部注意力掩码
#         local_mask = torch.ones(seq_len, seq_len, device=x.device)
#         for i in range(seq_len):
#             start = max(0, i - 3)  # 关注附近3个token
#             end = min(seq_len, i + 3 + 1)
#             local_mask[i, start:end] = 0
#
#         # 将1变为True（表示需要被mask），0变为False
#         local_mask = local_mask.bool()
#
#         # 应用局部注意力
#         x_attn, _ = self.local_attn(x_gated, x_gated, x_gated, attn_mask=local_mask)
#
#         # 合并卷积、状态和注意力
#         x_combined = x_gated + state_proj + x_attn
#         x_combined = self.activation(x_combined)
#         x_combined = self.state_norm(x_combined)
#
#         # 输出投影
#         x_out = self.out_proj(x_combined)
#
#         # 残差连接 + 层归一化
#         x_out = self.norm1(residual + self.dropout(x_out))
#
#         # 简单的前馈网络
#         residual2 = x_out
#         x_ff = nn.Sequential(
#             nn.Linear(self.d_model, self.d_model * 2),
#             self.activation,
#             self.dropout,
#             nn.Linear(self.d_model * 2, self.d_model)
#         )(x_out)
#         x_out = self.norm2(residual2 + self.dropout(x_ff))
#
#         # 更新状态（简化版：使用最后一个隐藏状态）
#         # 注意：在实际情况中，我们需要更复杂的状态更新机制
#         last_hidden = x_gated[:, -1, :]  # [batch_size, d_inner]
#         state_update = torch.mean(last_hidden, dim=-1, keepdim=True)  # 简化的状态更新
#         if state.dim() == 2 and state.shape[1] == self.d_state:
#             # 保持状态维度
#             state = torch.cat([state[:, 1:], state_update.unsqueeze(1)], dim=1)
#         else:
#             # 初始化状态
#             state = torch.zeros(batch_size, self.d_state, device=x.device)
#
#         # 保存状态到缓冲区
#         self.state_buffer = state
#
#         return x_out

class EfficientEncoderBlock(nn.Module):
    """高效编码器块：结合卷积和轻量注意力（完全简化版）"""

    def __init__(self, d_model: int, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)

        # 轻量化的卷积层
        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=1,
            bias=True
        )

        # 门控机制
        self.gate_proj = nn.Linear(self.d_inner, self.d_inner)

        # 局部注意力
        self.local_attn = nn.MultiheadAttention(
            embed_dim=self.d_inner,
            num_heads=2,
            dropout=dropout,
            batch_first=True
        )

        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, d_model)

        # 层归一化和Dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # 激活函数
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: [batch_size, seq_len, d_model]
        返回:
            [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape
        residual = x

        # 卷积处理
        x_conv = x.transpose(1, 2)  # [batch, d_model, seq_len]
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]  # 因果卷积
        x_conv = x_conv.transpose(1, 2)  # [batch, seq_len, d_inner]

        # 门控机制
        gate = torch.sigmoid(self.gate_proj(x_conv))
        x_gated = x_conv * gate

        # 创建局部注意力掩码 - 只关注当前位置及之前的token（因果性）
        attn_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device),
            diagonal=1
        ).bool()

        # 应用局部注意力
        x_attn, _ = self.local_attn(x_gated, x_gated, x_gated, attn_mask=attn_mask)

        # 合并卷积和注意力
        x_combined = x_gated + x_attn
        x_combined = self.activation(x_combined)

        # 输出投影
        x_out = self.out_proj(x_combined)

        # 残差连接 + 层归一化
        x_out = self.norm1(residual + self.dropout(x_out))

        # 简单的前馈网络
        residual2 = x_out
        x_ff = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            self.activation,
            self.dropout,
            nn.Linear(self.d_model * 2, self.d_model)
        )(x_out)
        x_out = self.norm2(residual2 + self.dropout(x_ff))

        return x_out


class HybridDecoderLayer(nn.Module):
    """混合解码器层：结合局部注意力和RoPE注意力"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 dropout: float = 0.1, use_rope: bool = True,
                 local_window: int = 16):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.local_window = local_window

        # 局部自注意力（使用你自己的MultiHeadAttention类）
        self.local_self_attn = MultiHeadAttention(
            d_model, n_heads // 2, dropout, use_rope=False  # 局部注意力不使用RoPE
        )

        # RoPE自注意力（用于全局依赖）
        self.global_self_attn = MultiHeadAttention(
            d_model, n_heads // 2, dropout, use_rope=use_rope
        )

        # RoPE交叉注意力
        self.cross_attn = MultiHeadAttention(
            d_model, n_heads, dropout, use_rope=use_rope
        )

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)

    def create_local_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """创建局部注意力mask"""
        # 创建一个下三角矩阵加上局部窗口
        mask = torch.zeros(seq_len, seq_len, device=device)

        for i in range(seq_len):
            # 只能看到当前位置及之前的token（因果性）
            mask[i, i + 1:] = 1  # 1表示需要被mask（变为负无穷）
            # 但也可以看到局部窗口内的未来token（如果允许的话）
            # 取消下面这行注释，如果允许局部窗口的未来token
            # end = min(seq_len, i + self.local_window + 1)
            # mask[i, i+1:end] = 0  # 0表示不需要mask

        return mask.bool()

    def forward(self, x: torch.Tensor, memory: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # 残差连接1：局部自注意力
        residual = x
        x_norm = self.norm1(x)

        # 创建局部注意力mask
        local_mask = self.create_local_mask(seq_len, x.device)

        # 使用你自己的MultiHeadAttention类
        local_attn = self.local_self_attn(x_norm, x_norm, x_norm, local_mask)
        x = residual + self.dropout1(local_attn)

        # 残差连接2：全局RoPE自注意力
        residual = x
        x_norm = self.norm2(x)

        # 为全局自注意力创建因果mask
        if tgt_mask is None:
            # 生成下三角因果mask
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device),
                diagonal=1
            ).bool()
            tgt_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # 变为4D

        global_attn = self.global_self_attn(x_norm, x_norm, x_norm, tgt_mask)
        x = residual + self.dropout2(global_attn)

        # 残差连接3：RoPE交叉注意力
        residual = x
        x_norm = self.norm3(x)
        cross_attn = self.cross_attn(x_norm, memory, memory, memory_mask)
        x = residual + self.dropout3(cross_attn)

        # 残差连接4：前馈网络
        residual = x
        x_norm = self.norm4(x)
        ff_out = self.ffn(x_norm)
        x = residual + self.dropout4(ff_out)

        return x


class HybridRoPEMamba(nn.Module):
    """混合RoPE-Mamba模型：结合效率和准确性"""

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, n_heads: int = 8, d_ff: int = 2048,
                 n_encoder_layers: int = 3, n_decoder_layers: int = 3,
                 dropout: float = 0.1, max_seq_len: int = 100,
                 use_rope: bool = True, d_state: int = 16):
        super().__init__()

        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size

        # 词嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 位置编码（可学习的，更高效）
        self.src_pos_encoding = nn.Embedding(max_seq_len, d_model)
        self.tgt_pos_encoding = nn.Embedding(max_seq_len, d_model)

        # 编码器：使用高效的混合块
        # self.encoder_layers = nn.ModuleList([
        #             EfficientEncoderBlock(d_model, d_state, dropout=dropout)
        #             for _ in range(n_encoder_layers)
        #         ])

        # 编码器：使用高效的混合块
        self.encoder_layers = nn.ModuleList([
            EfficientEncoderBlock(d_model, dropout=dropout)  # 移除d_state参数
            for _ in range(n_encoder_layers)
        ])

        # 编码器输出投影
        self.encoder_proj = nn.Linear(d_model, d_model)

        # 解码器：使用混合解码器层（包含RoPE）
        self.decoder_layers = nn.ModuleList([
            HybridDecoderLayer(d_model, n_heads, d_ff, dropout, use_rope)
            for _ in range(n_decoder_layers)
        ])

        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 层归一化
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)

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
        memory = src_emb
        for layer in self.encoder_layers:
            memory = layer(memory)

        memory = self.encoder_norm(memory)
        memory = self.encoder_proj(memory)

        return memory

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor,
               tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """解码器前向传播"""
        # 词嵌入
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)

        # 位置编码
        positions = torch.arange(0, tgt.size(1)).unsqueeze(0).to(tgt.device)
        pos_emb = self.tgt_pos_encoding(positions)
        tgt_emb = tgt_emb + pos_emb

        tgt_emb = self.dropout(tgt_emb)

        # 生成因果mask
        if tgt_mask is None:
            seq_len = tgt.size(1)
            tgt_mask = self.generate_square_subsequent_mask(seq_len).to(tgt.device)
            tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)

        # 解码器层
        output = tgt_emb
        for layer in self.decoder_layers:
            output = layer(output, memory, tgt_mask)

        output = self.decoder_norm(output)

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

    def generate(self, src: torch.Tensor, max_len: int = 50,
                 sos_token: int = 1, eos_token: int = 2) -> torch.Tensor:
        """生成翻译"""
        batch_size = src.size(0)
        device = src.device

        # 编码源序列
        memory = self.encode(src)

        # 初始化目标序列
        tgt = torch.full((batch_size, 1), sos_token, dtype=torch.long, device=device)

        # 自回归生成
        for _ in range(max_len - 1):
            # 解码
            output = self.decode(tgt, memory)

            # 获取最后一个token的预测
            next_token = output[:, -1:, :].argmax(dim=-1)

            # 添加到序列
            tgt = torch.cat([tgt, next_token], dim=1)

            # 检查是否生成结束标记
            if (next_token == eos_token).all():
                break

        return tgt


def create_hybrid_model(config: dict) -> HybridRoPEMamba:
    """根据配置创建混合模型"""
    return HybridRoPEMamba(
        src_vocab_size=config.get('src_vocab_size', 10000),
        tgt_vocab_size=config.get('tgt_vocab_size', 10000),
        d_model=config.get('d_model', 64),
        n_heads=config.get('n_heads', 4),
        d_ff=config.get('d_ff', 128),
        n_encoder_layers=config.get('n_encoder_layers', 2),
        n_decoder_layers=config.get('n_decoder_layers', 2),
        dropout=config.get('dropout', 0.1),
        max_seq_len=config.get('max_seq_len', 100),
        use_rope=config.get('use_rope', True),
        d_state=config.get('d_state', 8)
    )


if __name__ == "__main__":
    # 测试混合模型
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 12
    vocab_size = 1000

    # 创建模型
    model = HybridRoPEMamba(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_encoder_layers=2,
        n_decoder_layers=2
    )

    # 测试数据
    src = torch.randint(0, vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_seq_len))

    # 前向传播
    output = model(src, tgt)

    print(f"混合模型输出形状: {output.shape}")
    print(f"预期形状: [{batch_size}, {tgt_seq_len}, {vocab_size}]")

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 测试生成
    generated = model.generate(src, max_len=15, sos_token=1, eos_token=2)
    print(f"生成序列形状: {generated.shape}")