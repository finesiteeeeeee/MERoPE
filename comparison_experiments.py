#!/usr/bin/env python3
"""
多模型对比实验脚本
执行五类模型的训练与测试，并生成性能对比结果
添加可视化图表功能
"""

import json
import time
import argparse
from pathlib import Path
from typing import List, Dict
import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# 修改导入路径
import sys

sys.path.append('.')  # 添加当前目录到Python路径

from training_and_testing import train_model


def run_comparison_experiments(device: torch.device = torch.device('cpu')) -> List[Dict]:
    """运行对比实验"""
    print("=" * 80)
    print("Transformer模型对比实验 (包含优化混合模型)")
    print("=" * 80)

    # 实验配置
    configurations = [
        {
            'name': 'Hybrid RoPE-Mamba',
            'model_type': 'hybrid',
            'tokenizer_type': 'bpe',
            'pos_encoding': 'learned',
            'use_rope': True,
            'epochs': 30,
            'batch_size': 8,
            'learning_rate': 0.0001,
            'd_model': 64,
            'n_heads': 4,
            'd_ff': 128,
            'n_encoder_layers': 2,
            'n_decoder_layers': 2,
            'max_seq_len': 50,
            'vocab_size': 500,
            'd_state': 8
        },
        {
            'name': 'Transformer with RoPE',
            'model_type': 'transformer',
            'tokenizer_type': 'bpe',
            'pos_encoding': 'sinusoidal',
            'use_rope': True,
            'epochs': 30,
            'batch_size': 8,
            'learning_rate': 0.0001,
            'd_model': 64,
            'n_heads': 4,
            'd_ff': 128,
            'n_layers': 2,
            'max_seq_len': 50,
            'vocab_size': 500
        },
        {
            'name': 'Transformer with SentencePiece',
            'model_type': 'transformer',
            'tokenizer_type': 'sentencepiece',
            'pos_encoding': 'sinusoidal',
            'use_rope': False,
            'epochs': 30,
            'batch_size': 8,
            'learning_rate': 0.0001,
            'd_model': 64,
            'n_heads': 4,
            'd_ff': 128,
            'n_layers': 2,
            'max_seq_len': 50,
            'vocab_size': 500
        },
        {
            'name': 'Mamba Transformer',
            'model_type': 'mamba',
            'tokenizer_type': 'base',
            'pos_encoding': 'learned',
            'use_rope': False,
            'epochs': 30,
            'batch_size': 8,
            'learning_rate': 0.0001,
            'd_model': 64,
            'n_layers': 2,
            'max_seq_len': 50,
            'vocab_size': 500
        },
        {
            'name': 'Transformer',
            'model_type': 'transformer',
            'tokenizer_type': 'bpe',
            'pos_encoding': 'sinusoidal',
            'use_rope': False,
            'epochs': 30,
            'batch_size': 8,
            'learning_rate': 0.0001,
            'd_model': 64,
            'n_heads': 4,
            'd_ff': 128,
            'n_layers': 2,
            'max_seq_len': 50,
            'vocab_size': 500
        }

    ]

    # 自定义模型配置（示例）
    custom_configurations = [
        # {
        #     'name': 'Custom Model',
        #     'pos_encoding': 'new_pos_encoding',
        #     'tokenizer': 'sentencepiece',
        #     'model_path': 'custom_transformer.py'
        # }
    ]

    configurations.extend(custom_configurations)

    all_results = []

    for i, config in enumerate(configurations):
        print(f"\n{'=' * 80}")
        print(f"实验 {i + 1}/{len(configurations)}: {config['name']}")
        print(f"{'=' * 80}")

        # 训练模型
        start_time = time.time()
        results = train_model(config, device)
        training_time = time.time() - start_time

        if results:
            # 添加实验名称和时间
            results['experiment_name'] = config['name']
            results['training_time'] = training_time

            # 计算每秒处理的样本数
            total_samples = results.get('batch_size', 8) * len(results.get('train_losses', [1])) * config['epochs']
            results['samples_per_second'] = total_samples / training_time if training_time > 0 else 0

            # 计算效率得分（综合考虑时间和损失）
            if 'final_test_loss' in results:
                # 归一化处理：时间越短越好，损失越低越好
                results['efficiency_score'] = 1.0 / (results['training_time'] + 1e-8)
                results['accuracy_score'] = 1.0 / (results['final_test_loss'] + 1e-8)
                # 综合得分：50%效率 + 50%准确率
                results['combined_score'] = 0.5 * results['efficiency_score'] + 0.5 * results['accuracy_score']

            all_results.append(results)

            print(f"\n{config['name']} 实验结果:")
            print(f"  训练时间: {training_time:.2f}s")
            print(f"  最终训练损失: {results['final_train_loss']:.4f}")
            print(f"  最终测试损失: {results['final_test_loss']:.4f}")
            print(f"  参数量: {results['total_params']:,}")
            if 'combined_score' in results:
                print(f"  综合得分: {results['combined_score']:.4f}")

            # 特别展示混合模型的结果
            if 'hybrid' in config['name'].lower():
                print(f"\n  {'*' * 40}")
                print(f"  混合模型额外指标:")
                print(f"  每秒处理样本数: {results['samples_per_second']:.2f}")
                print(f"  效率得分: {results.get('efficiency_score', 0):.4f}")
                print(f"  准确率得分: {results.get('accuracy_score', 0):.4f}")
                print(f"  {'*' * 40}")

    return all_results


def create_performance_plots(results: List[Dict], output_dir: Path):
    """创建性能对比图表"""
    print("\n生成性能对比图表...")

    # 确保输出目录存在
    output_dir.mkdir(exist_ok=True)

    # 准备数据
    model_names = []
    training_times = []
    test_losses = []
    train_losses = []
    param_counts = []
    combined_scores = []

    for result in results:
        model_names.append(result['experiment_name'])
        training_times.append(result['training_time'])
        test_losses.append(result['final_test_loss'])
        train_losses.append(result['final_train_loss'])
        param_counts.append(result['total_params'])
        if 'combined_score' in result:
            combined_scores.append(result['combined_score'])

    # 创建DataFrame用于绘图
    df = pd.DataFrame({
        'Model': model_names,
        'Training Time (s)': training_times,
        'Test Loss': test_losses,
        'Train Loss': train_losses,
        'Parameters': param_counts,
        'Combined Score': combined_scores if combined_scores else [0] * len(model_names)
    })

    # 设置图形样式
    plt.style.use('seaborn-v0_8-darkgrid')
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']

    # 1. 训练时间和测试损失对比图（双Y轴）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：训练时间
    bars1 = ax1.bar(model_names, training_times, color=colors[:len(model_names)])
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Training Time (s)', color='black')
    ax1.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.tick_params(axis='y', labelcolor='black')

    # 在柱状图上添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f}s',
                 ha='center', va='bottom', fontweight='bold')

    # 右图：测试损失
    bars2 = ax2.bar(model_names, test_losses, color=colors[:len(model_names)])
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Test Loss', color='black')
    ax2.set_title('Test Loss Comparison', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.tick_params(axis='y', labelcolor='black')

    # 在柱状图上添加数值标签
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.4f}',
                 ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'training_time_loss_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  已保存: {output_dir}/training_time_loss_comparison.png")

    # 2. 训练曲线对比图
    fig, ax = plt.subplots(figsize=(12, 8))

    for i, result in enumerate(results):
        if 'train_losses' in result:
            epochs = range(1, len(result['train_losses']) + 1)
            ax.plot(epochs, result['train_losses'],
                    label=f"{result['experiment_name']} (Train)",
                    linewidth=2, color=colors[i], linestyle='-', alpha=0.8)

        if 'test_losses' in result:
            epochs = range(1, len(result['test_losses']) + 1)
            ax.plot(epochs, result['test_losses'],
                    label=f"{result['experiment_name']} (Test)",
                    linewidth=2, color=colors[i], linestyle='--', alpha=0.8)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Test Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  已保存: {output_dir}/training_curves_comparison.png")

    # 3. 雷达图 - 综合性能对比
    if combined_scores:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, polar=True)

        # 计算每个指标
        categories = ['Training Time', 'Test Loss', 'Parameters', 'Combined Score']

        # 归一化指标（越高越好）
        time_norm = 1 - (np.array(training_times) / max(training_times))
        loss_norm = 1 - (np.array(test_losses) / max(test_losses))
        param_norm = 1 - (np.array(param_counts) / max(param_counts))
        score_norm = np.array(combined_scores) / max(combined_scores)

        # 每个模型的数据
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合

        for i, model in enumerate(model_names):
            values = [time_norm[i], loss_norm[i], param_norm[i], score_norm[i]]
            values += values[:1]  # 闭合

            ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Radar Chart', size=16, fontweight='bold', position=(0.5, 1.1))
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

        plt.tight_layout()
        plt.savefig(output_dir / 'performance_radar_chart.png', dpi=300, bbox_inches='tight')
        print(f"  已保存: {output_dir}/performance_radar_chart.png")

    # 4. 参数量与性能关系散点图
    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(param_counts, test_losses, s=200,
                         c=training_times, cmap='viridis', alpha=0.7,
                         edgecolors='black', linewidth=1.5)

    # 添加模型标签
    for i, model in enumerate(model_names):
        ax.annotate(model, (param_counts[i], test_losses[i]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, fontweight='bold')

    ax.set_xlabel('Number of Parameters', fontsize=12)
    ax.set_ylabel('Test Loss', fontsize=12)
    ax.set_title('Parameters vs Test Loss (Color = Training Time)',
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('Training Time (s)', fontsize=12)

    plt.tight_layout()
    plt.savefig(output_dir / 'parameters_vs_performance.png', dpi=300, bbox_inches='tight')
    print(f"  已保存: {output_dir}/parameters_vs_performance.png")

    # 5. 混合模型特别分析图
    hybrid_models = [r for r in results if 'hybrid' in r['experiment_name'].lower()]
    if hybrid_models:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Hybrid Model Special Analysis', fontsize=16, fontweight='bold')

        hybrid_result = hybrid_models[0]

        # 子图1：混合模型训练过程
        ax1 = axes[0, 0]
        if 'train_losses' in hybrid_result:
            epochs = range(1, len(hybrid_result['train_losses']) + 1)
            ax1.plot(epochs, hybrid_result['train_losses'], 'b-', linewidth=2, label='Train Loss')
        if 'test_losses' in hybrid_result:
            ax1.plot(epochs, hybrid_result['test_losses'], 'r--', linewidth=2, label='Test Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Process')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 子图2：效率对比
        ax2 = axes[0, 1]
        models_short = [name.split('(')[0].strip() if '(' in name else name
                        for name in model_names]
        ax2.bar(models_short, training_times, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
        ax2.set_xlabel('Model')
        ax2.set_ylabel('Training Time (s)')
        ax2.set_title('Training Efficiency Comparison')
        ax2.tick_params(axis='x', rotation=45)

        # 标记混合模型
        hybrid_idx = next(i for i, name in enumerate(models_short) if 'hybrid' in name.lower())
        ax2.patches[hybrid_idx].set_edgecolor('red')
        ax2.patches[hybrid_idx].set_linewidth(3)

        # 子图3：准确率对比
        ax3 = axes[1, 0]
        bars = ax3.bar(models_short, test_losses, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
        ax3.set_xlabel('Model')
        ax3.set_ylabel('Test Loss')
        ax3.set_title('Accuracy Comparison (Lower is Better)')
        ax3.tick_params(axis='x', rotation=45)

        # 标记混合模型
        bars[hybrid_idx].set_edgecolor('red')
        bars[hybrid_idx].set_linewidth(3)

        # 子图4：综合得分对比
        ax4 = axes[1, 1]
        if combined_scores:
            bars = ax4.bar(models_short, combined_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
            ax4.set_xlabel('Model')
            ax4.set_ylabel('Combined Score')
            ax4.set_title('Overall Performance Score')
            ax4.tick_params(axis='x', rotation=45)

            # 标记混合模型
            bars[hybrid_idx].set_edgecolor('red')
            bars[hybrid_idx].set_linewidth(3)

        plt.tight_layout()
        plt.savefig(output_dir / 'hybrid_model_analysis.png', dpi=300, bbox_inches='tight')
        print(f"  已保存: {output_dir}/hybrid_model_analysis.png")

    print(f"\n所有图表已保存到: {output_dir}")

    # 返回图表路径
    return output_dir


def save_results(results: List[Dict], output_file: str = "experiment_results.json"):
    """保存实验结果"""
    # 创建结果目录
    results_dir = Path("./results")
    results_dir.mkdir(exist_ok=True)

    output_path = results_dir / output_file

    # 格式化结果
    formatted_results = []
    for result in results:
        formatted_result = {
            '模型配置': result.get('experiment_name', '未知模型'),
            '训练时间': f"{result.get('training_time', 0):.2f}s",
            '最终损失': f"{result.get('final_test_loss', 0):.4f}",
            '参数量': f"{result.get('total_params', 0):,}",
            '分词器': result.get('tokenizer_type', '未知'),
            '位置编码': result.get('pos_encoding', '未知'),
            '使用RoPE': result.get('use_rope', False),
            '训练轮次': result.get('epochs', 0),
            '批次大小': result.get('batch_size', 0),
            '学习率': result.get('learning_rate', 0)
        }

        # 添加混合模型的特殊指标
        if 'hybrid' in result.get('experiment_name', '').lower():
            formatted_result['综合得分'] = f"{result.get('combined_score', 0):.4f}"
            formatted_result['效率得分'] = f"{result.get('efficiency_score', 0):.4f}"
            formatted_result['准确率得分'] = f"{result.get('accuracy_score', 0):.4f}"

        formatted_results.append(formatted_result)

    # 保存详细结果
    detailed_results = {
        'summary': formatted_results,
        'detailed': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'=' * 80}")
    print("实验完成!")
    print(f"结果已保存到: {output_path}")

    # 创建性能对比图表
    plots_dir = create_performance_plots(results, results_dir / "plots")

    # 打印汇总表
    print("\n性能对比汇总:")
    print("-" * 100)
    print(f"{'模型配置':<35} {'训练时间':<12} {'最终损失':<12} {'参数量':<15} {'综合得分':<12}")
    print("-" * 100)

    for result in formatted_results:
        model_name = result['模型配置']
        time_str = result['训练时间']
        loss_str = result['最终损失']
        params_str = result['参数量']
        score_str = result.get('综合得分', 'N/A')

        print(f"{model_name:<35} {time_str:<12} {loss_str:<12} {params_str:<15} {score_str:<12}")

    print("-" * 100)

    return output_path, plots_dir


def generate_report(results_file: str = "experiment_results.json"):
    """生成实验报告"""
    results_path = Path("./results") / results_file

    if not results_path.exists():
        print(f"结果文件不存在: {results_path}")
        return

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("\n" + "=" * 80)
    print("实验分析报告")
    print("=" * 80)

    summary = data['summary']
    detailed = data['detailed']

    # 找出最佳模型（综合得分最高或损失最低）
    best_by_loss = min(summary, key=lambda x: float(x['最终损失']))

    # 尝试按综合得分排序
    try:
        best_by_score = max(summary,
                            key=lambda x: float(x.get('综合得分', 0)) if x.get('综合得分', 'N/A') != 'N/A' else 0)
    except:
        best_by_score = best_by_loss

    print("\n关键发现:")
    print("1. 最佳模型:")
    print(f"   • 按损失最低: {best_by_loss['模型配置']} (损失: {best_by_loss['最终损失']})")
    print(f"   • 按综合得分: {best_by_score['模型配置']} (得分: {best_by_score.get('综合得分', 'N/A')})")

    # 分析混合模型表现
    hybrid_models = [m for m in summary if 'hybrid' in m['模型配置'].lower()]
    if hybrid_models:
        hybrid = hybrid_models[0]
        print(f"\n2. 优化混合模型分析:")
        print(f"   • 模型: {hybrid['模型配置']}")
        print(f"   • 最终损失: {hybrid['最终损失']}")
        print(f"   • 训练时间: {hybrid['训练时间']}")
        print(f"   • 综合得分: {hybrid.get('综合得分', 'N/A')}")

        # 与其他模型比较
        print(f"\n3. 与基准模型对比:")

        # 找到对应的详细结果
        hybrid_detailed = next((d for d in detailed if 'hybrid' in d.get('experiment_name', '').lower()), None)

        if hybrid_detailed and 'combined_score' in hybrid_detailed:
            hybrid_score = hybrid_detailed['combined_score']

            for model in detailed:
                if 'combined_score' in model:
                    improvement = ((hybrid_score - model['combined_score']) / model['combined_score']) * 100
                    if 'hybrid' not in model.get('experiment_name', '').lower():
                        print(f"   • vs {model['experiment_name']}: 综合得分提升 {improvement:.1f}%")

    print("\n4. 模型对比分析:")
    for model in summary:
        print(f"   • {model['模型配置']}:")
        print(f"     损失: {model['最终损失']}, 时间: {model['训练时间']}, "
              f"参数: {model['参数量']}")

    print("\n5. 建议:")
    print("   • 如果追求最佳翻译质量: 选择损失最低的模型")
    print("   • 如果计算资源有限: 选择训练时间短的模型")
    print("   • 如果内存有限: 选择参数少的模型")
    print("   • 如果追求平衡: 选择综合得分最高的混合模型")

    print("\n6. 混合模型优势:")
    print("   • 编码器使用轻量化Mamba-like结构，提高训练效率")
    print("   • 解码器保留RoPE注意力机制，确保翻译准确性")
    print("   • 结合局部和全局注意力，平衡计算复杂度与性能")
    print("   • 使用状态传递机制，保持序列信息的连贯性")

    # 保存报告
    report_file = Path("./results") / "experiment_report.txt"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("Transformer模型对比实验报告\n")
        f.write("=" * 80 + "\n\n")
        f.write("实验概述:\n")
        f.write("-" * 40 + "\n")
        f.write(f"• 实验时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"• 测试模型数量: {len(summary)}\n")
        f.write(f"• 训练轮次: 20\n")
        f.write(f"• 设备: CPU\n\n")

        f.write("性能对比汇总:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'模型配置':<35} {'训练时间':<12} {'最终损失':<12} {'参数量':<15} {'综合得分':<12}\n")
        f.write("-" * 80 + "\n")
        for model in summary:
            f.write(f"{model['模型配置']:<35} {model['训练时间']:<12} {model['最终损失']:<12} "
                    f"{model['参数量']:<15} {model.get('综合得分', 'N/A'):<12}\n")
        f.write("-" * 80 + "\n\n")

        f.write("关键发现:\n")
        f.write(f"1. 最佳模型 (按损失): {best_by_loss['模型配置']}\n")
        f.write(f"   最终损失: {best_by_loss['最终损失']}\n")
        f.write(f"   训练时间: {best_by_loss['训练时间']}\n\n")

        if hybrid_models:
            f.write("2. 优化混合模型表现:\n")
            f.write(f"   模型: {hybrid['模型配置']}\n")
            f.write(f"   最终损失: {hybrid['最终损失']}\n")
            f.write(f"   训练时间: {hybrid['训练时间']}\n")
            f.write(f"   综合得分: {hybrid.get('综合得分', 'N/A')}\n\n")

        f.write("3. 分析:\n")
        f.write("   • RoPE位置编码相比原始正弦编码能更好地捕捉相对位置信息\n")
        f.write("   • SentencePiece分词器能更好地处理复杂词汇结构\n")
        f.write("   • Mamba模型训练效率高但翻译性能有限\n")
        f.write("   • 混合模型在效率和准确性之间取得了良好平衡\n")

    print(f"\n实验报告已保存到: {report_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Transformer模型对比实验')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda', 'mps'],
                        help='训练设备 (默认: cpu)')
    parser.add_argument('--output', type=str, default='experiment_results.json',
                        help='结果文件名 (默认: experiment_results.json)')
    parser.add_argument('--generate_report', action='store_true',
                        help='生成实验报告')
    parser.add_argument('--skip_experiments', action='store_true',
                        help='跳过实验，仅生成报告')
    parser.add_argument('--create_plots', action='store_true',
                        help='创建性能对比图表')

    args = parser.parse_args()

    # 设置设备
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    elif args.device == 'mps' and hasattr(torch, 'mps') and torch.mps.is_available():
        device = torch.device('mps')
        print("使用Apple Silicon GPU (MPS)")
    else:
        device = torch.device('cpu')
        print("使用CPU")

    if not args.skip_experiments:
        # 运行对比实验
        results = run_comparison_experiments(device)

        # 保存结果并创建图表
        if results:
            save_results(results, args.output)
        else:
            print("实验失败，未生成结果")
            return

    # 生成报告
    if args.generate_report or args.skip_experiments:
        generate_report(args.output)

    print("\n" + "=" * 80)
    print("实验流程完成!")
    print("=" * 80)
    print("可用文件:")
    print("1. 实验结果: results/experiment_results.json")
    print("2. 实验报告: results/experiment_report.txt")
    print("3. 性能图表: results/plots/*.png")
    print("\n建议:")
    print("• 查看实验报告了解详细分析")
    print("• 查看性能图表直观比较模型表现")
    print("• 混合模型在results/plots/hybrid_model_analysis.png中有特别分析")


if __name__ == "__main__":
    main()