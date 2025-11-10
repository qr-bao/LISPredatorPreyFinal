"""
TensorBoard日志分析工具
分析已完成的训练结果
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def load_tensorboard_logs(log_dir: Path):
    """加载TensorBoard日志"""
    
    ea = event_accumulator.EventAccumulator(str(log_dir))
    ea.Reload()
    
    # 获取所有标量数据
    tags = ea.Tags()['scalars']
    
    data = {}
    for tag in tags:
        events = ea.Scalars(tag)
        data[tag] = pd.DataFrame([
            {'step': e.step, 'value': e.value, 'wall_time': e.wall_time}
            for e in events
        ])
    
    return data


def plot_training_curves(data: dict, save_path: Path = None):
    """绘制训练曲线"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('训练分析', fontsize=16)
    
    # 1. Episode Reward
    if 'rollout/ep_rew_mean' in data:
        df = data['rollout/ep_rew_mean']
        axes[0, 0].plot(df['step'], df['value'], alpha=0.6, label='Raw')
        
        # 滑动平均
        window = min(50, len(df) // 10)
        if window > 1:
            smoothed = df['value'].rolling(window=window).mean()
            axes[0, 0].plot(df['step'], smoothed, linewidth=2, label=f'MA({window})')
        
        axes[0, 0].set_xlabel('Steps')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Episode Length
    if 'rollout/ep_len_mean' in data:
        df = data['rollout/ep_len_mean']
        axes[0, 1].plot(df['step'], df['value'], alpha=0.6, label='Raw')
        
        window = min(50, len(df) // 10)
        if window > 1:
            smoothed = df['value'].rolling(window=window).mean()
            axes[0, 1].plot(df['step'], smoothed, linewidth=2, label=f'MA({window})')
        
        axes[0, 1].set_xlabel('Steps')
        axes[0, 1].set_ylabel('Length')
        axes[0, 1].set_title('Episode Length')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Learning Rate
    if 'train/learning_rate' in data:
        df = data['train/learning_rate']
        axes[1, 0].plot(df['step'], df['value'])
        axes[1, 0].set_xlabel('Steps')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Loss
    loss_tags = [tag for tag in data.keys() if 'loss' in tag.lower()]
    if loss_tags:
        for tag in loss_tags[:3]:  # 最多显示3个loss
            df = data[tag]
            axes[1, 1].plot(df['step'], df['value'], label=tag.split('/')[-1], alpha=0.7)
        
        axes[1, 1].set_xlabel('Steps')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('Training Losses')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 图表已保存: {save_path}")
    
    plt.show()


def analyze_experiment(experiment_dir: Path):
    """分析实验结果"""
    
    print("\n" + "="*80)
    print(f"📊 分析实验: {experiment_dir.name}")
    print("="*80 + "\n")
    
    # 查找TensorBoard日志
    tb_dirs = list(experiment_dir.rglob("events.out.tfevents.*"))
    
    if not tb_dirs:
        print("❌ 未找到TensorBoard日志")
        return
    
    # 使用最新的日志
    tb_dir = max(tb_dirs, key=lambda p: p.stat().st_mtime).parent
    print(f"📂 日志目录: {tb_dir}\n")
    
    # 加载数据
    print("⏳ 加载数据...")
    data = load_tensorboard_logs(tb_dir)
    
    # 打印统计
    print("\n" + "-"*80)
    print("📈 训练统计")
    print("-"*80)
    
    if 'rollout/ep_rew_mean' in data:
        rewards = data['rollout/ep_rew_mean']['value']
        print(f"\nEpisode Reward:")
        print(f"  最小值: {rewards.min():.2f}")
        print(f"  最大值: {rewards.max():.2f}")
        print(f"  平均值: {rewards.mean():.2f}")
        print(f"  最终值: {rewards.iloc[-1]:.2f}")
        print(f"  改进幅度: {((rewards.iloc[-1] - rewards.iloc[0]) / abs(rewards.iloc[0]) * 100):.1f}%")
    
    if 'rollout/ep_len_mean' in data:
        lengths = data['rollout/ep_len_mean']['value']
        print(f"\nEpisode Length:")
        print(f"  平均值: {lengths.mean():.0f}")
        print(f"  最终值: {lengths.iloc[-1]:.0f}")
    
    print("-"*80 + "\n")
    
    # 绘制曲线
    save_path = experiment_dir / "analysis_curves.png"
    plot_training_curves(data, save_path)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='分析训练结果')
    parser.add_argument('--dir', type=str, 
                        default='debug_outputs/current/tensorboard_logs',
                        help='TensorBoard日志目录')
    
    args = parser.parse_args()
    
    log_dir = Path(args.dir)
    
    if not log_dir.exists():
        print(f"❌ 目录不存在: {log_dir}")
        return
    
    # 查找所有实验
    experiments = [d for d in log_dir.iterdir() if d.is_dir()]
    
    if not experiments:
        print(f"❌ 未找到实验")
        return
    
    print("\n" + "="*80)
    print("🔍 发现以下实验:")
    print("="*80)
    for i, exp in enumerate(experiments, 1):
        print(f"{i}. {exp.name}")
    print("="*80 + "\n")
    
    # 分析每个实验
    for exp in experiments:
        analyze_experiment(exp)


if __name__ == "__main__":
    main()