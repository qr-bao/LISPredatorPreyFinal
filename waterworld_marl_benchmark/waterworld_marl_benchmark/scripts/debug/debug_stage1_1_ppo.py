"""
Stage 1.1 PPO 调试脚本
快速验证训练流程并测试不同超参数组合
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.trainer import MultiAgentTrainer
from src.utils.config_loader import get_env_config, get_algo_config


def test_hyperparameters(
    learning_rate: float,
    ent_coef: float,
    n_steps: int,
    batch_size: int,
    timesteps: int = 5000,
    test_name: str = "default"
):
    """
    测试一组超参数
    
    Args:
        learning_rate: 学习率
        ent_coef: 熵系数
        n_steps: 每次更新的步数
        batch_size: 批量大小
        timesteps: 测试步数
        test_name: 测试名称
    
    Returns:
        评估结果字典
    """
    print(f"\n{'='*70}")
    print(f"测试: {test_name}")
    print(f"{'='*70}")
    print(f"  学习率: {learning_rate}")
    print(f"  熵系数: {ent_coef}")
    print(f"  n_steps: {n_steps}")
    print(f"  batch_size: {batch_size}")
    print(f"  训练步数: {timesteps}")
    print(f"{'='*70}\n")
    
    # 加载配置
    env_config = get_env_config("waterworld_standard")
    algo_config = get_algo_config("PPO")
    
    # 修改超参数
    algo_config['hyperparameters']['learning_rate'] = learning_rate
    algo_config['hyperparameters']['ent_coef'] = ent_coef
    algo_config['hyperparameters']['n_steps'] = n_steps
    algo_config['hyperparameters']['batch_size'] = batch_size
    
    # 对手配置
    opponent_config = {
        'type': 'algorithm',
        'side': 'predator',
        'algorithm': 'RANDOM',
        'freeze': True
    }
    
    # 创建训练器
    trainer = MultiAgentTrainer(
        train_side='prey',
        train_algo='PPO',
        opponent_config=opponent_config,
        experiment_name=f'stage1_1_debug_{test_name}',
        stage_name='debug_stage1_1',
        generation=0,
        version='debug',
        run_mode='debug',
        env_config=env_config,
        algo_config=algo_config,
        total_timesteps=timesteps,
        n_envs=1,
        eval_freq=-1,
        checkpoint_freq=-1,
        device='cpu'
    )
    
    try:
        # 设置
        trainer.setup()
        
        # 训练
        trainer.train()
        
        # 评估
        eval_results = trainer.evaluate(n_episodes=10)
        
        # 清理
        trainer.cleanup()
        
        print(f"\n✅ {test_name} 完成")
        print(f"  平均奖励: {eval_results['mean_reward']:.2f}")
        print(f"  标准差: {eval_results['std_reward']:.2f}")
        
        return eval_results
    
    except Exception as e:
        print(f"\n❌ {test_name} 失败: {e}")
        import traceback
        traceback.print_exc()
        trainer.cleanup()
        return None


def run_quick_baseline():
    """运行快速基线测试"""
    print("\n" + "="*70)
    print("🎯 Stage 1.1 快速基线测试")
    print("="*70)
    print("目标: 验证 Prey vs RANDOM Predator 的基本训练流程")
    print("="*70 + "\n")
    
    # 1. 默认配置测试
    print("📋 测试 1: 默认 PPO 配置")
    baseline = test_hyperparameters(
        learning_rate=3e-4,
        ent_coef=0.01,
        n_steps=2048,
        batch_size=64,
        timesteps=5000,
        test_name="baseline_default"
    )
    
    return baseline


def run_hyperparameter_sweep():
    """运行超参数扫描"""
    print("\n" + "="*70)
    print("🔬 超参数扫描")
    print("="*70)
    print("测试不同超参数组合，寻找最佳配置")
    print("="*70 + "\n")
    
    results = {}
    
    # 测试配置列表
    configs = [
        # 名称, 学习率, 熵系数, n_steps, batch_size
        ("default", 3e-4, 0.01, 2048, 64),
        ("high_lr", 1e-3, 0.01, 2048, 64),
        ("low_lr", 1e-4, 0.01, 2048, 64),
        ("high_ent", 3e-4, 0.05, 2048, 64),
        ("low_ent", 3e-4, 0.001, 2048, 64),
        ("small_batch", 3e-4, 0.01, 1024, 32),
    ]
    
    for name, lr, ent, steps, batch in configs:
        result = test_hyperparameters(
            learning_rate=lr,
            ent_coef=ent,
            n_steps=steps,
            batch_size=batch,
            timesteps=5000,
            test_name=name
        )
        
        if result:
            results[name] = result
    
    return results


def analyze_results(results: dict):
    """分析测试结果"""
    print("\n" + "="*70)
    print("📊 结果分析")
    print("="*70)
    
    if not results:
        print("⚠️  没有有效结果")
        return
    
    # 按平均奖励排序
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1]['mean_reward'],
        reverse=True
    )
    
    print("\n排名 (按平均奖励):")
    print("-"*70)
    for i, (name, result) in enumerate(sorted_results, 1):
        print(f"{i}. {name:15s}: "
              f"奖励 = {result['mean_reward']:6.2f} ± {result['std_reward']:5.2f}, "
              f"长度 = {result['mean_length']:6.0f}")
    
    # 最佳配置
    best_name, best_result = sorted_results[0]
    print("\n" + "="*70)
    print(f"🏆 最佳配置: {best_name}")
    print("="*70)
    print(f"  平均奖励: {best_result['mean_reward']:.2f}")
    print(f"  标准差: {best_result['std_reward']:.2f}")
    print(f"  最大奖励: {best_result['max_reward']:.2f}")
    print(f"  最小奖励: {best_result['min_reward']:.2f}")
    print(f"  平均长度: {best_result['mean_length']:.0f}")
    print("="*70)


def plot_comparison(results: dict, save_path: Path = None):
    """绘制结果对比图"""
    if not results:
        return
    
    names = list(results.keys())
    means = [results[n]['mean_reward'] for n in names]
    stds = [results[n]['std_reward'] for n in names]
    
    plt.figure(figsize=(12, 6))
    
    x = np.arange(len(names))
    plt.bar(x, means, yerr=stds, capsize=5, alpha=0.7, color='steelblue')
    plt.xlabel('配置', fontsize=12)
    plt.ylabel('平均奖励', fontsize=12)
    plt.title('Stage 1.1 PPO 超参数对比', fontsize=14, fontweight='bold')
    plt.xticks(x, names, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 对比图已保存: {save_path}")
    
    plt.show()


def print_recommendations(baseline, results):
    """打印调参建议"""
    print("\n" + "="*70)
    print("💡 调参建议")
    print("="*70)
    
    if not baseline:
        print("⚠️  基线测试失败，无法给出建议")
        return
    
    baseline_reward = baseline['mean_reward']
    
    print(f"\n基线性能: {baseline_reward:.2f}")
    
    # 分析各个因素的影响
    if results:
        print("\n关键发现:")
        
        # 学习率影响
        if 'high_lr' in results and 'low_lr' in results:
            high_lr = results['high_lr']['mean_reward']
            low_lr = results['low_lr']['mean_reward']
            
            if high_lr > baseline_reward * 1.1:
                print("  ✓ 提高学习率有显著改善")
                print("    → 建议: 尝试 learning_rate = 1e-3 或更高")
            elif low_lr > baseline_reward * 1.1:
                print("  ✓ 降低学习率有显著改善")
                print("    → 建议: 尝试 learning_rate = 1e-4 或更低")
            else:
                print("  ℹ️  学习率影响不大，保持默认")
        
        # 熵系数影响
        if 'high_ent' in results and 'low_ent' in results:
            high_ent = results['high_ent']['mean_reward']
            low_ent = results['low_ent']['mean_reward']
            
            if high_ent > baseline_reward * 1.1:
                print("  ✓ 提高熵系数有显著改善（鼓励探索）")
                print("    → 建议: 尝试 ent_coef = 0.05 或更高")
            elif low_ent > baseline_reward * 1.1:
                print("  ✓ 降低熵系数有显著改善（减少探索）")
                print("    → 建议: 尝试 ent_coef = 0.001 或更低")
            else:
                print("  ℹ️  熵系数影响不大，保持默认")
    
    print("\n通用建议:")
    print("  1. 如果奖励很低 (<0): 检查环境配置，可能速度设置不合理")
    print("  2. 如果奖励波动大: 增加 n_envs (并行环境数)")
    print("  3. 如果训练不稳定: 降低 learning_rate")
    print("  4. 如果陷入局部最优: 增加 ent_coef (探索)")
    print("="*70)


def main():
    """主函数"""
    print("\n" + "="*70)
    print("🐛 Stage 1.1 PPO 调试工具")
    print("="*70)
    print("用途: 快速验证训练流程，测试超参数")
    print("="*70 + "\n")
    
    # 选择测试模式
    print("选择测试模式:")
    print("  1. 快速基线测试 (5分钟)")
    print("  2. 完整超参数扫描 (30分钟)")
    print("  3. 自定义测试")
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    results = {}
    baseline = None
    
    if choice == '1':
        # 快速基线
        baseline = run_quick_baseline()
        results['baseline'] = baseline
    
    elif choice == '2':
        # 完整扫描
        results = run_hyperparameter_sweep()
        baseline = results.get('default')
    
    elif choice == '3':
        # 自定义
        print("\n自定义配置:")
        lr = float(input("  学习率 (默认 3e-4): ") or 3e-4)
        ent = float(input("  熵系数 (默认 0.01): ") or 0.01)
        steps = int(input("  n_steps (默认 2048): ") or 2048)
        batch = int(input("  batch_size (默认 64): ") or 64)
        timesteps = int(input("  训练步数 (默认 5000): ") or 5000)
        
        result = test_hyperparameters(
            learning_rate=lr,
            ent_coef=ent,
            n_steps=steps,
            batch_size=batch,
            timesteps=timesteps,
            test_name="custom"
        )
        
        if result:
            results['custom'] = result
            baseline = result
    
    else:
        print("❌ 无效选择")
        return
    
    # 分析结果
    if results:
        analyze_results(results)
        
        # 绘制对比图
        if len(results) > 1:
            save_dir = Path("debug_outputs/current")
            save_dir.mkdir(parents=True, exist_ok=True)
            plot_comparison(results, save_dir / "hyperparameter_comparison.png")
        
        # 给出建议
        print_recommendations(baseline, results)
    
    print("\n" + "="*70)
    print("✅ 调试完成！")
    print("="*70)
    print("\n下一步:")
    print("  1. 根据建议调整 configs/algorithms/ppo.yaml")
    print("  2. 或直接使用最佳配置运行 Stage 1.1")
    print("  3. 运行: python scripts/training/train_stage1_1.py --mode prod")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()