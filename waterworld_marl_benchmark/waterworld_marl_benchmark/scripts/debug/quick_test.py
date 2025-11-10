"""
快速性能测试工具
对比不同配置的训练效果
"""

import sys
from pathlib import Path
import argparse

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.trainer import MultiAgentTrainer
from src.utils.config_loader import get_env_config
from scripts.debug.monitor_training import RealTimeMonitorCallback


def quick_test(
    train_algo: str = "PPO",
    train_side: str = "prey",
    env_config_name: str = "waterworld_standard",
    timesteps: int = 10000,
    show_plot: bool = True
):
    """
    快速测试训练性能
    
    Args:
        train_algo: 算法名称
        train_side: 训练方
        env_config_name: 环境配置
        timesteps: 训练步数
        show_plot: 是否显示实时图表
    """
    
    print("\n" + "="*80)
    print(f"🧪 快速性能测试")
    print("="*80)
    print(f"算法: {train_algo}")
    print(f"角色: {train_side}")
    print(f"环境: {env_config_name}")
    print(f"步数: {timesteps:,}")
    print("="*80 + "\n")
    
    # 对手配置
    opponent_config = {
        'type': 'algorithm',
        'side': 'predator' if train_side == 'prey' else 'prey',
        'algorithm': 'RANDOM',
        'freeze': True
    }
    
    # 加载环境配置
    env_config = get_env_config(env_config_name)
    
    # 打印关键环境参数
    env_params = env_config['environment']
    print("📋 环境配置:")
    print(f"  Predator速度: {env_params.get('predator_speed', 'N/A')}")
    print(f"  Prey速度: {env_params.get('prey_speed', 'N/A')}")
    print(f"  传感器范围: {env_params.get('sensor_range', 'N/A')}")
    print(f"  移动惩罚: {env_params.get('thrust_penalty', 'N/A')}")
    print(f"  Local Ratio: {env_params.get('local_ratio', 'N/A')}")
    print(f"  最大步数: {env_params.get('max_cycles', 'N/A')}")
    print()
    
    # 创建训练器
    trainer = MultiAgentTrainer(
        train_side=train_side,
        train_algo=train_algo,
        opponent_config=opponent_config,
        experiment_name=f"quick_test_{train_algo}_{train_side}",
        stage_name="debug_test",
        generation=0,
        version="test",
        run_mode="debug",
        env_config=env_config,
        total_timesteps=timesteps,
        n_envs=1,
        eval_freq=-1,
        checkpoint_freq=-1,
        device='cpu'
    )
    
    # 设置
    trainer.setup()
    
    # 创建监控回调
    from stable_baselines3.common.callbacks import CallbackList
    
    monitor_callback = RealTimeMonitorCallback(
        window_size=100,
        update_freq=100
    )
    
    callbacks = [monitor_callback]
    
    if show_plot:
        try:
            from scripts.debug.monitor_training import LivePlotCallback
            plot_callback = LivePlotCallback(plot_freq=500)
            callbacks.append(plot_callback)
        except:
            print("⚠️  无法启用实时绘图")
    
    callback_list = CallbackList(callbacks)
    
    # 训练
    trainer.algorithm.model.learn(
        total_timesteps=timesteps,
        callback=callback_list,
        progress_bar=True
    )
    
    # 评估
    print("\n📊 最终评估...")
    eval_results = trainer.evaluate(n_episodes=10)
    
    print("\n" + "="*80)
    print("📈 评估结果")
    print("="*80)
    for key, value in eval_results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print("="*80 + "\n")
    
    # 清理
    trainer.cleanup()
    
    return eval_results


def compare_configs():
    """对比不同环境配置的性能"""
    
    print("\n" + "="*80)
    print("🔬 配置对比测试")
    print("="*80 + "\n")
    
    configs_to_test = [
        ("waterworld_standard", "标准配置（你的当前配置）"),
        ("waterworld_fast", "快速配置（测试用）"),
    ]
    
    results = {}
    
    for config_name, description in configs_to_test:
        print(f"\n{'='*80}")
        print(f"测试: {description}")
        print(f"{'='*80}\n")
        
        try:
            result = quick_test(
                train_algo="PPO",
                train_side="prey",
                env_config_name=config_name,
                timesteps=5000,
                show_plot=False
            )
            results[config_name] = result
        except Exception as e:
            print(f"❌ 测试失败: {e}")
            results[config_name] = None
    
    # 打印对比
    print("\n" + "="*80)
    print("📊 配置对比结果")
    print("="*80)
    
    for config_name, description in configs_to_test:
        print(f"\n{description}:")
        if results[config_name]:
            print(f"  平均奖励: {results[config_name]['mean_reward']:.2f}")
            print(f"  标准差: {results[config_name]['std_reward']:.2f}")
            print(f"  平均长度: {results[config_name]['mean_length']:.0f}")
        else:
            print("  测试失败")
    
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description='快速性能测试')
    parser.add_argument('--algo', type=str, default='PPO',
                        choices=['PPO', 'A2C', 'SAC', 'TD3'],
                        help='算法')
    parser.add_argument('--side', type=str, default='prey',
                        choices=['prey', 'predator'],
                        help='训练方')
    parser.add_argument('--env', type=str, default='waterworld_standard',
                        help='环境配置')
    parser.add_argument('--steps', type=int, default=10000,
                        help='训练步数')
    parser.add_argument('--compare', action='store_true',
                        help='对比不同配置')
    parser.add_argument('--no-plot', action='store_true',
                        help='禁用实时图表')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_configs()
    else:
        quick_test(
            train_algo=args.algo,
            train_side=args.side,
            env_config_name=args.env,
            timesteps=args.steps,
            show_plot=not args.no_plot
        )


if __name__ == "__main__":
    main()