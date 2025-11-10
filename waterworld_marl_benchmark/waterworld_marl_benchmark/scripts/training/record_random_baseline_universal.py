"""
通用 RANDOM Baseline 补充记录脚本
可用于任何训练阶段（Stage 1.1, Stage 1.2, Stage 1.3 等）
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.trainer import MultiAgentTrainer
from src.utils.config_loader import get_training_config, get_env_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='通用 RANDOM Baseline 补充记录脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  # Stage 1.1: Prey vs RANDOM Predator
  python scripts/training/record_random_baseline_universal.py \\
      --stage 1.1 \\
      --train-side prey \\
      --opponent-side predator \\
      --opponent-type algorithm \\
      --opponent-algo RANDOM
  
  # Stage 1.2: Predator vs Prey Pool
  python scripts/training/record_random_baseline_universal.py \\
      --stage 1.2 \\
      --train-side predator \\
      --opponent-side prey \\
      --opponent-type mixed_pool \\
      --opponent-pool outputs/fixed_pools/prey_pool_v1
  
  # 快速测试
  python scripts/training/record_random_baseline_universal.py \\
      --stage 1.1 \\
      --train-side prey \\
      --opponent-type algorithm \\
      --opponent-algo RANDOM \\
      --mode test \\
      --timesteps 5000
        """
    )
    
    # 必需参数
    parser.add_argument('--stage', type=str, required=True,
                        choices=['1.1', '1.2', '1.3'],
                        help='训练阶段（1.1/1.2/1.3）')
    
    parser.add_argument('--train-side', type=str, required=True,
                        choices=['predator', 'prey'],
                        help='训练方（predator/prey）')
    
    # 对手配置
    parser.add_argument('--opponent-side', type=str,
                        help='对手方（默认为 train-side 的相反方）')
    
    parser.add_argument('--opponent-type', type=str, required=True,
                        choices=['algorithm', 'fixed_model', 'mixed_pool'],
                        help='对手类型')
    
    parser.add_argument('--opponent-algo', type=str,
                        help='对手算法（当 opponent-type=algorithm 时使用）')
    
    parser.add_argument('--opponent-pool', type=str,
                        help='对手池路径（当 opponent-type=mixed_pool 时使用）')
    
    # 运行配置
    parser.add_argument('--mode', type=str, default='prod',
                        choices=['test', 'prod'],
                        help='运行模式（默认: prod）')
    
    parser.add_argument('--timesteps', type=int, default=None,
                        help='训练步数（默认: 50000 for prod, 5000 for test）')
    
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备')
    
    return parser.parse_args()


def build_opponent_config(args):
    """构建对手配置"""
    
    # 确定对手方
    opponent_side = args.opponent_side or (
        'prey' if args.train_side == 'predator' else 'predator'
    )
    
    if args.opponent_type == 'algorithm':
        if not args.opponent_algo:
            raise ValueError("使用 algorithm 类型时必须指定 --opponent-algo")
        
        return {
            'type': 'algorithm',
            'side': opponent_side,
            'algorithm': args.opponent_algo,
            'freeze': True
        }
    
    elif args.opponent_type == 'mixed_pool':
        if not args.opponent_pool:
            raise ValueError("使用 mixed_pool 类型时必须指定 --opponent-pool")
        
        # 检查池是否存在
        pool_path = Path(args.opponent_pool)
        if not pool_path.exists():
            raise FileNotFoundError(f"对手池不存在: {pool_path}")
        
        return {
            'type': 'mixed_pool',
            'side': opponent_side,
            'pool_path': args.opponent_pool,
            'mix_strategy': {
                'fixed_ratio': 0.7,
                'sampling': 'uniform'
            },
            'freeze': True
        }
    
    else:
        raise ValueError(f"不支持的对手类型: {args.opponent_type}")


def get_stage_info(stage: str):
    """获取阶段信息"""
    
    stage_map = {
        '1.1': {
            'name': 'stage1.1_prey_warmup',
            'config_name': 'stage1_1_prey_warmup',
            'description': 'Prey预热训练'
        },
        '1.2': {
            'name': 'stage1.2_pred_guided',
            'config_name': 'stage1_2_pred_guided',
            'description': 'Predator引导训练'
        },
        '1.3': {
            'name': 'stage1.3_coevolution',
            'config_name': 'stage1_3_coevolution',
            'description': '共进化训练'
        }
    }
    
    return stage_map.get(stage)


def record_random_baseline(args):
    """记录 RANDOM Baseline"""
    
    print("\n" + "="*70)
    print(f"📊 补充记录 RANDOM Baseline - Stage {args.stage}")
    print("="*70)
    
    # =====================================================================
    # 1. 获取阶段信息
    # =====================================================================
    stage_info = get_stage_info(args.stage)
    if not stage_info:
        print(f"❌ 不支持的阶段: {args.stage}")
        sys.exit(1)
    
    print(f"✓ 训练阶段: {stage_info['description']}")
    print(f"✓ 训练方: {args.train_side}")
    
    # =====================================================================
    # 2. 构建对手配置
    # =====================================================================
    try:
        opponent_config = build_opponent_config(args)
        
        # 打印对手信息
        if opponent_config['type'] == 'algorithm':
            print(f"✓ 对手: {opponent_config['algorithm']} ({opponent_config['side']})")
        elif opponent_config['type'] == 'mixed_pool':
            print(f"✓ 对手: 混合池 ({opponent_config['side']})")
            print(f"  池路径: {opponent_config['pool_path']}")
            print(f"  固定比例: {opponent_config['mix_strategy']['fixed_ratio']*100:.0f}%")
    
    except (ValueError, FileNotFoundError) as e:
        print(f"❌ 对手配置错误: {e}")
        sys.exit(1)
    
    # =====================================================================
    # 3. 确定训练参数
    # =====================================================================
    
    # 训练步数
    if args.timesteps is not None:
        timesteps = args.timesteps
    else:
        timesteps = 50000 if args.mode == 'prod' else 5000
    
    # 环境配置
    env_config_name = 'waterworld_fast' if args.mode == 'test' else 'waterworld_standard'
    
    print(f"✓ 模式: {args.mode.upper()}")
    print(f"✓ 训练步数: {timesteps:,}")
    print(f"✓ 环境: {env_config_name}")
    
    # =====================================================================
    # 4. 加载 stage 配置
    # =====================================================================
    try:
        stage_config = get_training_config(stage_info['config_name'])
        generation = stage_config['stage'].get('generation', 0)
        print(f"✓ Generation: {generation}")
    except Exception as e:
        print(f"⚠️  无法加载 stage 配置，使用默认值: {e}")
        generation = 0
    
    print("="*70 + "\n")
    
    # =====================================================================
    # 5. 创建训练器
    # =====================================================================
    print("🔧 创建训练器...")
    
    experiment_name = f"RANDOM_{args.train_side}_{stage_info['name']}"
    
    try:
        trainer = MultiAgentTrainer(
            train_side=args.train_side,
            train_algo='RANDOM',
            opponent_config=opponent_config,
            experiment_name=experiment_name,
            stage_name=stage_info['name'],
            generation=generation,
            version='v1',
            run_mode=args.mode,
            env_config=get_env_config(env_config_name),
            total_timesteps=timesteps,
            device=args.device
        )
        
        print("  ✓ 训练器创建成功\n")
    
    except Exception as e:
        print(f"  ❌ 训练器创建失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # =====================================================================
    # 6. 运行训练
    # =====================================================================
    print("="*70)
    print("🚀 开始记录 RANDOM Baseline")
    print("="*70)
    print()
    
    try:
        eval_results = trainer.run(
            save_to_pool=False,
            check_freeze=False
        )
        
        print()
        print("="*70)
        print("✅ RANDOM Baseline 记录完成")
        print("="*70)
        
        # 打印结果
        if eval_results:
            print("\n📊 评估结果:")
            mean_reward = eval_results.get('mean_reward', 0)
            std_reward = eval_results.get('std_reward', 0)
            mean_length = eval_results.get('mean_length', 0)
            
            if isinstance(mean_reward, (int, float)):
                print(f"  平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")
            else:
                print(f"  平均奖励: {mean_reward}")
            
            if isinstance(mean_length, (int, float)):
                print(f"  平均 Episode 长度: {mean_length:.1f}")
            else:
                print(f"  平均 Episode 长度: {mean_length}")
        
        return eval_results, stage_info
        
    except KeyboardInterrupt:
        print("\n⚠️  记录被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 记录失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def verify_tensorboard_logs(args, stage_info):
    """验证 TensorBoard 日志"""
    
    print("\n" + "="*70)
    print("🔍 验证 TensorBoard 日志")
    print("="*70)
    
    # 确定日志目录
    log_base = Path("test_outputs/tensorboard_logs" if args.mode == 'test' 
                    else "outputs/tensorboard_logs")
    
    log_dir = log_base / stage_info['name']
    
    print(f"检查目录: {log_dir}")
    
    if not log_dir.exists():
        print(f"❌ 目录不存在")
        return False
    
    # 查找 RANDOM 的日志
    random_logs = list(log_dir.glob("RANDOM_*"))
    
    if not random_logs:
        print(f"❌ 未找到 RANDOM 的日志子目录")
        return False
    
    print(f"✓ 找到 {len(random_logs)} 个 RANDOM 日志目录:")
    
    has_events = False
    for random_dir in random_logs:
        print(f"  - {random_dir.name}")
        
        # 查找事件文件
        event_files = list(random_dir.glob("**/events.out.tfevents.*"))
        if event_files:
            for event_file in event_files:
                size = event_file.stat().st_size
                print(f"    ✓ {event_file.name}: {size:,} 字节")
                if size > 1024:
                    has_events = True
    
    print()
    
    if has_events:
        print("✅ TensorBoard 日志验证通过")
        print()
        print("下一步：查看 TensorBoard")
        print(f"  1. 运行命令:")
        print(f"     tensorboard --logdir {log_base}")
        print(f"  2. 访问: http://localhost:6006")
        print(f"  3. 在 '{stage_info['name']}' 下应该能看到 RANDOM 的数据")
        return True
    else:
        print("❌ 日志文件无数据或不存在")
        return False


def main():
    """主函数"""
    args = parse_args()
    
    # 记录 RANDOM baseline
    eval_results, stage_info = record_random_baseline(args)
    
    # 验证日志
    success = verify_tensorboard_logs(args, stage_info)
    
    # 最终提示
    print("\n" + "="*70)
    if success:
        print(f"🎉 完成！Stage {args.stage} 的 RANDOM Baseline 已记录")
        print()
        print("TensorBoard 对比：")
        print(f"  - RANDOM ({args.train_side})")
        print(f"  - PPO ({args.train_side})")
        print(f"  - A2C ({args.train_side})")
        print(f"  - SAC ({args.train_side})")
        print(f"  - TD3 ({args.train_side})")
    else:
        print("⚠️  记录完成，但验证失败，请手动检查日志")
    print("="*70 + "\n")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())