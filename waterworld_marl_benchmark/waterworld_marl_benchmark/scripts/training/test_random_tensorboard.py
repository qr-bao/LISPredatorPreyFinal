"""
快速测试 RANDOM 策略的 TensorBoard 记录功能
独立运行，不影响正在进行的训练
"""

import sys
from pathlib import Path
from datetime import datetime

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.trainer import MultiAgentTrainer
from src.utils.config_loader import get_env_config


def test_random_tensorboard():
    """
    快速测试 RANDOM 策略的 TensorBoard 记录
    
    特点：
    - 只运行 5000 步（约 10 个 episodes）
    - 使用快速环境（max_cycles=500）
    - 输出到独立目录 validation_outputs/
    - 不影响正在运行的训练
    """
    
    print("\n" + "="*70)
    print("🧪 RANDOM TensorBoard 记录功能测试")
    print("="*70)
    print("目标：验证 RANDOM 策略是否能正确记录 TensorBoard 数据")
    print("配置：5000 步，快速环境，独立输出目录")
    print("="*70 + "\n")
    
    # =====================================================================
    # 1. 配置测试参数
    # =====================================================================
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    test_config = {
        'train_side': 'predator',
        'train_algo': 'RANDOM',
        'opponent_config': {
            'type': 'algorithm',
            'side': 'prey',
            'algorithm': 'RANDOM',  # 双方都用 RANDOM，最简单
            'freeze': True
        },
        'experiment_name': f'test_random_tb_{timestamp}',
        'stage_name': 'validation',
        'generation': 0,
        'version': 'test',
        'run_mode': 'debug',  # 使用 debug 模式，输出到 debug_outputs/
        'env_config': get_env_config('waterworld_fast'),  # 快速环境
        'total_timesteps': 5000,  # 只运行 5000 步
        'n_envs': 1,
        'eval_freq': -1,  # 禁用评估
        'checkpoint_freq': -1,  # 禁用检查点
        'device': 'auto'
    }
    
    print("📋 测试配置:")
    print(f"  - 算法: {test_config['train_algo']}")
    print(f"  - 训练步数: {test_config['total_timesteps']}")
    print(f"  - 环境: waterworld_fast (max_cycles=500)")
    print(f"  - 输出目录: debug_outputs/current/")
    print(f"  - 实验名称: {test_config['experiment_name']}")
    print()
    
    # =====================================================================
    # 2. 创建训练器
    # =====================================================================
    print("🔧 创建训练器...")
    
    try:
        trainer = MultiAgentTrainer(**test_config)
        print("  ✓ 训练器创建成功\n")
    except Exception as e:
        print(f"  ❌ 训练器创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =====================================================================
    # 3. 运行测试
    # =====================================================================
    print("🚀 开始测试训练...")
    print("-"*70)
    
    try:
        eval_results = trainer.run(
            save_to_pool=False,  # 不保存到池
            check_freeze=False   # 不检查冻结条件
        )
        
        print("-"*70)
        print("✅ 测试训练完成！\n")
        
    except Exception as e:
        print(f"\n❌ 测试训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # =====================================================================
    # 4. 验证 TensorBoard 日志
    # =====================================================================
    print("="*70)
    print("🔍 验证 TensorBoard 日志文件")
    print("="*70)
    
    # 查找日志文件
    tensorboard_dir = Path("debug_outputs/current/tensorboard_logs/validation")
    
    if not tensorboard_dir.exists():
        print(f"❌ TensorBoard 目录不存在: {tensorboard_dir}")
        return False
    
    print(f"✓ TensorBoard 目录存在: {tensorboard_dir}")
    
    # 查找事件文件
    event_files = list(tensorboard_dir.glob("**/events.out.tfevents.*"))
    
    if not event_files:
        print(f"❌ 未找到事件文件")
        return False
    
    print(f"✓ 找到 {len(event_files)} 个事件文件:")
    
    has_valid_data = False
    for event_file in event_files:
        file_size = event_file.stat().st_size
        print(f"  - {event_file.name}: {file_size} 字节")
        
        # 检查文件大小（应该大于 1KB）
        if file_size > 1024:
            has_valid_data = True
            print(f"    ✓ 文件大小正常，应该包含数据")
        else:
            print(f"    ⚠️  文件太小，可能没有数据")
    
    print()
    
    # =====================================================================
    # 5. 打印测试结果
    # =====================================================================
    print("="*70)
    print("📊 测试结果")
    print("="*70)
    
    if has_valid_data:
        print("✅ 测试通过！RANDOM 策略成功记录 TensorBoard 数据")
        print()
        print("下一步：查看 TensorBoard")
        print(f"  1. 运行命令:")
        print(f"     tensorboard --logdir debug_outputs/current/tensorboard_logs")
        print(f"  2. 访问: http://localhost:6006")
        print(f"  3. 应该看到以下指标:")
        print(f"     - rollout/ep_rew_mean")
        print(f"     - rollout/ep_len_mean")
        print(f"     - time/episodes")
        print(f"     - summary/*")
        print()
        return True
    else:
        print("❌ 测试失败：日志文件中没有数据")
        print()
        print("可能的原因:")
        print("  1. TensorBoard SummaryWriter 未正确创建")
        print("  2. logger.dump() 未被调用")
        print("  3. episodes 未正确完成")
        print()
        return False


def main():
    """主函数"""
    success = test_random_tensorboard()
    
    print("="*70)
    if success:
        print("🎉 测试完成！可以安全地应用修改到正式代码")
    else:
        print("⚠️  测试失败，需要进一步调试")
    print("="*70 + "\n")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())