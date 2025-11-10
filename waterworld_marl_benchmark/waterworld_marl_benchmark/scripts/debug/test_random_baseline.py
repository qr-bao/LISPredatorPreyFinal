"""
测试修正后的 Random 策略
验证它能否正确记录到 TensorBoard
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def test_random_interface():
    """测试 RandomPolicy 的接口是否正确"""
    print("\n" + "="*70)
    print("测试 1: RandomPolicy 接口检查")
    print("="*70)
    
    from src.algorithms import create_algorithm
    from src.utils.config_loader import get_algo_config, get_env_config
    from src.core.environment import WaterworldEnvManager
    import gymnasium as gym
    
    # 获取环境空间信息
    env_config = get_env_config('waterworld_standard')
    env_manager = WaterworldEnvManager(env_config)
    env_manager.create_env()
    
    obs_space = env_manager.get_observation_space('predator')
    action_space = env_manager.get_action_space('predator')
    
    # 加载 RANDOM 配置
    algo_config = get_algo_config('RANDOM')
    
    # 创建 RANDOM 算法
    print("\n创建 RANDOM 算法...")
    try:
        random_algo = create_algorithm(
            algo_name='RANDOM',
            observation_space=obs_space,
            action_space=action_space,
            config=algo_config,
            device='cpu'
        )
        print("✅ RANDOM 算法创建成功")
    except Exception as e:
        print(f"❌ RANDOM 算法创建失败: {e}")
        env_manager.close()
        return False
    
    # 检查必要的方法
    required_methods = ['create_model', 'train', 'predict', 'save', 'load']
    print("\n检查接口方法:")
    all_exist = True
    for method_name in required_methods:
        if hasattr(random_algo, method_name):
            print(f"  ✅ {method_name}")
        else:
            print(f"  ❌ {method_name} 缺失")
            all_exist = False
    
    env_manager.close()
    
    if all_exist:
        print("\n✅ 接口检查通过")
        return True
    else:
        print("\n❌ 接口检查失败")
        return False


def test_random_training_loop():
    """测试 RANDOM 是否能运行训练循环"""
    print("\n" + "="*70)
    print("测试 2: RANDOM 训练循环")
    print("="*70)
    
    from src.core.trainer import MultiAgentTrainer
    from src.utils.config_loader import get_env_config
    from pathlib import Path
    import shutil
    
    # 清理之前的测试输出
    test_output = Path("debug_outputs/test_random")
    if test_output.exists():
        shutil.rmtree(test_output)
    
    print("\n创建迷你训练任务（RANDOM vs RANDOM，1000步）...")
    
    try:
        trainer = MultiAgentTrainer(
            train_side='predator',
            train_algo='RANDOM',
            opponent_config={
                'type': 'algorithm',
                'side': 'prey',
                'algorithm': 'RANDOM',
                'freeze': True
            },
            experiment_name='test_random_baseline',
            stage_name='test_random',
            generation=0,
            version='v1',
            run_mode='debug',
            env_config=get_env_config('waterworld_standard'),
            total_timesteps=1000,  # 只运行1000步
            n_envs=1,
            eval_freq=-1,  # 禁用评估
            checkpoint_freq=-1,  # 禁用检查点
            device='cpu'
        )
        
        print("\n开始训练...")
        trainer.setup()
        trainer.train()
        trainer.cleanup()
        
        print("\n✅ 训练循环运行成功")
        
        # 检查 TensorBoard 文件
        tb_dir = Path("debug_outputs/current/tensorboard_logs/test_random")
        if tb_dir.exists():
            tb_files = list(tb_dir.glob("events.out.tfevents.*"))
            if tb_files:
                print(f"✅ 找到 TensorBoard 事件文件: {len(tb_files)} 个")
                for f in tb_files:
                    size = f.stat().st_size
                    print(f"   - {f.name} ({size} bytes)")
                    if size > 100:
                        print(f"     ✅ 文件有内容（大小 > 100 bytes）")
                    else:
                        print(f"     ⚠️  文件较小，可能数据不足")
                return True
            else:
                print("⚠️  TensorBoard 目录存在但没有事件文件")
                return False
        else:
            print("⚠️  TensorBoard 目录不存在")
            return False
        
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_random_vs_ppo():
    """对比测试：RANDOM 和 PPO 的 TensorBoard 输出"""
    print("\n" + "="*70)
    print("测试 3: RANDOM vs PPO TensorBoard 对比")
    print("="*70)
    
    from src.core.trainer import MultiAgentTrainer
    from src.utils.config_loader import get_env_config
    from pathlib import Path
    import shutil
    
    # 清理测试输出
    test_output = Path("debug_outputs/test_comparison")
    if test_output.exists():
        shutil.rmtree(test_output)
    
    results = {}
    
    for algo in ['RANDOM', 'PPO']:
        print(f"\n运行 {algo} (1000步)...")
        
        try:
            trainer = MultiAgentTrainer(
                train_side='predator',
                train_algo=algo,
                opponent_config={
                    'type': 'algorithm',
                    'side': 'prey',
                    'algorithm': 'RANDOM',
                    'freeze': True
                },
                experiment_name=f'test_{algo.lower()}',
                stage_name='test_comparison',
                generation=0,
                version='v1',
                run_mode='debug',
                env_config=get_env_config('waterworld_standard'),
                total_timesteps=1000,
                n_envs=1,
                eval_freq=-1,
                checkpoint_freq=-1,
                device='cpu'
            )
            
            trainer.setup()
            trainer.train()
            trainer.cleanup()
            
            # 检查 TensorBoard 文件
            tb_dir = Path("debug_outputs/current/tensorboard_logs/test_comparison")
            tb_files = list(tb_dir.glob(f"*{algo}*/events.out.tfevents.*"))
            
            if tb_files:
                size = sum(f.stat().st_size for f in tb_files)
                results[algo] = {
                    'success': True,
                    'files': len(tb_files),
                    'total_size': size
                }
                print(f"  ✅ {algo}: {len(tb_files)} 个文件, 总大小 {size} bytes")
            else:
                results[algo] = {
                    'success': False,
                    'files': 0,
                    'total_size': 0
                }
                print(f"  ❌ {algo}: 没有 TensorBoard 文件")
        
        except Exception as e:
            print(f"  ❌ {algo} 失败: {e}")
            results[algo] = {'success': False, 'error': str(e)}
    
    # 对比结果
    print("\n" + "="*70)
    print("对比结果:")
    print("="*70)
    
    for algo in ['RANDOM', 'PPO']:
        if algo in results:
            r = results[algo]
            status = "✅" if r.get('success', False) else "❌"
            print(f"{status} {algo}:")
            if r.get('success', False):
                print(f"   文件数: {r['files']}")
                print(f"   总大小: {r['total_size']} bytes")
            else:
                print(f"   错误: {r.get('error', 'Unknown')}")
    
    # 判断是否都成功
    all_success = all(r.get('success', False) for r in results.values())
    
    if all_success:
        print("\n✅ 两个算法都成功记录到 TensorBoard")
        return True
    else:
        print("\n⚠️  至少有一个算法记录失败")
        return False


def main():
    """运行所有测试"""
    print("\n" + "="*70)
    print("🧪 Random 策略修正验证测试")
    print("="*70)
    print("\n目的：验证修正后的 Random 策略能否正确记录到 TensorBoard")
    
    tests = [
        ("接口检查", test_random_interface),
        ("训练循环", test_random_training_loop),
        ("对比测试", test_random_vs_ppo),
    ]
    
    results = {}
    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            print(f"\n❌ 测试 {name} 崩溃: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False
    
    # 汇总
    print("\n" + "="*70)
    print("📊 测试结果汇总")
    print("="*70)
    
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{name:20s}: {status}")
    
    print("="*70)
    
    # 最终判断
    if all(results.values()):
        print("\n🎉 所有测试通过！Random 策略已修复，可以记录到 TensorBoard")
        print("\n下一步：")
        print("  1. 运行完整的 Stage 1.2 测试：")
        print("     python scripts/training/train_stage1_2.py --mode test --algos RANDOM")
        print("\n  2. 检查 TensorBoard：")
        print("     tensorboard --logdir debug_outputs/current/tensorboard_logs")
        return 0
    else:
        print("\n⚠️  部分测试失败，需要进一步调试")
        failed = [name for name, passed in results.items() if not passed]
        print(f"\n失败的测试: {', '.join(failed)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())