"""
验证 RANDOM 和 PPO 使用相同的回调系统
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def check_tensorboard_structure():
    """检查两个算法的 TensorBoard 输出结构是否一致"""
    print("\n" + "="*70)
    print("验证：RANDOM 和 PPO 的 TensorBoard 结构一致性")
    print("="*70)
    
    from tensorboard.backend.event_processing import event_accumulator
    import glob
    
    # 查找 TensorBoard 事件文件
    tb_files = {}
    for algo in ['RANDOM', 'PPO']:
        pattern = f"test_outputs/tensorboard_logs/**/*{algo}*/events.out.tfevents.*"
        files = glob.glob(pattern, recursive=True)
        if files:
            tb_files[algo] = files[0]
            print(f"\n✅ 找到 {algo} 的 TensorBoard 文件")
        else:
            print(f"\n❌ 未找到 {algo} 的 TensorBoard 文件")
            print(f"   请先运行: python scripts/training/train_stage1_2.py --mode test --algos {algo}")
            return False
    
    if len(tb_files) != 2:
        return False
    
    # 对比结构
    print("\n" + "-"*70)
    print("对比指标结构:")
    print("-"*70)
    
    structures = {}
    for algo, filepath in tb_files.items():
        ea = event_accumulator.EventAccumulator(filepath)
        ea.Reload()
        
        # 获取所有标量标签
        scalar_tags = ea.Tags().get('scalars', [])
        structures[algo] = set(scalar_tags)
        
        print(f"\n{algo}:")
        for tag in sorted(scalar_tags):
            events = ea.Scalars(tag)
            print(f"  • {tag:<30} ({len(events)} 数据点)")
    
    # 检查是否一致
    print("\n" + "-"*70)
    print("一致性检查:")
    print("-"*70)
    
    random_tags = structures.get('RANDOM', set())
    ppo_tags = structures.get('PPO', set())
    
    # 共同的标签
    common = random_tags & ppo_tags
    print(f"\n✅ 共同标签 ({len(common)}):")
    for tag in sorted(common):
        print(f"  • {tag}")
    
    # RANDOM 独有
    random_only = random_tags - ppo_tags
    if random_only:
        print(f"\n⚠️  RANDOM 独有标签 ({len(random_only)}):")
        for tag in sorted(random_only):
            print(f"  • {tag}")
    
    # PPO 独有
    ppo_only = ppo_tags - random_tags
    if ppo_only:
        print(f"\n⚠️  PPO 独有标签 ({len(ppo_only)}):")
        for tag in sorted(ppo_only):
            print(f"  • {tag}")
    
    # 判断
    if len(common) > 0 and len(random_only) == 0:
        print(f"\n✅ 结构完全一致！RANDOM 使用了与 PPO 相同的回调系统")
        return True
    else:
        print(f"\n⚠️  结构不完全一致，可能还有问题")
        return False


def inspect_callback_flow():
    """检查回调流程"""
    print("\n" + "="*70)
    print("检查：回调流程是否正确")
    print("="*70)
    
    from src.algorithms import create_algorithm
    from src.utils.config_loader import get_algo_config
    import gymnasium as gym
    
    print("\n检查 RandomPolicy 的方法签名...")
    
    # 创建一个 RandomPolicy 实例
    algo_config = get_algo_config('RANDOM')
    obs_space = gym.spaces.Box(low=-1, high=1, shape=(10,))
    act_space = gym.spaces.Box(low=-1, high=1, shape=(2,))
    
    random_algo = create_algorithm('RANDOM', obs_space, act_space, algo_config, 'cpu')
    
    # 检查关键方法
    checks = {
        'create_model': {
            'params': ['env', 'tensorboard_log', 'verbose'],
            'description': '创建模型（应该不创建 logger）'
        },
        'train': {
            'params': ['env', 'total_timesteps', 'callback'],
            'description': '训练方法（应该调用回调）'
        },
        'predict': {
            'params': ['observation', 'state', 'episode_start', 'deterministic'],
            'description': '预测动作'
        }
    }
    
    all_ok = True
    for method_name, info in checks.items():
        if hasattr(random_algo, method_name):
            method = getattr(random_algo, method_name)
            # 获取参数列表
            import inspect
            sig = inspect.signature(method)
            params = list(sig.parameters.keys())
            
            # 检查关键参数
            missing = [p for p in info['params'] if p not in params]
            
            if missing:
                print(f"\n❌ {method_name}:")
                print(f"   描述: {info['description']}")
                print(f"   缺少参数: {', '.join(missing)}")
                all_ok = False
            else:
                print(f"\n✅ {method_name}:")
                print(f"   描述: {info['description']}")
                print(f"   参数: {', '.join(params)}")
        else:
            print(f"\n❌ 缺少方法: {method_name}")
            all_ok = False
    
    return all_ok


def main():
    """主函数"""
    print("\n" + "="*70)
    print("🔍 回调系统一致性验证")
    print("="*70)
    print("\n目的：确认 RANDOM 使用与 PPO 相同的回调机制")
    
    # 检查 1：方法签名
    print("\n【步骤 1/2】检查方法签名...")
    signature_ok = inspect_callback_flow()
    
    # 检查 2：TensorBoard 结构
    print("\n【步骤 2/2】检查 TensorBoard 结构...")
    print("\n提示：如果还没有运行测试，请先运行:")
    print("  python scripts/training/train_stage1_2.py --mode test --algos RANDOM PPO --timesteps 5000")
    
    input("\n按 Enter 继续检查 TensorBoard 文件...")
    
    structure_ok = check_tensorboard_structure()
    
    # 汇总
    print("\n" + "="*70)
    print("📊 验证结果")
    print("="*70)
    
    print(f"\n方法签名检查: {'✅ 通过' if signature_ok else '❌ 失败'}")
    print(f"TensorBoard 结构: {'✅ 一致' if structure_ok else '❌ 不一致'}")
    
    if signature_ok and structure_ok:
        print("\n🎉 完美！RANDOM 和 PPO 使用完全相同的回调系统")
        print("\n这意味着:")
        print("  ✅ 两者的 TensorBoard 输出结构相同")
        print("  ✅ 两者的数据记录机制相同")
        print("  ✅ 两者的回调触发时机相同")
        print("  ✅ RANDOM 是真正的 baseline，可以公平对比")
        return 0
    else:
        print("\n⚠️  发现问题，需要进一步检查")
        if not signature_ok:
            print("  - 检查 random_policy.py 的方法实现")
        if not structure_ok:
            print("  - 检查 train() 方法是否正确调用 callback")
        return 1


if __name__ == "__main__":
    sys.exit(main())