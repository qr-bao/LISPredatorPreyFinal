"""
快速查找 TensorBoard 事件文件
帮助诊断数据记录问题
"""

import glob
from pathlib import Path


def find_tensorboard_files():
    """查找所有 TensorBoard 事件文件"""
    
    print("\n" + "="*70)
    print("🔍 查找 TensorBoard 事件文件")
    print("="*70)
    
    # 搜索所有可能的位置
    search_dirs = [
        "outputs/tensorboard_logs",
        "test_outputs/tensorboard_logs",
        "debug_outputs/current/tensorboard_logs",
        "dryrun_outputs/*/tensorboard_logs",
    ]
    
    all_files = []
    
    for search_dir in search_dirs:
        pattern = f"{search_dir}/**/events.out.tfevents.*"
        files = glob.glob(pattern, recursive=True)
        
        if files:
            print(f"\n📂 {search_dir}/")
            for f in sorted(files):
                path = Path(f)
                size = path.stat().st_size
                
                # 提取算法名称
                parts = path.parts
                algo_dir = [p for p in parts if any(a in p.upper() for a in ['PPO', 'A2C', 'SAC', 'TD3', 'RANDOM'])]
                algo_name = algo_dir[0] if algo_dir else "Unknown"
                
                status = "✅" if size > 100 else "⚠️ "
                print(f"  {status} {algo_name:<30} ({size:>8} bytes)")
                print(f"      {f}")
                
                all_files.append({
                    'path': f,
                    'algo': algo_name,
                    'size': size
                })
    
    if not all_files:
        print("\n❌ 未找到任何 TensorBoard 事件文件")
        print("\n💡 提示：")
        print("  1. 请先运行训练：")
        print("     python scripts/training/train_stage1_2.py --mode test --algos RANDOM --timesteps 500")
        print("\n  2. 确认 TensorBoard 已启用（默认应该启用）")
        return []
    
    # 统计
    print("\n" + "="*70)
    print("📊 统计")
    print("="*70)
    print(f"总文件数: {len(all_files)}")
    
    algo_count = {}
    for f in all_files:
        algo = f['algo']
        algo_count[algo] = algo_count.get(algo, 0) + 1
    
    print("\n按算法分组:")
    for algo, count in sorted(algo_count.items()):
        print(f"  {algo}: {count} 个文件")
    
    # 检查数据
    print("\n" + "="*70)
    print("🔍 数据检查")
    print("="*70)
    
    has_data = [f for f in all_files if f['size'] > 100]
    empty = [f for f in all_files if f['size'] <= 100]
    
    if has_data:
        print(f"\n✅ {len(has_data)} 个文件有数据 (>100 bytes)")
    
    if empty:
        print(f"\n⚠️  {len(empty)} 个文件为空或数据很少 (≤100 bytes):")
        for f in empty:
            print(f"  - {f['algo']}: {f['path']}")
    
    return all_files


def check_tensorboard_content():
    """检查 TensorBoard 文件内容"""
    
    print("\n" + "="*70)
    print("📖 读取 TensorBoard 内容")
    print("="*70)
    
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("\n⚠️  未安装 tensorboard，无法读取内容")
        print("   安装: pip install tensorboard")
        return
    
    # 查找最近的文件
    files = find_tensorboard_files()
    
    if not files:
        return
    
    # 选择最大的文件（通常有最多数据）
    largest = max(files, key=lambda x: x['size'])
    
    print(f"\n读取文件: {largest['path']}")
    print(f"大小: {largest['size']} bytes")
    
    try:
        ea = event_accumulator.EventAccumulator(largest['path'])
        ea.Reload()
        
        # 获取标签
        tags = ea.Tags()
        
        print("\n可用数据类型:")
        for data_type, tag_list in tags.items():
            if tag_list:
                print(f"\n  {data_type} ({len(tag_list)} 个标签):")
                for tag in tag_list[:10]:  # 只显示前10个
                    if data_type == 'scalars':
                        events = ea.Scalars(tag)
                        print(f"    • {tag:<40} ({len(events)} 数据点)")
                    else:
                        print(f"    • {tag}")
                
                if len(tag_list) > 10:
                    print(f"    ... 还有 {len(tag_list) - 10} 个标签")
        
        if not any(tags.values()):
            print("\n⚠️  文件存在但没有数据！")
            print("   这表明训练运行了，但没有记录任何指标")
    
    except Exception as e:
        print(f"\n❌ 读取失败: {e}")


def main():
    """主函数"""
    
    print("\n" + "="*70)
    print("🔍 TensorBoard 诊断工具")
    print("="*70)
    print("\n目的：查找并检查 TensorBoard 事件文件")
    
    # 查找文件
    files = find_tensorboard_files()
    
    if files:
        # 检查内容
        print("\n" + "-"*70)
        input("\n按 Enter 继续读取文件内容...")
        check_tensorboard_content()
    
    print("\n" + "="*70)
    print("✅ 诊断完成")
    print("="*70)
    
    if files:
        print("\n下一步：启动 TensorBoard")
        print("\n最可能的命令:")
        
        # 推荐命令
        if any('outputs/tensorboard_logs' in f['path'] for f in files):
            print("  tensorboard --logdir outputs/tensorboard_logs")
        if any('test_outputs/tensorboard_logs' in f['path'] for f in files):
            print("  tensorboard --logdir test_outputs/tensorboard_logs")
        if any('debug_outputs' in f['path'] for f in files):
            print("  tensorboard --logdir debug_outputs/current/tensorboard_logs")
    else:
        print("\n💡 建议：先运行训练生成数据")
        print("  python scripts/training/train_stage1_2.py --mode test --algos RANDOM --timesteps 5000")
    
    print()


if __name__ == "__main__":
    main()