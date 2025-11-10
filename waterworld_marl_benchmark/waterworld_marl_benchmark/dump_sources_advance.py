import os
import sys
from pathlib import Path
from typing import Set, List

# 根目录与输出文件
root = sys.argv[1] if len(sys.argv) > 1 else "."
outfile = sys.argv[2] if len(sys.argv) > 2 else "essential_sources.txt"

# 必要文件清单
ESSENTIAL_FILES = {
    # 核心模块
    "src/core/trainer.py",
    "src/core/environment.py",
    "src/core/opponent_pool.py",
    "src/core/agent_manager.py",
    
    # 算法
    "src/algorithms/base_algorithm.py",
    "src/algorithms/ppo_wrapper.py",
    
    # 回调系统
    "src/callbacks/__init__.py",
    
    # 工具类
    "src/utils/config_loader.py",
    "src/utils/path_manager.py",
    "src/utils/naming.py",
    
    # 配置文件
    "configs/run_modes.yaml",
    "configs/environments/waterworld_standard.yaml",
    "configs/algorithms/ppo.yaml",
    "configs/training/stage1_1_prey_warmup.yaml",
    "configs/training/stage1_3_coevolution.yaml",
    
    # 训练脚本
    "scripts/training/train_single.py",
    "scripts/training/train_stage1_1.py",
    "scripts/training/train_stage1_3.py",
    
    # 评估脚本
    "scripts/evaluation/cross_eval.py",
    "scripts/evaluation/eval_single_matchup.py",
    "scripts/evaluation/metrics_calculator.py",
    
    # 测试文档
    "test_config_system.py",
    "test_training_system.py",
}


def build_file_tree(files: Set[str]) -> str:
    """根据文件列表构建文件树结构"""
    tree_lines = ["📁 项目结构", "=" * 80, ""]
    
    # 按目录组织文件
    dir_structure = {}
    for file_path in sorted(files):
        parts = Path(file_path).parts
        current = dir_structure
        
        for i, part in enumerate(parts):
            if i == len(parts) - 1:  # 文件
                if '_files' not in current:
                    current['_files'] = []
                current['_files'].append(part)
            else:  # 目录
                if part not in current:
                    current[part] = {}
                current = current[part]
    
    def render_tree(node: dict, prefix: str = "", is_last: bool = True):
        """递归渲染树结构"""
        items = []
        
        # 先处理子目录
        dirs = {k: v for k, v in node.items() if k != '_files'}
        files = node.get('_files', [])
        
        all_items = list(dirs.items()) + [(f, None) for f in files]
        
        for idx, (name, subnode) in enumerate(all_items):
            is_last_item = (idx == len(all_items) - 1)
            connector = "└── " if is_last_item else "├── "
            
            if subnode is None:  # 文件
                items.append(f"{prefix}{connector}{name}")
            else:  # 目录
                items.append(f"{prefix}{connector}📁 {name}/")
                extension = "    " if is_last_item else "│   "
                items.extend(render_tree(subnode, prefix + extension, is_last_item))
        
        return items
    
    tree_lines.extend(render_tree(dir_structure))
    tree_lines.append("")
    tree_lines.append("=" * 80)
    tree_lines.append("")
    
    return "\n".join(tree_lines)


def normalize_path(path: str) -> str:
    """标准化路径分隔符"""
    return path.replace("\\", "/")


def find_existing_files(root_dir: str, essential_files: Set[str]) -> tuple[List[str], List[str]]:
    """查找实际存在的必要文件"""
    found = []
    missing = []
    
    for rel_path in essential_files:
        full_path = os.path.join(root_dir, rel_path)
        if os.path.exists(full_path):
            found.append(rel_path)
        else:
            missing.append(rel_path)
    
    return sorted(found), sorted(missing)


# 主程序
print(f"🔍 扫描目录: {root}")

# 查找存在的文件
found_files, missing_files = find_existing_files(root, ESSENTIAL_FILES)

print(f"✅ 找到 {len(found_files)} 个文件")
if missing_files:
    print(f"⚠️  缺失 {len(missing_files)} 个文件:")
    for mf in missing_files[:5]:  # 只显示前5个
        print(f"   - {mf}")
    if len(missing_files) > 5:
        print(f"   ... 还有 {len(missing_files) - 5} 个")

# 开始写入输出文件
with open(outfile, "w", encoding="utf-8") as out:
    # 1. 写入文件树
    out.write(build_file_tree(set(found_files)))
    out.write("\n\n")
    
    # 2. 写入统计信息
    out.write("📊 文件统计\n")
    out.write("=" * 80 + "\n")
    out.write(f"总计: {len(found_files)} 个文件\n")
    
    # 按类型统计
    py_count = sum(1 for f in found_files if f.endswith('.py'))
    yaml_count = sum(1 for f in found_files if f.endswith(('.yaml', '.yml')))
    out.write(f"  - Python 文件: {py_count}\n")
    out.write(f"  - YAML 配置: {yaml_count}\n")
    out.write("\n")
    
    if missing_files:
        out.write(f"⚠️  缺失文件: {len(missing_files)}\n")
        for mf in missing_files:
            out.write(f"  - {mf}\n")
    
    out.write("=" * 80 + "\n\n\n")
    
    # 3. 写入每个文件的内容
    out.write("📄 文件内容\n")
    out.write("=" * 80 + "\n\n")
    
    for rel_path in found_files:
        full_path = os.path.join(root, rel_path)
        normalized_path = normalize_path(rel_path)
        
        out.write("=" * 80 + "\n")
        out.write(f"FILE: {normalized_path}\n")
        out.write("=" * 80 + "\n")
        
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                content = f.read()
                out.write(content)
                
                # 确保文件末尾有换行
                if content and not content.endswith("\n"):
                    out.write("\n")
                    
        except UnicodeDecodeError:
            try:
                with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                    out.write(f.read())
            except Exception as e:
                out.write(f"\n[⚠️ ERROR reading file: {e}]\n")
        except Exception as e:
            out.write(f"\n[⚠️ ERROR reading file: {e}]\n")
        
        out.write("\n\n")

print(f"✅ 完成 -> {outfile}")
print(f"📦 已导出 {len(found_files)} 个核心文件")