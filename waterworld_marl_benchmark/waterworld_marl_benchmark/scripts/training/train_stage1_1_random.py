"""
Stage 1.1 补充: RANDOM Baseline 手动记录
直接运行环境并手动写入 tensorboard 日志
与现有日志格式保持一致
"""

import argparse
import sys
import numpy as np
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.environment import WaterworldEnvManager, create_training_env
from src.algorithms.random_policy import RandomPolicy
from src.utils.config_loader import get_env_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Stage 1.1 补充: 手动记录 RANDOM Baseline')
    
    parser.add_argument('--mode', type=str, default='prod',
                        choices=['debug', 'dryrun', 'test', 'prod'],
                        help='运行模式')
    
    parser.add_argument('--n-episodes', type=int, default=1000000,
                        help='运行的 episode 数量')
    
    parser.add_argument('--log-name', type=str, default='RANDOM_1',
                        help='Tensorboard 日志名称（与 PPO_1, A2C_1 等格式一致）')
    
    return parser.parse_args()


def run_random_episodes(env, n_episodes: int):
    """
    运行 RANDOM episodes 并收集数据
    
    返回每个 episode 的奖励、长度、以及每步的数据
    """
    
    episode_rewards = []
    episode_lengths = []
    step_data = []  # 存储每步的数据用于 tensorboard
    
    print(f"\n开始运行 {n_episodes} 个 episodes...")
    
    total_steps = 0
    episodes_completed = 0
    
    # ✅ 修复：VecEnv 的 reset() 只返回 obs
    obs = env.reset()
    
    current_episode_reward = 0
    current_episode_length = 0
    
    while episodes_completed < n_episodes:
        # RANDOM 动作：直接从动作空间随机采样
        action = env.action_space.sample()
        
        # ✅ 修复：VecEnv 的 step() 返回 4 个值
        obs, rewards, dones, infos = env.step(action)
        
        # rewards 和 dones 是数组（因为是向量化环境）
        reward = rewards[0]
        done = dones[0]
        
        current_episode_reward += reward
        current_episode_length += 1
        total_steps += 1
        
        # 记录每步数据
        step_data.append({
            'step': total_steps,
            'reward': reward,
            'episode': episodes_completed
        })
        
        # 检查 episode 是否结束
        if done:
            episode_rewards.append(current_episode_reward)
            episode_lengths.append(current_episode_length)
            episodes_completed += 1
            
            if episodes_completed % 10 == 0:
                print(f"  Episode {episodes_completed}/{n_episodes}: "
                      f"Reward = {current_episode_reward:.2f}, "
                      f"Length = {current_episode_length}")
            
            # 重置 episode 统计
            current_episode_reward = 0
            current_episode_length = 0
            
            # 如果还没完成所有 episodes，继续
            if episodes_completed < n_episodes:
                obs = env.reset()
    
    return episode_rewards, episode_lengths, step_data


def write_to_tensorboard(writer, episode_rewards, episode_lengths, step_data):
    """
    将数据写入 tensorboard，模拟 Stable-Baselines3 的日志格式
    """
    
    print(f"\n写入 tensorboard 数据...")
    
    # 1. 写入训练过程中的 rollout 数据
    for i, (reward, length) in enumerate(zip(episode_rewards, episode_lengths)):
        # 计算当前总步数（累积到该 episode 结束）
        total_steps = sum(episode_lengths[:i+1])
        
        # rollout 数据（每个 episode）
        writer.add_scalar('rollout/ep_rew_mean', reward, total_steps)
        writer.add_scalar('rollout/ep_len_mean', length, total_steps)
    
    # 2. 计算并写入滚动统计（每 10 个 episode）
    window_size = 10
    for i in range(len(episode_rewards)):
        if (i + 1) % window_size == 0 or i == len(episode_rewards) - 1:
            # 获取最近的 episodes
            start_idx = max(0, i - window_size + 1)
            recent_rewards = episode_rewards[start_idx:i+1]
            recent_lengths = episode_lengths[start_idx:i+1]
            
            total_steps = sum(episode_lengths[:i+1])
            
            # 评估指标
            writer.add_scalar('eval/mean_reward', np.mean(recent_rewards), total_steps)
            writer.add_scalar('eval/mean_ep_length', np.mean(recent_lengths), total_steps)
    
    # 3. 写入训练时间相关（模拟）
    total_steps = sum(episode_lengths)
    writer.add_scalar('time/fps', 100, total_steps)  # 假设 FPS
    writer.add_scalar('time/total_timesteps', total_steps, total_steps)
    
    print(f"  ✓ 已写入 {len(episode_rewards)} 个 episodes 的数据")
    print(f"  ✓ 总步数: {total_steps}")


def main():
    """主函数"""
    args = parse_args()
    
    print(f"\n{'='*70}")
    print(f"🎯 Stage 1.1 补充: 手动记录 RANDOM Baseline")
    print(f"{'='*70}")
    print(f"运行模式: {args.mode}")
    print(f"Episodes: {args.n_episodes}")
    print(f"日志名称: {args.log_name}")
    print(f"{'='*70}\n")
    
    # =====================================================================
    # 1. 创建环境
    # =====================================================================
    print("创建环境...")
    
    # 根据模式选择环境配置
    if args.mode == 'test':
        env_config = get_env_config('waterworld_fast')
        print("  使用快速环境配置")
    else:
        env_config = get_env_config('waterworld_standard')
        print("  使用标准环境配置")
    
    # 创建环境管理器
    env_manager = WaterworldEnvManager(env_config)
    
    # 创建 RANDOM 对手策略（RANDOM predator）
    opponent_policies = {
        'predator_0': RandomPolicy(
            observation_space=env_manager.get_observation_space('predator'),
            action_space=env_manager.get_action_space('predator'),
            config={}  # RANDOM 策略不需要特殊配置
        )
    }
    
    # 创建训练环境（RANDOM_prey vs RANDOM_predator）
    # 这里训练方是 prey，但使用 RANDOM 策略
    env = create_training_env(
        env_config=env_config,
        train_side='prey',
        opponent_policies=opponent_policies,
        n_envs=1  # 单环境
    )
    
    print("  ✓ 环境创建完成")
    print("  ✓ 配置: RANDOM_prey vs RANDOM_predator\n")
    
    # =====================================================================
    # 2. 运行 episodes
    # =====================================================================
    episode_rewards, episode_lengths, step_data = run_random_episodes(env, args.n_episodes)
    
    # =====================================================================
    # 3. 创建 tensorboard writer
    # =====================================================================
    # 使用与其他算法一致的路径格式
    log_dir = Path(f"outputs/tensorboard_logs/stage1.1_prey_warmup/{args.log_name}")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"\n创建 TensorBoard writer: {log_dir}")
    
    # =====================================================================
    # 4. 写入数据
    # =====================================================================
    write_to_tensorboard(writer, episode_rewards, episode_lengths, step_data)
    
    # =====================================================================
    # 5. 打印统计
    # =====================================================================
    print(f"\n{'='*70}")
    print(f"✅ RANDOM Baseline 记录完成")
    print(f"{'='*70}")
    
    print(f"\n📊 统计结果:")
    print(f"  平均奖励: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  最小奖励: {np.min(episode_rewards):.2f}")
    print(f"  最大奖励: {np.max(episode_rewards):.2f}")
    print(f"  平均长度: {np.mean(episode_lengths):.2f}")
    print(f"  总 episodes: {len(episode_rewards)}")
    print(f"  总步数: {sum(episode_lengths)}")
    
    print(f"\n💡 提示:")
    print(f"  1. 数据已保存到: {log_dir}")
    print(f"  2. 运行以下命令查看完整对比:")
    print(f"     tensorboard --logdir outputs/tensorboard_logs/stage1.1_prey_warmup")
    print(f"  3. 在 tensorboard 中现在应该能看到:")
    print(f"     - A2C_1, A2C_2, ...")
    print(f"     - PPO_1, PPO_2, ...")
    print(f"     - SAC_1, SAC_2")
    print(f"     - TD3_1, TD3_2")
    print(f"     - {args.log_name}  ← 新增的 RANDOM baseline")
    
    print(f"\n{'='*70}\n")
    
    # =====================================================================
    # 6. 清理
    # =====================================================================
    writer.close()
    env.close()
    env_manager.close()
    
    print("✓ 资源清理完成")


if __name__ == "__main__":
    main()