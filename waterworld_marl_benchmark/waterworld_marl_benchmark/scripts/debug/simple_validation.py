"""
simple_validation.py
简单的环境验证脚本：对比 RANDOM 基线和 PPO 训练效果
支持 TensorBoard 可视化
"""

import sys
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import json

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.environment import WaterworldEnvManager, create_training_env
from src.core.opponent_pool import create_opponent_policies
from src.algorithms import create_algorithm
from src.utils.config_loader import get_env_config, get_algo_config

# ✅ 添加 SB3 的回调和监控
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import VecMonitor


# ============================================================================
# ✅ 新增：训练监控回调（记录 episode returns）
# ============================================================================
class TrainingMonitorCallback(BaseCallback):
    """监控训练过程中的 episode returns"""
    
    def __init__(self, verbose=1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_ep_reward = 0
        self.current_ep_length = 0
    
    def _on_step(self):
        # 累积当前 episode 的奖励
        self.current_ep_reward += self.locals['rewards'][0]
        self.current_ep_length += 1
        
        # Episode 结束时记录
        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_ep_reward)
            self.episode_lengths.append(self.current_ep_length)
            
            # ✅ 写入 TensorBoard
            self.logger.record('rollout/ep_rew_mean', self.current_ep_reward)
            self.logger.record('rollout/ep_len_mean', self.current_ep_length)
            
            # 每 10 个 episode 打印统计
            if len(self.episode_rewards) % 10 == 0 and self.verbose > 0:
                recent_rewards = self.episode_rewards[-10:]
                print(f"\n  Episode {len(self.episode_rewards)}: "
                      f"Avg Reward (last 10) = {np.mean(recent_rewards):.2f}")
            
            # 重置计数器
            self.current_ep_reward = 0
            self.current_ep_length = 0
        
        return True


# ============================================================================
# ✅ 修复：简化的指标收集器（移除不存在的指标）
# ============================================================================
class ValidationMetrics:
    """指标收集器"""
    
    def __init__(self):
        self.episode_returns = []
        self.episode_lengths = []
    
    def add_episode(self, total_reward: float, episode_length: int):
        """添加一个 episode 的数据"""
        self.episode_returns.append(total_reward)
        self.episode_lengths.append(episode_length)
    
    def get_summary(self) -> Dict:
        """获取统计摘要"""
        return {
            'episode_return_mean': float(np.mean(self.episode_returns)) if self.episode_returns else 0.0,
            'episode_return_std': float(np.std(self.episode_returns)) if self.episode_returns else 0.0,
            'episode_return_max': float(np.max(self.episode_returns)) if self.episode_returns else 0.0,
            'episode_return_min': float(np.min(self.episode_returns)) if self.episode_returns else 0.0,
            'episode_length_mean': float(np.mean(self.episode_lengths)) if self.episode_lengths else 0.0,
            'n_episodes': len(self.episode_returns)
        }
    
    def print_summary(self, title: str = "Results"):
        """打印摘要"""
        summary = self.get_summary()
        
        print(f"\n{'='*70}")
        print(f"{title}")
        print(f"{'='*70}")
        print(f"Episodes:     {summary['n_episodes']}")
        print(f"Avg Return:   {summary['episode_return_mean']:+.2f} ± {summary['episode_return_std']:.2f}")
        print(f"Max Return:   {summary['episode_return_max']:+.2f}")
        print(f"Min Return:   {summary['episode_return_min']:+.2f}")
        print(f"Avg Length:   {summary['episode_length_mean']:.1f}")
        print(f"{'='*70}\n")


# ============================================================================
# ✅ 修复：RANDOM 基线评估
# ============================================================================
def run_random_baseline(
    train_side: str,
    env_config_name: str = "waterworld_standard",  # ✅ 改用标准环境
    n_episodes: int = 20,
    save_dir: Path = None
) -> Tuple[ValidationMetrics, Dict]:
    """运行 RANDOM 基线"""
    
    print(f"\n{'='*70}")
    print(f"🎲 运行 RANDOM 基线 ({train_side.upper()})")
    print(f"{'='*70}")
    print(f"环境配置: {env_config_name}")
    print(f"评估轮数: {n_episodes}")
    print(f"{'='*70}\n")
    
    # 加载环境配置
    env_config = get_env_config(env_config_name)
    env_manager = WaterworldEnvManager(env_config)
    
    # 创建对手策略（RANDOM）
    opponent_side = 'prey' if train_side == 'predator' else 'predator'
    opponent_config = {
        'type': 'algorithm',
        'side': opponent_side,
        'algorithm': 'RANDOM',
        'freeze': True
    }
    
    opponent_policies = create_opponent_policies(
        opponent_config=opponent_config,
        env_manager=env_manager,
        device='cpu'
    )
    
    # 创建训练环境
    env = create_training_env(
        env_config=env_config,
        train_side=train_side,
        opponent_policies=opponent_policies,
        n_envs=1
    )
    
    # ✅ 添加监控（虽然是评估，但可以记录）
    env = VecMonitor(env)
    
    # 创建 RANDOM 策略
    obs_space = env_manager.get_observation_space(train_side)
    action_space = env_manager.get_action_space(train_side)
    
    random_config = get_algo_config('RANDOM')
    random_policy = create_algorithm(
        algo_name='RANDOM',
        observation_space=obs_space,
        action_space=action_space,
        config=random_config,
        device='cpu'
    )
    random_policy.create_model(None)
    
    # 收集指标
    metrics = ValidationMetrics()
    
    print("开始评估 RANDOM 策略...")
    
    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        total_reward = 0
        ep_length = 0
        
        while not done:
            action, _ = random_policy.predict(obs, deterministic=False)
            obs, reward, done, info = env.step(action)
            
            # ✅ 处理不同格式的 reward 和 done
            reward_val = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
            done_val = done[0] if isinstance(done, (list, np.ndarray)) else done
            
            total_reward += reward_val
            ep_length += 1
            
            if done_val:
                break
        
        metrics.add_episode(total_reward, ep_length)
        
        if (ep + 1) % 10 == 0:
            print(f"  完成 {ep+1}/{n_episodes} episodes...")
    
    # 打印结果
    metrics.print_summary(f"RANDOM Baseline ({train_side.upper()})")
    
    # 保存结果
    summary = metrics.get_summary()
    
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = save_dir / f"RANDOM_{train_side}_baseline_{timestamp}.json"
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump({
                'algorithm': 'RANDOM',
                'train_side': train_side,
                'env_config': env_config_name,
                'n_episodes': n_episodes,
                'timestamp': timestamp,
                'metrics': summary
            }, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 基线结果已保存: {result_file}\n")
    
    # 清理
    env.close()
    env_manager.close()
    
    return metrics, summary


# ============================================================================
# ✅ 修复：PPO 训练（支持 TensorBoard）
# ============================================================================
def train_and_evaluate_ppo(
    train_side: str,
    env_config_name: str = "waterworld_standard",  # ✅ 改用标准环境
    total_timesteps: int = 50000,  # ✅ 增加训练步数
    eval_freq: int = 10000,
    eval_episodes: int = 20,
    save_dir: Path = None
) -> Tuple[List[ValidationMetrics], Dict]:
    """训练 PPO 并定期评估（支持 TensorBoard）"""
    
    print(f"\n{'='*70}")
    print(f"🚀 训练 PPO ({train_side.upper()})")
    print(f"{'='*70}")
    print(f"环境配置:   {env_config_name}")
    print(f"总训练步数: {total_timesteps}")
    print(f"评估频率:   {eval_freq}")
    print(f"{'='*70}\n")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # ✅ 创建 TensorBoard 目录
    if save_dir:
        tensorboard_dir = save_dir / "tensorboard_logs" / f"PPO_{train_side}_{timestamp}"
        tensorboard_dir.mkdir(parents=True, exist_ok=True)
        print(f"📊 TensorBoard 日志目录: {tensorboard_dir}\n")
    else:
        tensorboard_dir = None
    
    # 加载配置
    env_config = get_env_config(env_config_name)
    ppo_config = get_algo_config('PPO')
    
    env_manager = WaterworldEnvManager(env_config)
    
    # 创建对手策略
    opponent_side = 'prey' if train_side == 'predator' else 'predator'
    opponent_config = {
        'type': 'algorithm',
        'side': opponent_side,
        'algorithm': 'RANDOM',
        'freeze': True
    }
    
    opponent_policies = create_opponent_policies(
        opponent_config=opponent_config,
        env_manager=env_manager,
        device='auto'
    )
    
    # 创建训练环境
    train_env = create_training_env(
        env_config=env_config,
        train_side=train_side,
        opponent_policies=opponent_policies,
        n_envs=4  # 4 个并行环境
    )
    
    # ✅ 添加监控到训练环境
    train_env = VecMonitor(train_env)
    
    # 创建评估环境
    eval_env = create_training_env(
        env_config=env_config,
        train_side=train_side,
        opponent_policies=opponent_policies,
        n_envs=1
    )
    
    # ✅ 评估环境也要监控
    eval_env = VecMonitor(eval_env)
    
    # 创建 PPO 算法
    obs_space = env_manager.get_observation_space(train_side)
    action_space = env_manager.get_action_space(train_side)
    
    ppo = create_algorithm(
        algo_name='PPO',
        observation_space=obs_space,
        action_space=action_space,
        config=ppo_config,
        device='auto'
    )
    
    # ✅ 创建模型（启用 TensorBoard）
    ppo.create_model(
        env=train_env,
        tensorboard_log=str(tensorboard_dir) if tensorboard_dir else None,
        verbose=1
    )
    
    # ✅ 创建回调
    from stable_baselines3.common.callbacks import CallbackList
    
    callbacks = []
    
    # 1. 训练监控回调
    training_monitor = TrainingMonitorCallback(verbose=1)
    callbacks.append(training_monitor)
    
    # 2. 评估回调
    if eval_freq > 0:
        eval_callback = EvalCallback(
            eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=eval_episodes,
            deterministic=True,
            verbose=1,
            best_model_save_path=str(save_dir / "best_model") if save_dir else None
        )
        callbacks.append(eval_callback)
    
    callback_list = CallbackList(callbacks)
    
    # ✅ 训练（一次性训练完成）
    print(f"\n开始训练 {total_timesteps} 步...")
    print(f"{'='*70}\n")
    
    ppo.train(
        env=train_env,
        total_timesteps=total_timesteps,
        callback=callback_list
    )
    
    print(f"\n{'='*70}")
    print("✅ 训练完成！")
    print(f"{'='*70}\n")
    
    # ✅ 最终评估
    print("执行最终评估...")
    final_metrics = ValidationMetrics()
    
    for ep in range(eval_episodes):
        obs = eval_env.reset()
        done = False
        total_reward = 0
        ep_length = 0
        
        while not done:
            action, _ = ppo.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            
            reward_val = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
            done_val = done[0] if isinstance(done, (list, np.ndarray)) else done
            
            total_reward += reward_val
            ep_length += 1
            
            if done_val:
                break
        
        final_metrics.add_episode(total_reward, ep_length)
    
    final_metrics.print_summary(f"PPO Final Evaluation")
    
    # 保存最终模型
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        
        model_file = save_dir / f"PPO_{train_side}_vs_RANDOM_{timestamp}.zip"
        ppo.save(str(model_file))
        print(f"✅ 模型已保存: {model_file}")
        
        # 保存训练摘要
        summary_file = save_dir / f"PPO_{train_side}_training_summary_{timestamp}.json"
        
        training_summary = {
            'algorithm': 'PPO',
            'train_side': train_side,
            'opponent': 'RANDOM',
            'env_config': env_config_name,
            'total_timesteps': total_timesteps,
            'eval_freq': eval_freq,
            'eval_episodes': eval_episodes,
            'timestamp': timestamp,
            'model_path': str(model_file),
            'tensorboard_log': str(tensorboard_dir) if tensorboard_dir else None,
            'final_metrics': final_metrics.get_summary()
        }
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(training_summary, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 训练摘要已保存: {summary_file}\n")
    
    # 清理
    train_env.close()
    eval_env.close()
    env_manager.close()
    
    return [final_metrics], training_summary if save_dir else {}


# ============================================================================
# ✅ 修复：结果对比
# ============================================================================
def compare_results(
    baseline_summary: Dict,
    ppo_final_metrics: ValidationMetrics
):
    """对比 RANDOM 和 PPO 的结果"""
    
    print(f"\n{'='*70}")
    print("📊 结果对比：RANDOM vs PPO")
    print(f"{'='*70}\n")
    
    # RANDOM 基线
    print(f"RANDOM Baseline:")
    print(f"  Avg Return: {baseline_summary['episode_return_mean']:+.2f} ± {baseline_summary['episode_return_std']:.2f}")
    print(f"  Max Return: {baseline_summary['episode_return_max']:+.2f}")
    print(f"  Avg Length: {baseline_summary['episode_length_mean']:.1f}")
    
    print(f"\n{'-'*70}\n")
    
    # PPO 最终结果
    ppo_summary = ppo_final_metrics.get_summary()
    print(f"PPO Final Results:")
    print(f"  Avg Return: {ppo_summary['episode_return_mean']:+.2f} ± {ppo_summary['episode_return_std']:.2f}")
    print(f"  Max Return: {ppo_summary['episode_return_max']:+.2f}")
    print(f"  Avg Length: {ppo_summary['episode_length_mean']:.1f}")
    
    print(f"\n{'-'*70}\n")
    
    # 计算改进
    baseline_return = baseline_summary['episode_return_mean']
    ppo_return = ppo_summary['episode_return_mean']
    
    improvement = ppo_return - baseline_return
    improvement_pct = (improvement / abs(baseline_return) * 100) if baseline_return != 0 else 0
    
    print(f"{'='*70}")
    print("最终结论:")
    print(f"{'='*70}")
    print(f"Return 改进: {improvement:+.2f} ({improvement_pct:+.1f}%)")
    
    if improvement > 5:
        print("\n✅ PPO 明显优于 RANDOM 基线！")
        print("🎉 环境配置正常，算法有效学习！")
    elif improvement > 0:
        print("\n⚠️  PPO 略优于 RANDOM，但改进有限")
        print("💡 建议：增加训练步数或调整超参数")
    else:
        print("\n❌ PPO 未能超过 RANDOM 基线")
        print("🔍 建议：检查环境配置或奖励设计")
    
    print(f"{'='*70}\n")


# ============================================================================
# 主函数
# ============================================================================
def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='环境验证脚本（支持 TensorBoard）')
    parser.add_argument('--side', type=str, default='prey',
                        choices=['predator', 'prey'],
                        help='训练方')
    parser.add_argument('--env', type=str, default='waterworld_standard',  # ✅ 默认快速环境
                        help='环境配置名称')
    parser.add_argument('--baseline-episodes', type=int, default=20,
                        help='RANDOM 基线评估轮数')
    parser.add_argument('--ppo-steps', type=int, default=500000,  # ✅ 增加默认步数
                        help='PPO 总训练步数')
    parser.add_argument('--eval-freq', type=int, default=10000,
                        help='评估频率')
    parser.add_argument('--eval-episodes', type=int, default=20,
                        help='每次评估的轮数')
    parser.add_argument('--save-dir', type=str, default='validation_outputs',
                        help='保存目录')
    parser.add_argument('--skip-baseline', action='store_true',
                        help='跳过 RANDOM 基线（仅训练 PPO）')
    
    args = parser.parse_args()
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("🧪 环境验证脚本（支持 TensorBoard）")
    print("="*70)
    print(f"训练方:     {args.side}")
    print(f"环境配置:   {args.env}")
    print(f"保存目录:   {save_dir}")
    print("="*70 + "\n")
    
    try:
        baseline_summary = None
        
        # 1. 运行 RANDOM 基线
        if not args.skip_baseline:
            baseline_metrics, baseline_summary = run_random_baseline(
                train_side=args.side,
                env_config_name=args.env,
                n_episodes=args.baseline_episodes,
                save_dir=save_dir
            )
        
        # 2. 训练和评估 PPO
        ppo_metrics_list, ppo_summary = train_and_evaluate_ppo(
            train_side=args.side,
            env_config_name=args.env,
            total_timesteps=args.ppo_steps,
            eval_freq=args.eval_freq,
            eval_episodes=args.eval_episodes,
            save_dir=save_dir
        )
        
        # 3. 对比结果
        if baseline_summary and ppo_metrics_list:
            compare_results(
                baseline_summary=baseline_summary,
                ppo_final_metrics=ppo_metrics_list[0]
            )
        
        # ✅ 提示如何查看 TensorBoard
        tensorboard_log = ppo_summary.get('tensorboard_log')
        if tensorboard_log:
            print(f"\n{'='*70}")
            print("📊 查看 TensorBoard:")
            print(f"{'='*70}")
            print(f"运行命令:")
            print(f"  tensorboard --logdir {save_dir}/tensorboard_logs")
            print(f"\n然后在浏览器打开: http://localhost:6006")
            print(f"{'='*70}\n")
        
        print(f"✅ 验证完成！所有结果已保存到: {save_dir}\n")
        
    except Exception as e:
        print(f"\n❌ 验证过程出错: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())