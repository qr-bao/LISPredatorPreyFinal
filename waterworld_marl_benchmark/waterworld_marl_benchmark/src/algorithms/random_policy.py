"""
Random策略（Baseline）- 改进版
只在被训练时记录数据，作为对手时保持静默
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import gymnasium as gym
from pathlib import Path

from .base_algorithm import BaseAlgorithm


class RandomPolicy(BaseAlgorithm):
    """
    随机策略（Baseline）
    
    两种工作模式：
    1. 训练模式：运行训练循环 + 记录 TensorBoard 数据
    2. 推理模式：只提供随机动作（作为对手时使用）
    """
    
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        config: Dict[str, Any],
        device: str = "cpu"
    ):
        super().__init__(observation_space, action_space, config, device)
        self.model = self
        self.env = None
        self.num_timesteps = 0
        self._is_training_mode = False  # ← 标记是否在训练模式
        
        print("🎲 Random Baseline initialized")
    
    def create_model(self, env, tensorboard_log: Optional[str] = None, verbose: int = 1):
        """
        创建模型
        
        Args:
            env: 训练环境（如果是 None，说明作为对手使用）
            tensorboard_log: TensorBoard 日志目录（如果是 None，说明作为对手使用）
            verbose: 详细程度
        """
        self.env = env
        self.tensorboard_log = tensorboard_log
        self.verbose = verbose
        self.model = self
        
        # ✅ 判断工作模式
        # 如果 tensorboard_log 不为 None，说明要记录数据（训练模式）
        self._is_training_mode = (tensorboard_log is not None)
        
        if verbose > 0:
            if self._is_training_mode:
                print(f"  ✓ Random policy created (training mode)")
                print(f"  ✓ TensorBoard log: {tensorboard_log}")
            else:
                print(f"  ✓ Random policy created (inference mode - no logging)")
        
        return self
    
    def train(self, env, total_timesteps: int, callback=None, **kwargs):
        """
        运行随机策略
        
        只在训练模式下记录 TensorBoard 数据
        """
        if self.verbose > 0:
            print(f"\n🎲 Running Random baseline...")
            print(f"  Target timesteps: {total_timesteps}")
            print(f"  Training mode: {self._is_training_mode}")
        
        # ========================================
        # 1. 创建 TensorBoard Writer（仅训练模式）
        # ========================================
        writer = None
        if self._is_training_mode and self.tensorboard_log:
            from torch.utils.tensorboard import SummaryWriter
            
            log_dir = Path(self.tensorboard_log)
            log_dir.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir=str(log_dir))
            if self.verbose > 0:
                print(f"  ✓ TensorBoard writer created")
        
        # ========================================
        # 2. 初始化统计
        # ========================================
        obs = env.reset()
        self.num_timesteps = 0
        episode_count = 0
        
        episode_reward = 0.0
        episode_length = 0
        
        all_episode_rewards = []
        all_episode_lengths = []
        
        # ========================================
        # 3. 主循环
        # ========================================
        try:
            while self.num_timesteps < total_timesteps:
                # 采样随机动作
                actions = self.predict(obs, deterministic=False)[0]
                
                # 执行动作
                obs, rewards, dones, infos = env.step(actions)
                
                # 累计统计
                episode_reward += float(rewards[0])
                episode_length += 1
                self.num_timesteps += 1
                
                # ========================================
                # 4. Episode 结束时记录（仅训练模式）
                # ========================================
                if dones[0]:
                    episode_count += 1
                    
                    # 保存历史
                    all_episode_rewards.append(episode_reward)
                    all_episode_lengths.append(episode_length)
                    
                    # ✅ 只在训练模式下记录到 TensorBoard
                    if writer:
                        # 基本指标
                        writer.add_scalar('rollout/ep_rew_mean', episode_reward, self.num_timesteps)
                        writer.add_scalar('rollout/ep_len_mean', episode_length, self.num_timesteps)
                        writer.add_scalar('time/episodes', episode_count, self.num_timesteps)
                        
                        # 滑动平均（最近 100 个 episodes）
                        if len(all_episode_rewards) >= 10:
                            recent_rewards = all_episode_rewards[-100:]
                            recent_lengths = all_episode_lengths[-100:]
                            writer.add_scalar('rollout/ep_rew_mean_100', 
                                            np.mean(recent_rewards), self.num_timesteps)
                            writer.add_scalar('rollout/ep_len_mean_100', 
                                            np.mean(recent_lengths), self.num_timesteps)
                    
                    # 打印进度
                    if self.verbose > 0 and episode_count % 5 == 0:
                        print(f"[Episode {episode_count}] "
                              f"Steps: {self.num_timesteps}/{total_timesteps}, "
                              f"Reward: {episode_reward:.2f}, "
                              f"Length: {episode_length}")
                    
                    # 重置 episode 统计
                    episode_reward = 0.0
                    episode_length = 0
                    obs = env.reset()
        
        finally:
            # ========================================
            # 5. 清理和最终统计（仅训练模式）
            # ========================================
            if writer:
                # 记录最终摘要
                if all_episode_rewards:
                    writer.add_scalar('summary/mean_episode_reward', 
                                    np.mean(all_episode_rewards), self.num_timesteps)
                    writer.add_scalar('summary/std_episode_reward', 
                                    np.std(all_episode_rewards), self.num_timesteps)
                    writer.add_scalar('summary/mean_episode_length', 
                                    np.mean(all_episode_lengths), self.num_timesteps)
                    writer.add_scalar('summary/total_episodes', 
                                    len(all_episode_rewards), self.num_timesteps)
                
                writer.close()
                if self.verbose > 0:
                    print(f"  ✓ TensorBoard writer closed")
        
        # ========================================
        # 6. 打印最终统计
        # ========================================
        if self.verbose > 0:
            print(f"\n✅ Random baseline completed")
            print(f"   Total steps: {self.num_timesteps}")
            print(f"   Total episodes: {len(all_episode_rewards)}")
            if all_episode_rewards:
                print(f"   Mean reward: {np.mean(all_episode_rewards):.2f} ± {np.std(all_episode_rewards):.2f}")
                print(f"   Mean length: {np.mean(all_episode_lengths):.1f}")
    
    def predict(
        self,
        observation: np.ndarray,
        state: Optional[np.ndarray] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        随机采样动作
        
        这个方法会被频繁调用：
        1. 在训练循环中（当 RANDOM 被训练时）
        2. 作为对手时（在 MixedAgentVecEnv 中）
        
        无论哪种情况，都只是返回随机动作，不做任何记录
        """
        action = self.action_space.sample()
        return action, None
    
    def save(self, path: str):
        """保存模型标记"""
        import json
        
        marker_path = f"{path}.json"
        with open(marker_path, 'w', encoding='utf-8') as f:
            json.dump({
                'algorithm': 'RANDOM',
                'note': 'Random baseline - no parameters to save',
                'config': self.config
            }, f, indent=2, ensure_ascii=False)
        
        if self.verbose > 0:
            print(f"  ✓ Random baseline marker saved: {marker_path}")
    
    def load(self, path: str):
        """加载模型（RANDOM 不需要加载参数）"""
        if self.verbose > 0:
            print(f"  ℹ️  Random baseline loaded (no parameters to load)")
        return self
    
    def get_name(self) -> str:
        """获取算法名称"""
        return "RANDOM"