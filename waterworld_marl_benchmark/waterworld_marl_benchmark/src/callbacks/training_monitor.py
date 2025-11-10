"""
训练过程监控回调
记录每个episode的return
"""

from stable_baselines3.common.callbacks import BaseCallback
import numpy as np


class TrainingMonitorCallback(BaseCallback):
    """监控训练过程中的episode returns"""
    
    def __init__(self, verbose=1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_ep_reward = 0
        self.current_ep_length = 0
    
    def _on_step(self):
        # 累积当前episode的奖励
        self.current_ep_reward += self.locals['rewards'][0]
        self.current_ep_length += 1
        
        # Episode结束时记录
        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_ep_reward)
            self.episode_lengths.append(self.current_ep_length)
            
            # 写入TensorBoard
            self.logger.record('rollout/ep_rew_mean', self.current_ep_reward)
            self.logger.record('rollout/ep_len_mean', self.current_ep_length)
            
            # 每10个episode打印统计
            if len(self.episode_rewards) % 10 == 0:
                recent_rewards = self.episode_rewards[-10:]
                if self.verbose > 0:
                    print(f"\nEpisode {len(self.episode_rewards)}:")
                    print(f"  Avg Reward (last 10): {np.mean(recent_rewards):.2f}")
                    print(f"  Avg Length (last 10): {np.mean(self.episode_lengths[-10:]):.0f}")
            
            # 重置计数器
            self.current_ep_reward = 0
            self.current_ep_length = 0
        
        return True