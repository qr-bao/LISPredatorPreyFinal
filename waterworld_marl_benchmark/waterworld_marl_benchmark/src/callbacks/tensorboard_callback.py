"""
TensorBoard 日志回调
"""
from typing import Dict, Any, List
import numpy as np
from collections import defaultdict
from stable_baselines3.common.callbacks import BaseCallback


class MultiAgentTensorBoardCallback(BaseCallback):
    """
    多智能体TensorBoard日志回调
    记录训练过程中的详细指标
    """
    
    def __init__(
        self,
        train_side: str,
        log_freq: int = 1,
        verbose: int = 0
    ):
        super().__init__(verbose)
        self.train_side = train_side
        self.log_freq = log_freq
        
        # Episode统计
        self.current_episode = {
            'rewards': defaultdict(float),
            'steps': 0,
            'train_agents_alive': set(),
            'train_agents_total': 0,
            'food_caught': 0,
            'poison_contacted': 0,
            'predator_catches': 0,
            'prey_caught': 0,
            'foraging_rates': [],
            'escape_rates': [],
            'hunting_rates': [],
            'health_history': defaultdict(list),
            'death_causes': defaultdict(int)
        }
        
        self.episode_count = 0
        self.recent_episode_rewards = []
        self.recent_episode_lengths = []
        self.recent_survival_rates = []
    
    def _on_step(self) -> bool:
        """每步记录"""
        if self.n_calls % self.log_freq != 0:
            return True
        
        infos = self.locals.get('infos', [])
        rewards = self.locals.get('rewards', [])
        
        self._update_episode_stats(infos, rewards)
        
        if self._check_episode_done(infos):
            self._log_episode_end()
            self._reset_episode_stats()
        
        return True
    
    def _update_episode_stats(self, infos: List[Dict], rewards: np.ndarray):
        """更新episode统计"""
        self.current_episode['steps'] += 1
        
        for idx, info in enumerate(infos):
            if not info:
                continue
            
            agent_type = info.get('agent_type', '')
            if agent_type != self.train_side:
                continue
            
            agent_id = f"{self.train_side}_{idx}"
            
            if idx < len(rewards):
                self.current_episode['rewards'][agent_id] += rewards[idx]
            
            if info.get('is_alive', False):
                self.current_episode['train_agents_alive'].add(agent_id)
            else:
                self.current_episode['train_agents_alive'].discard(agent_id)
            
            if self.current_episode['steps'] == 1:
                self.current_episode['train_agents_total'] += 1
            
            # 事件统计
            if info.get('food_caught', False):
                self.current_episode['food_caught'] += 1
            if info.get('poison_contacted', False):
                self.current_episode['poison_contacted'] += 1
            if info.get('predator_catch', False):
                self.current_episode['predator_catches'] += 1
            if info.get('prey_caught', False):
                self.current_episode['prey_caught'] += 1
            
            # 性能指标
            perf = info.get('performance_metrics', {})
            if perf:
                self.current_episode['foraging_rates'].append(perf.get('foraging_rate', 0))
                self.current_episode['escape_rates'].append(perf.get('escape_rate', 0))
                self.current_episode['hunting_rates'].append(perf.get('hunting_rate', 0))
            
            health = info.get('current_health', 0)
            self.current_episode['health_history'][agent_id].append(health)
            
            if not info.get('is_alive', True):
                death_cause = info.get('death_cause', 'unknown')
                if death_cause:
                    self.current_episode['death_causes'][death_cause] += 1
    
    def _check_episode_done(self, infos: List[Dict]) -> bool:
        """检测episode是否结束"""
        for info in infos:
            if not info:
                continue
            
            current_frame = info.get('current_frame', 0)
            max_cycles = info.get('max_cycles', 500)
            
            if current_frame >= max_cycles - 1:
                return True
            
            progress = info.get('episode_progress', 0)
            if progress >= 0.99:
                return True
        
        if self.current_episode['train_agents_total'] > 0:
            if len(self.current_episode['train_agents_alive']) == 0:
                return True
        
        return False
    
    def _log_episode_end(self):
        """记录episode结束时的指标"""
        self.episode_count += 1
        ep = self.current_episode
        
        n_agents = ep['train_agents_total']
        if n_agents == 0:
            return
        
        total_reward = sum(ep['rewards'].values())
        mean_reward = total_reward / n_agents
        episode_length = ep['steps']
        n_survived = len(ep['train_agents_alive'])
        survival_rate = n_survived / n_agents
        
        # 记录到TensorBoard
        self.logger.record(f'train/{self.train_side}/ep_reward_mean', mean_reward)
        self.logger.record(f'train/{self.train_side}/ep_length', episode_length)
        self.logger.record(f'train/{self.train_side}/survival_rate', survival_rate)
        
        # 性能指标
        if ep['foraging_rates']:
            self.logger.record(f'train/{self.train_side}/foraging_rate', 
                             np.mean(ep['foraging_rates']))
        
        if ep['escape_rates']:
            self.logger.record(f'train/{self.train_side}/escape_rate',
                             np.mean(ep['escape_rates']))
        
        if ep['hunting_rates']:
            self.logger.record(f'train/{self.train_side}/hunting_rate',
                             np.mean(ep['hunting_rates']))
        
        # 角色特定指标
        if self.train_side == 'prey':
            self.logger.record(f'train/{self.train_side}/times_caught', ep['prey_caught'])
            self.logger.record(f'train/{self.train_side}/poison_contacts', ep['poison_contacted'])
        else:
            catch_rate = ep['predator_catches'] / n_agents if n_agents > 0 else 0
            self.logger.record(f'train/{self.train_side}/catch_rate', catch_rate)
            self.logger.record(f'train/{self.train_side}/total_catches', ep['predator_catches'])
        
        # 滑动窗口平均
        self.recent_episode_rewards.append(mean_reward)
        self.recent_episode_lengths.append(episode_length)
        self.recent_survival_rates.append(survival_rate)
        
        window_size = 10
        if len(self.recent_episode_rewards) > window_size:
            self.recent_episode_rewards.pop(0)
            self.recent_episode_lengths.pop(0)
            self.recent_survival_rates.pop(0)
        
        if len(self.recent_episode_rewards) >= 5:
            self.logger.record(f'train/{self.train_side}/ep_reward_mean_smooth',
                             np.mean(self.recent_episode_rewards))
        
        self.logger.record('train/episode', self.episode_count)
        
        # 打印日志
        if self.verbose > 0 and self.episode_count % 10 == 0:
            print(f"\n[Episode {self.episode_count}] Reward: {mean_reward:.2f}, "
                  f"Length: {episode_length}, Survival: {survival_rate:.1%}")
    
    def _reset_episode_stats(self):
        """重置episode统计"""
        self.current_episode = {
            'rewards': defaultdict(float),
            'steps': 0,
            'train_agents_alive': set(),
            'train_agents_total': 0,
            'food_caught': 0,
            'poison_contacted': 0,
            'predator_catches': 0,
            'prey_caught': 0,
            'foraging_rates': [],
            'escape_rates': [],
            'hunting_rates': [],
            'health_history': defaultdict(list),
            'death_causes': defaultdict(int)
        }