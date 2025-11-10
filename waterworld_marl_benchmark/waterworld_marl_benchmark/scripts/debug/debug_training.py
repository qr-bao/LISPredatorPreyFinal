"""
增强版自定义TensorBoard日志回调
适配你的自定义 Waterworld 环境的 info 格式
"""

from typing import Dict, Any, Optional, List
import numpy as np
from collections import defaultdict
from stable_baselines3.common.callbacks import BaseCallback


class MultiAgentTensorBoardCallback(BaseCallback):
    """
    多智能体TensorBoard日志回调
    
    适配环境 info 格式:
    {
        'current_health': float,
        'is_alive': bool,
        'max_cycles': int,
        'current_frame': int,
        'episode_progress': float,
        'food_caught': bool,
        'food_touched': bool,
        'poison_contacted': bool,
        'predator_catch': bool,
        'prey_caught': bool,
        'death_cause': str | None,
        'agent_type': str,
        'algorithm': str,
        'performance_metrics': {
            'foraging_rate': float,
            'escape_rate': float,
            'hunting_rate': float,
            'DESR': float,  # Dynamic Evasion Success Rate
            'MDSD': float   # Mean Distance to Safest Direction
        }
    }
    """
    
    def __init__(
        self,
        train_side: str,
        log_freq: int = 1,  # 每多少步记录一次
        verbose: int = 0
    ):
        """
        初始化回调
        
        Args:
            train_side: 训练方（predator/prey）
            log_freq: 日志记录频率
            verbose: 详细程度
        """
        super().__init__(verbose)
        self.train_side = train_side
        self.log_freq = log_freq
        
        # Episode 级别的累积统计
        self.current_episode = {
            'rewards': defaultdict(float),       # {agent_id: cumulative_reward}
            'steps': 0,
            'train_agents_alive': set(),         # 当前存活的训练方智能体
            'train_agents_total': 0,             # 训练方智能体总数
            
            # 事件计数
            'food_caught': 0,
            'poison_contacted': 0,
            'predator_catches': 0,
            'prey_caught': 0,
            
            # 性能指标累积（用于计算平均值）
            'foraging_rates': [],
            'escape_rates': [],
            'hunting_rates': [],
            'DESR_values': [],
            'MDSD_values': [],
            
            # 健康值跟踪
            'health_history': defaultdict(list),
            
            # 死亡统计
            'death_causes': defaultdict(int)
        }
        
        # 用于检测 episode 是否结束
        self.last_step_count = 0
        self.episode_count = 0
        
        # 滑动窗口统计（用于平滑曲线）
        self.recent_episode_rewards = []
        self.recent_episode_lengths = []
        self.recent_survival_rates = []
        
        # 警告标志
        self.warned_missing_metrics = set()
    
    def _on_step(self) -> bool:
        """每步调用"""
        # 只在指定频率记录
        if self.n_calls % self.log_freq != 0:
            return True
        
        # 获取当前信息
        infos = self.locals.get('infos', [])
        rewards = self.locals.get('rewards', [])
        
        # 更新 episode 统计
        self._update_episode_stats(infos, rewards)
        
        # 检测 episode 是否结束
        if self._check_episode_done(infos):
            self._log_episode_end()
            self._reset_episode_stats()
        
        return True
    
    def _update_episode_stats(self, infos: List[Dict], rewards: np.ndarray):
        """更新当前 episode 的统计"""
        self.current_episode['steps'] += 1
        
        # 遍历所有智能体的 info
        for idx, info in enumerate(infos):
            if not info:
                continue
            
            # 只处理训练方的智能体
            agent_type = info.get('agent_type', '')
            if agent_type != self.train_side:
                continue
            
            # 生成伪 agent_id（因为 VecEnv 只给索引）
            agent_id = f"{self.train_side}_{idx}"
            
            # 累积奖励
            if idx < len(rewards):
                self.current_episode['rewards'][agent_id] += rewards[idx]
            
            # 跟踪存活状态
            if info.get('is_alive', False):
                self.current_episode['train_agents_alive'].add(agent_id)
            else:
                self.current_episode['train_agents_alive'].discard(agent_id)
            
            # 统计总数（首次出现时计数）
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
                self.current_episode['DESR_values'].append(perf.get('DESR', 0))
                self.current_episode['MDSD_values'].append(perf.get('MDSD', 0))
            
            # 健康值历史
            health = info.get('current_health', 0)
            self.current_episode['health_history'][agent_id].append(health)
            
            # 死亡原因
            if not info.get('is_alive', True):
                death_cause = info.get('death_cause', 'unknown')
                if death_cause:
                    self.current_episode['death_causes'][death_cause] += 1
    
    def _check_episode_done(self, infos: List[Dict]) -> bool:
        """
        检测 episode 是否结束
        
        策略：检查是否达到 max_cycles 或所有智能体都死亡
        """
        for info in infos:
            if not info:
                continue
            
            # 检查是否达到最大步数
            current_frame = info.get('current_frame', 0)
            max_cycles = info.get('max_cycles', 500)
            
            if current_frame >= max_cycles - 1:
                return True
            
            # 检查 episode_progress（如果接近1.0说明快结束）
            progress = info.get('episode_progress', 0)
            if progress >= 0.99:
                return True
        
        # 检查是否所有训练方智能体都死亡
        if self.current_episode['train_agents_total'] > 0:
            if len(self.current_episode['train_agents_alive']) == 0:
                return True
        
        return False
    
    def _log_episode_end(self):
        """记录 episode 结束时的指标"""
        self.episode_count += 1
        ep = self.current_episode
        
        # 计算基本指标
        n_agents = ep['train_agents_total']
        if n_agents == 0:
            return  # 没有训练方智能体，跳过
        
        # 平均奖励
        total_reward = sum(ep['rewards'].values())
        mean_reward = total_reward / n_agents
        
        # Episode 长度
        episode_length = ep['steps']
        
        # 存活率
        n_survived = len(ep['train_agents_alive'])
        survival_rate = n_survived / n_agents
        
        # ================================================================
        # 记录到 TensorBoard（使用分组）
        # ================================================================
        
        # 1. 基本指标
        self.logger.record(f'train/{self.train_side}/ep_reward_mean', mean_reward)
        self.logger.record(f'train/{self.train_side}/ep_length', episode_length)
        self.logger.record(f'train/{self.train_side}/survival_rate', survival_rate)
        
        # 2. 性能指标（平均值）
        if ep['foraging_rates']:
            self.logger.record(
                f'train/{self.train_side}/foraging_rate',
                np.mean(ep['foraging_rates'])
            )
        
        if ep['escape_rates']:
            self.logger.record(
                f'train/{self.train_side}/escape_rate',
                np.mean(ep['escape_rates'])
            )
        
        if ep['hunting_rates']:
            self.logger.record(
                f'train/{self.train_side}/hunting_rate',
                np.mean(ep['hunting_rates'])
            )
        
        if ep['DESR_values']:
            self.logger.record(
                f'train/{self.train_side}/DESR',
                np.mean(ep['DESR_values'])
            )
        
        if ep['MDSD_values']:
            self.logger.record(
                f'train/{self.train_side}/MDSD',
                np.mean(ep['MDSD_values'])
            )
        
        # 3. 角色特定指标
        if self.train_side == 'prey':
            # Prey: 关注生存和逃脱
            self.logger.record(
                f'train/{self.train_side}/escape_success',
                survival_rate
            )
            self.logger.record(
                f'train/{self.train_side}/avg_lifespan',
                episode_length * survival_rate
            )
            self.logger.record(
                f'train/{self.train_side}/times_caught',
                ep['prey_caught']
            )
            self.logger.record(
                f'train/{self.train_side}/poison_contacts',
                ep['poison_contacted']
            )
        
        else:  # predator
            # Predator: 关注捕获
            catch_rate = ep['predator_catches'] / n_agents if n_agents > 0 else 0
            self.logger.record(
                f'train/{self.train_side}/catch_rate',
                catch_rate
            )
            self.logger.record(
                f'train/{self.train_side}/total_catches',
                ep['predator_catches']
            )
            self.logger.record(
                f'train/{self.train_side}/catches_per_agent',
                ep['predator_catches'] / n_agents
            )
        
        # 4. 事件统计
        self.logger.record(
            f'train/{self.train_side}/food_caught',
            ep['food_caught']
        )
        
        # 5. 死亡统计
        if ep['death_causes']:
            for cause, count in ep['death_causes'].items():
                self.logger.record(
                    f'train/{self.train_side}/deaths/{cause}',
                    count
                )
        
        # 6. 健康值统计
        if ep['health_history']:
            all_health = []
            for agent_health_list in ep['health_history'].values():
                all_health.extend(agent_health_list)
            
            if all_health:
                self.logger.record(
                    f'train/{self.train_side}/avg_health',
                    np.mean(all_health)
                )
                self.logger.record(
                    f'train/{self.train_side}/min_health',
                    np.min(all_health)
                )
        
        # 7. 滑动窗口平均（用于平滑曲线）
        self.recent_episode_rewards.append(mean_reward)
        self.recent_episode_lengths.append(episode_length)
        self.recent_survival_rates.append(survival_rate)
        
        # 保持窗口大小为 10
        window_size = 10
        if len(self.recent_episode_rewards) > window_size:
            self.recent_episode_rewards.pop(0)
            self.recent_episode_lengths.pop(0)
            self.recent_survival_rates.pop(0)
        
        # 记录滑动平均
        if len(self.recent_episode_rewards) >= 5:
            self.logger.record(
                f'train/{self.train_side}/ep_reward_mean_smooth',
                np.mean(self.recent_episode_rewards)
            )
            self.logger.record(
                f'train/{self.train_side}/survival_rate_smooth',
                np.mean(self.recent_survival_rates)
            )
        
        # 8. Episode 计数
        self.logger.record('train/episode', self.episode_count)
        
        # 9. 详细日志（可选）
        if self.verbose > 0 and self.episode_count % 10 == 0:
            print(f"\n[Episode {self.episode_count}]")
            print(f"  Reward: {mean_reward:.2f}")
            print(f"  Length: {episode_length}")
            print(f"  Survival: {survival_rate:.1%}")
            if self.train_side == 'prey':
                print(f"  Escape Rate: {np.mean(ep['escape_rates']):.3f}")
            else:
                print(f"  Catch Rate: {ep['predator_catches']/n_agents:.1%}")
    
    def _reset_episode_stats(self):
        """重置 episode 统计"""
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
            'DESR_values': [],
            'MDSD_values': [],
            'health_history': defaultdict(list),
            'death_causes': defaultdict(int)
        }
    
    def _on_training_end(self) -> None:
        """训练结束时调用"""
        if self.episode_count > 0:
            # 记录汇总统计
            self.logger.record('summary/total_episodes', self.episode_count)
            
            if self.recent_episode_rewards:
                self.logger.record(
                    'summary/mean_episode_reward',
                    np.mean(self.recent_episode_rewards)
                )
            
            if self.recent_survival_rates:
                self.logger.record(
                    'summary/mean_survival_rate',
                    np.mean(self.recent_survival_rates)
                )
            
            if self.verbose > 0:
                print("\n" + "="*70)
                print("训练摘要")
                print("="*70)
                print(f"总 Episodes: {self.episode_count}")
                if self.recent_episode_rewards:
                    print(f"平均奖励: {np.mean(self.recent_episode_rewards):.2f}")
                if self.recent_survival_rates:
                    print(f"平均生存率: {np.mean(self.recent_survival_rates):.1%}")
                print("="*70)