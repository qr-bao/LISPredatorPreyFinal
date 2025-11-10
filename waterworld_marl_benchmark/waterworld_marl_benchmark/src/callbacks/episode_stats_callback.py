# src/callbacks/episode_stats_callback.py
"""
基础 Episode 统计回调
从 VecMonitor 的 info['episode'] 中提取基本指标
"""
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeStatsCallback(BaseCallback):
    """记录基本的 episode 统计（兼容 VecMonitor）"""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_count = 0
    
    def _on_step(self) -> bool:
        """从 VecMonitor 提供的 info['episode'] 中提取数据"""
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.episode_count += 1
                ep_info = info['episode']
                
                # ✅ 记录基本指标（与 SB3 一致）
                self.logger.record('rollout/ep_rew_mean', ep_info['r'])
                self.logger.record('rollout/ep_len_mean', ep_info['l'])
                self.logger.record('time/episodes', self.episode_count)
                
                # 打印日志
                if self.verbose > 0 and self.episode_count % 10 == 0:
                    print(f"[Episode {self.episode_count}] Reward: {ep_info['r']:.2f}, Length: {ep_info['l']}")
        
        return True