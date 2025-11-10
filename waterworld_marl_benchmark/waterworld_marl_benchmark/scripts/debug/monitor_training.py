"""
实时训练监控工具
在训练过程中实时显示关键指标
"""

import sys
from pathlib import Path
import time
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3.common.callbacks import BaseCallback


class RealTimeMonitorCallback(BaseCallback):
    """实时监控回调 - 显示关键训练指标"""
    
    def __init__(self, window_size: int = 100, update_freq: int = 10):
        super().__init__()
        self.window_size = window_size
        self.update_freq = update_freq
        
        # 数据缓存
        self.episode_rewards = deque(maxlen=window_size)
        self.episode_lengths = deque(maxlen=window_size)
        self.timesteps = deque(maxlen=window_size)
        
        # 统计
        self.total_episodes = 0
        self.start_time = None
        self.last_print_step = 0
        
    def _on_training_start(self):
        self.start_time = time.time()
        print("\n" + "="*80)
        print("🚀 训练开始 - 实时监控")
        print("="*80)
        print(f"{'步数':<10} {'Episode':<10} {'平均奖励':<15} {'奖励范围':<20} {'Episode长度':<15} {'速度':<10}")
        print("-"*80)
    
    def _on_step(self):
        # 检查是否有episode结束
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                ep_reward = info['episode']['r']
                ep_length = info['episode']['l']
                
                self.episode_rewards.append(ep_reward)
                self.episode_lengths.append(ep_length)
                self.timesteps.append(self.num_timesteps)
                self.total_episodes += 1
        
        # 定期打印统计
        if self.num_timesteps - self.last_print_step >= self.update_freq:
            self.last_print_step = self.num_timesteps
            
            if len(self.episode_rewards) > 0:
                mean_reward = np.mean(self.episode_rewards)
                min_reward = np.min(self.episode_rewards)
                max_reward = np.max(self.episode_rewards)
                mean_length = np.mean(self.episode_lengths)
                
                # 计算速度（steps/sec）
                elapsed = time.time() - self.start_time
                speed = self.num_timesteps / elapsed if elapsed > 0 else 0
                
                print(f"{self.num_timesteps:<10} "
                      f"{self.total_episodes:<10} "
                      f"{mean_reward:<15.2f} "
                      f"[{min_reward:.1f}, {max_reward:.1f}]"
                      f"{' ':<5}"
                      f"{mean_length:<15.0f} "
                      f"{speed:<10.1f}")
        
        return True
    
    def _on_training_end(self):
        elapsed = time.time() - self.start_time
        print("\n" + "="*80)
        print("✅ 训练完成")
        print("="*80)
        print(f"总步数: {self.num_timesteps:,}")
        print(f"总Episodes: {self.total_episodes}")
        print(f"总耗时: {elapsed/60:.1f} 分钟")
        print(f"平均速度: {self.num_timesteps/elapsed:.1f} steps/sec")
        
        if len(self.episode_rewards) > 0:
            print(f"\n最终性能:")
            print(f"  平均奖励: {np.mean(self.episode_rewards):.2f}")
            print(f"  最佳奖励: {np.max(self.episode_rewards):.2f}")
            print(f"  平均长度: {np.mean(self.episode_lengths):.0f}")
        print("="*80 + "\n")


class LivePlotCallback(BaseCallback):
    """实时绘图回调 - 动态显示训练曲线"""
    
    def __init__(self, plot_freq: int = 1000):
        super().__init__()
        self.plot_freq = plot_freq
        
        # 数据
        self.rewards = []
        self.lengths = []
        self.steps = []
        
        # 图表
        self.fig = None
        self.ax1 = None
        self.ax2 = None
        
    def _on_training_start(self):
        # 创建图表
        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.fig.suptitle('训练实时监控', fontsize=16)
        
    def _on_step(self):
        # 收集数据
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.rewards.append(info['episode']['r'])
                self.lengths.append(info['episode']['l'])
                self.steps.append(self.num_timesteps)
        
        # 定期更新图表
        if self.num_timesteps % self.plot_freq == 0 and len(self.rewards) > 0:
            self._update_plot()
        
        return True
    
    def _update_plot(self):
        # 清空画布
        self.ax1.clear()
        self.ax2.clear()
        
        # 绘制奖励曲线
        self.ax1.plot(self.steps, self.rewards, alpha=0.3, color='blue', label='Episode Reward')
        
        # 计算滑动平均
        if len(self.rewards) >= 20:
            window = 20
            smoothed = np.convolve(self.rewards, np.ones(window)/window, mode='valid')
            self.ax1.plot(self.steps[window-1:], smoothed, color='red', linewidth=2, label=f'MA({window})')
        
        self.ax1.set_xlabel('Steps')
        self.ax1.set_ylabel('Reward')
        self.ax1.set_title('Episode Reward Over Time')
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)
        
        # 绘制长度曲线
        self.ax2.plot(self.steps, self.lengths, alpha=0.3, color='green', label='Episode Length')
        
        if len(self.lengths) >= 20:
            window = 20
            smoothed = np.convolve(self.lengths, np.ones(window)/window, mode='valid')
            self.ax2.plot(self.steps[window-1:], smoothed, color='orange', linewidth=2, label=f'MA({window})')
        
        self.ax2.set_xlabel('Steps')
        self.ax2.set_ylabel('Length')
        self.ax2.set_title('Episode Length Over Time')
        self.ax2.legend()
        self.ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.pause(0.01)
    
    def _on_training_end(self):
        plt.ioff()
        # 保存最终图表
        save_path = Path("debug_outputs/current/training_curves.png")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 训练曲线已保存: {save_path}")
        plt.close()