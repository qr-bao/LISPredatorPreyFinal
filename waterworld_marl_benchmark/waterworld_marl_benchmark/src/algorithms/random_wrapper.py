"""Random baseline 算法包装器 - 用于对比基准"""
import numpy as np
from typing import Dict, Any, Optional
from .base_algorithm import BaseAlgorithm


class RandomWrapper(BaseAlgorithm):
    """
    Random 策略包装器
    不进行训练，只进行随机动作采样，用作baseline
    """
    
    def __init__(self, env, config: Dict[str, Any]):
        """
        初始化 Random 算法
        
        Args:
            env: 环境实例
            config: 算法配置字典
        """
        super().__init__(env, config)
        self.action_space = env.action_space
        
        # Random 不需要训练，但为了兼容训练流程，设置一些参数
        self.learning_rate = 0.0
        self.n_steps = config.get('n_steps', 2048)
        self.batch_size = config.get('batch_size', 64)
        
        print("🎲 Random Baseline initialized (no training required)")
    
    def learn(self, total_timesteps: int, **kwargs) -> 'RandomWrapper':
        """
        Random 不需要学习，但为了兼容训练接口保留此方法
        
        Args:
            total_timesteps: 总时间步数（会被忽略）
            **kwargs: 其他参数（回调等）
        
        Returns:
            self
        """
        callback = kwargs.get('callback', None)
        
        # 如果有回调，触发训练开始
        if callback:
            callback.on_training_start(locals(), globals())
        
        # Random agent 不需要真正的训练
        # 但为了记录指标，我们进行一些评估回合
        eval_episodes = kwargs.get('eval_episodes', 100)
        
        print(f"🎲 Running {eval_episodes} evaluation episodes for Random baseline...")
        
        for episode in range(eval_episodes):
            obs = self.env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action = self.predict(obs)[0]
                obs, reward, done, info = self.env.step(action)
                episode_reward += reward
                episode_length += 1
            
            # 如果有回调，记录这个episode的数据
            if callback:
                # 模拟训练步数（用于记录）
                timestep = episode * self.n_steps
                callback.on_step()
                
                # 记录指标
                if hasattr(callback, 'logger'):
                    callback.logger.record('rollout/ep_rew_mean', episode_reward)
                    callback.logger.record('rollout/ep_len_mean', episode_length)
                    callback.logger.record('time/total_timesteps', timestep)
            
            if (episode + 1) % 10 == 0:
                print(f"  Episode {episode + 1}/{eval_episodes} completed")
        
        # 触发训练结束
        if callback:
            callback.on_training_end()
        
        print("✅ Random baseline evaluation completed")
        return self
    
    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        """
        随机预测动作
        
        Args:
            observation: 观察（未使用）
            state: 状态（未使用）
            episode_start: 是否是episode开始（未使用）
            deterministic: 是否确定性（未使用）
        
        Returns:
            action, state
        """
        action = self.action_space.sample()
        return action, None
    
    def save(self, path: str) -> None:
        """
        保存模型（Random不需要保存，但保留接口兼容性）
        
        Args:
            path: 保存路径
        """
        # Random agent 不需要保存参数
        # 只创建一个标记文件表示这是random agent
        import json
        from pathlib import Path
        
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(f"{path}_random.json", 'w') as f:
            json.dump({
                'algorithm': 'random',
                'note': 'Random baseline - no parameters to save'
            }, f, indent=2)
        
        print(f"✅ Random baseline marker saved to {path}_random.json")
    
    def load(self, path: str) -> 'RandomWrapper':
        """
        加载模型（Random不需要加载，但保留接口兼容性）
        
        Args:
            path: 加载路径
        
        Returns:
            self
        """
        print("🎲 Random baseline loaded (no parameters to load)")
        return self
    
    def get_parameters(self) -> Dict[str, Any]:
        """返回算法参数（Random没有参数）"""
        return {
            'algorithm': 'random',
            'action_space': str(self.action_space)
        }
    
    def set_parameters(self, params: Dict[str, Any]) -> None:
        """设置算法参数（Random不需要设置）"""
        pass