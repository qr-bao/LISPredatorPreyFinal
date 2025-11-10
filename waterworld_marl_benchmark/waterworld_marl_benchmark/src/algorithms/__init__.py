"""
算法模块初始化
提供统一的算法创建接口
"""

from typing import Dict, Any
import gymnasium as gym

from .base_algorithm import BaseAlgorithm
from .ppo_wrapper import PPOWrapper
from .random_policy import RandomPolicy  # ← 使用修正后的RandomPolicy
from .a2c_wrapper import A2CWrapper
from .sac_wrapper import SACWrapper
from .td3_wrapper import TD3Wrapper

# 算法映射表
ALGORITHM_REGISTRY = {
    'PPO': PPOWrapper,
    'RANDOM': RandomPolicy,  # ← 修正后的RandomPolicy
    # 其他算法的包装器可以在这里添加
    'A2C': A2CWrapper,
    'SAC': SACWrapper,
    'TD3': TD3Wrapper,
}


def create_algorithm(
    algo_name: str,
    observation_space: gym.Space,
    action_space: gym.Space,
    config: Dict[str, Any],
    device: str = "auto"
) -> BaseAlgorithm:
    """
    算法工厂方法
    
    Args:
        algo_name: 算法名称（如 'PPO', 'A2C', 'RANDOM'）
        observation_space: 观察空间
        action_space: 动作空间
        config: 算法配置字典
        device: 计算设备
    
    Returns:
        算法实例
    
    Raises:
        ValueError: 如果算法名称未知
    """
    algo_name = algo_name.upper()
    
    if algo_name not in ALGORITHM_REGISTRY:
        available = ', '.join(ALGORITHM_REGISTRY.keys())
        raise ValueError(
            f"未知的算法: {algo_name}\n"
            f"可用的算法: {available}"
        )
    
    # 获取算法类
    algorithm_class = ALGORITHM_REGISTRY[algo_name]
    
    # 创建算法实例
    algorithm = algorithm_class(
        observation_space=observation_space,
        action_space=action_space,
        config=config,
        device=device
    )
    
    return algorithm


# 导出
__all__ = [
    'BaseAlgorithm',
    'PPOWrapper',
    'A2CWrapper',      # ← 恢复
    'SACWrapper',      # ← 恢复
    'TD3Wrapper',      # ← 恢复
    'RandomPolicy',
    'create_algorithm',
    'ALGORITHM_REGISTRY',
]