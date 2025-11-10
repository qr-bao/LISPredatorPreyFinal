"""
回调模块初始化
"""
from stable_baselines3.common.callbacks import CallbackList

from .tensorboard_logger import MultiAgentTensorBoardCallback
from .checkpoint_callback import CheckpointCallback
from .eval_callback import EvalCallback
from .freeze_callback import FreezeCallback
from .progress_callback import ProgressBarCallback
from .episode_stats_callback import EpisodeStatsCallback  # ← 新增

def create_callbacks(
    train_side: str,
    checkpoint_path,
    eval_env,
    config: dict,
    on_freeze=None
) -> CallbackList:
    """创建回调列表"""
    callbacks = []
    
    # ✅ 1. 基础统计回调（始终启用，兼容所有算法）
    episode_stats = EpisodeStatsCallback(verbose=config.get('verbose', 1))
    callbacks.append(episode_stats)
    
    # 2. 多智能体详细回调（可选，需要环境支持自定义 info）
    # 注释掉或只在支持时使用
    # tb_callback = MultiAgentTensorBoardCallback(
    #     train_side=train_side,
    #     verbose=config.get('verbose', 1)
    # )
    # callbacks.append(tb_callback)
    
    # 3. 检查点保存
    if config.get('save_checkpoints', True):
        checkpoint_freq = config.get('checkpoint_freq', 100000)
        if checkpoint_freq > 0:
            checkpoint_callback = CheckpointCallback(
                save_freq=checkpoint_freq,
                save_path=checkpoint_path,
                name_prefix="checkpoint",
                verbose=config.get('verbose', 1)
            )
            callbacks.append(checkpoint_callback)
    
    # 4. 进度条
    if config.get('show_progress', True):
        progress_callback = ProgressBarCallback(
            total_timesteps=config.get('total_timesteps', 1000000),
            verbose=config.get('verbose', 1)
        )
        callbacks.append(progress_callback)
    
    return CallbackList(callbacks)
__all__ = [
    'MultiAgentTensorBoardCallback',
    'CheckpointCallback',
    'EvalCallback',
    'FreezeCallback',
    'ProgressBarCallback',
    'create_callbacks'
]