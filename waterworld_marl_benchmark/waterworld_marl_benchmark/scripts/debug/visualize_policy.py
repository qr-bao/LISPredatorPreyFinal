"""
visualize_policy.py (修复版)
加载训练好的策略并生成可视化视频
修复了视频编解码器兼容性问题
"""

import sys
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional
import cv2
import json
import subprocess
import tempfile
import shutil

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.environment import WaterworldEnvManager, create_training_env
from src.core.opponent_pool import create_opponent_policies
from src.core.agent_manager import AgentManager
from src.algorithms import create_algorithm
from src.utils.config_loader import get_env_config, get_algo_config


def test_available_codecs():
    """
    测试系统支持的视频编解码器
    
    Returns:
        第一个可用的编解码器名称和文件扩展名
    """
    print("\n🔍 测试可用的编解码器...")
    
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # 按优先级排序的编解码器列表
    codecs = [
        ('avc1', '.mp4', 'H.264 (推荐)'),
        ('H264', '.mp4', 'H.264'),
        ('X264', '.mp4', 'x264'),
        ('mp4v', '.mp4', 'MPEG-4'),
        ('XVID', '.avi', 'XVID'),
        ('MJPG', '.avi', 'Motion JPEG'),
    ]
    
    available_codec = None
    
    for codec_name, ext, description in codecs:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            test_path = 'test_codec.tmp'
            writer = cv2.VideoWriter(test_path, fourcc, 30, (640, 480))
            
            if writer.isOpened():
                writer.write(test_frame)
                writer.release()
                
                # 检查文件是否生成且有效
                if Path(test_path).exists() and Path(test_path).stat().st_size > 0:
                    print(f"  ✅ {codec_name:6s} ({description:20s}) - 可用")
                    if available_codec is None:
                        available_codec = (codec_name, ext)
                    Path(test_path).unlink()
                else:
                    print(f"  ❌ {codec_name:6s} ({description:20s}) - 无法写入")
            else:
                print(f"  ❌ {codec_name:6s} ({description:20s}) - 不支持")
        except Exception as e:
            print(f"  ❌ {codec_name:6s} ({description:20s}) - 错误: {e}")
    
    if available_codec:
        print(f"\n✅ 将使用编解码器: {available_codec[0]} (格式: {available_codec[1]})")
    else:
        print("\n⚠️ 警告: 未找到可用的编解码器，将尝试使用 FFmpeg 方案")
    
    return available_codec


def check_ffmpeg_available():
    """检查 FFmpeg 是否可用"""
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False


def save_frames_to_video_ffmpeg(frames, output_path, fps=30):
    """
    使用 FFmpeg 将帧保存为视频（备用方案）
    
    Args:
        frames: 帧列表
        output_path: 输出路径
        fps: 帧率
    
    Returns:
        是否成功
    """
    print(f"\n使用 FFmpeg 方案生成视频...")
    
    if not check_ffmpeg_available():
        print("❌ FFmpeg 未安装或不可用")
        print("   请安装 FFmpeg: https://ffmpeg.org/download.html")
        return False
    
    # 创建临时目录
    temp_dir = Path(tempfile.mkdtemp())
    
    try:
        # 保存所有帧为图片
        print(f"  保存 {len(frames)} 帧到临时目录...")
        for i, frame in enumerate(frames):
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame_path = temp_dir / f"frame_{i:06d}.png"
            cv2.imwrite(str(frame_path), frame_bgr)
            
            if (i + 1) % 100 == 0:
                print(f"    已保存 {i+1}/{len(frames)} 帧")
        
        # 使用 FFmpeg 合成视频
        print(f"  使用 FFmpeg 合成视频...")
        
        # 确保输出路径是 .mp4
        if output_path.suffix != '.mp4':
            output_path = output_path.with_suffix('.mp4')
        
        cmd = [
            'ffmpeg',
            '-framerate', str(fps),
            '-i', str(temp_dir / 'frame_%06d.png'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-preset', 'medium',
            '-crf', '23',
            '-y',  # 覆盖已存在的文件
            str(output_path)
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode == 0:
            print(f"  ✅ FFmpeg 生成成功")
            return True
        else:
            print(f"  ❌ FFmpeg 失败: {result.stderr}")
            return False
        
    except subprocess.TimeoutExpired:
        print("  ❌ FFmpeg 超时")
        return False
    except Exception as e:
        print(f"  ❌ FFmpeg 错误: {e}")
        return False
    finally:
        # 清理临时目录
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def save_frames_to_video_opencv(frames, output_path, fps=30, codec_info=None):
    """
    使用 OpenCV 将帧保存为视频
    
    Args:
        frames: 帧列表
        output_path: 输出路径
        fps: 帧率
        codec_info: (编解码器名称, 文件扩展名) 元组
    
    Returns:
        是否成功
    """
    if len(frames) == 0:
        print("❌ 没有收集到任何帧")
        return False
    
    # 使用提供的编解码器或默认值
    if codec_info:
        codec_name, ext = codec_info
        output_path = output_path.with_suffix(ext)
    else:
        codec_name = 'avc1'
        output_path = output_path.with_suffix('.mp4')
    
    # 确保所有帧尺寸一致
    first_frame = frames[0]
    frame_size = (first_frame.shape[1], first_frame.shape[0])
    
    print(f"\n准备写入视频...")
    print(f"  帧尺寸: {frame_size}")
    print(f"  帧数: {len(frames)}")
    print(f"  编解码器: {codec_name}")
    print(f"  输出格式: {output_path.suffix}")
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*codec_name)
    video_writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        frame_size
    )
    
    # 检查是否成功打开
    if not video_writer.isOpened():
        print(f"❌ 无法创建视频写入器 (编解码器: {codec_name})")
        video_writer.release()
        return False
    
    # 写入所有帧
    print(f"写入视频帧...")
    success_count = 0
    
    for i, frame in enumerate(frames):
        # 确保帧尺寸正确
        if frame.shape[:2] != (frame_size[1], frame_size[0]):
            frame = cv2.resize(frame, frame_size)
        
        # 转换颜色空间
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # 写入帧
        if video_writer.write(frame_bgr):
            success_count += 1
        
        if (i + 1) % 100 == 0:
            print(f"  已写入 {i+1}/{len(frames)} 帧")
    
    video_writer.release()
    
    # 验证视频文件
    if output_path.exists() and output_path.stat().st_size > 0:
        file_size_mb = output_path.stat().st_size / 1024 / 1024
        print(f"✅ 视频已保存: {output_path}")
        print(f"   文件大小: {file_size_mb:.2f} MB")
        print(f"   成功写入: {success_count}/{len(frames)} 帧")
        return True
    else:
        print(f"❌ 视频文件无效或为空")
        return False


def load_trained_policy(model_path: Path, train_side: str, device: str = 'cpu'):
    """
    加载训练好的策略
    
    Args:
        model_path: 模型文件路径
        train_side: 训练方（predator/prey）
        device: 计算设备
    
    Returns:
        加载的策略
    """
    print(f"加载模型: {model_path}")
    
    # 从文件名解析信息
    filename = model_path.stem
    parts = filename.split('_')
    algo_name = parts[0]  # PPO
    
    print(f"  算法: {algo_name}")
    print(f"  训练方: {train_side}")
    
    # 创建一个临时环境获取空间信息
    env_config = get_env_config("waterworld_standard")
    env_manager = WaterworldEnvManager(env_config)
    env_manager.create_env()
    
    obs_space = env_manager.get_observation_space(train_side)
    action_space = env_manager.get_action_space(train_side)
    
    # 加载模型
    policy = AgentManager.load_agent(
        model_path=model_path,
        observation_space=obs_space,
        action_space=action_space,
        device=device
    )
    
    env_manager.close()
    
    print(f"✅ 模型加载成功！\n")
    
    return policy


def create_visualization_env(
    trained_policy,
    train_side: str,
    env_config_name: str = "waterworld_standard",
    opponent_algo: str = "RANDOM"
):
    """
    创建可视化环境
    
    Args:
        trained_policy: 训练好的策略
        train_side: 训练方
        env_config_name: 环境配置名
        opponent_algo: 对手算法
    
    Returns:
        环境和对手策略
    """
    # 加载环境配置
    env_config = get_env_config(env_config_name)
    
    # 修改环境配置以启用渲染
    env_config['environment']['render_mode'] = 'rgb_array'
    
    env_manager = WaterworldEnvManager(env_config)
    
    # 创建对手策略
    opponent_side = 'prey' if train_side == 'predator' else 'predator'
    opponent_config = {
        'type': 'algorithm',
        'side': opponent_side,
        'algorithm': opponent_algo,
        'freeze': True
    }
    
    opponent_policies = create_opponent_policies(
        opponent_config=opponent_config,
        env_manager=env_manager,
        device='cpu'
    )
    
    return env_manager, opponent_policies


def render_episode_to_video(
    model_path: Path,
    train_side: str,
    output_path: Path,
    env_config_name: str = "waterworld_standard",
    opponent_algo: str = "RANDOM",
    n_episodes: int = 3,
    max_steps: int = 1000,
    fps: int = 30,
    show_info: bool = True,
    use_ffmpeg: bool = False
):
    """
    渲染 episode 并保存为视频
    
    Args:
        model_path: 模型路径
        train_side: 训练方
        output_path: 输出视频路径
        env_config_name: 环境配置名
        opponent_algo: 对手算法
        n_episodes: 录制的 episode 数
        max_steps: 每个 episode 最大步数
        fps: 视频帧率
        show_info: 是否在视频上显示信息
        use_ffmpeg: 是否强制使用 FFmpeg
    """
    print(f"\n{'='*70}")
    print(f"🎬 生成可视化视频")
    print(f"{'='*70}")
    print(f"模型路径:   {model_path}")
    print(f"训练方:     {train_side.upper()}")
    print(f"对手:       {opponent_algo}")
    print(f"Episodes:   {n_episodes}")
    print(f"输出路径:   {output_path}")
    print(f"{'='*70}\n")
    
    # 1. 测试编解码器（如果不强制使用 FFmpeg）
    codec_info = None
    if not use_ffmpeg:
        codec_info = test_available_codecs()
        if codec_info is None:
            print("\n⚠️ OpenCV 编解码器不可用，切换到 FFmpeg 方案")
            use_ffmpeg = True
    
    # 2. 加载训练好的策略
    trained_policy = load_trained_policy(model_path, train_side, device='cpu')
    
    # 3. 创建环境
    env_manager, opponent_policies = create_visualization_env(
        trained_policy=trained_policy,
        train_side=train_side,
        env_config_name=env_config_name,
        opponent_algo=opponent_algo
    )
    
    # 4. 获取环境实例
    env = env_manager.env
    
    # 5. 收集所有帧
    all_frames = []
    episode_stats = []
    
    print(f"\n{'='*70}")
    print("开始录制 Episodes")
    print(f"{'='*70}\n")
    
    # 6. 运行 episodes
    for ep in range(n_episodes):
        print(f"📹 录制 Episode {ep+1}/{n_episodes}...")
        
        obs, info = env.reset()
        done = False
        step = 0
        
        episode_reward = 0
        episode_frames = []
        
        # 获取智能体列表
        train_agents = [agent for agent in env.possible_agents if train_side in agent]
        opponent_agents = [agent for agent in env.possible_agents if train_side not in agent]
        
        while not done and step < max_steps:
            # 渲染当前帧
            frame = env.render()
            
            if frame is not None:
                # 如果需要显示信息，添加文本
                if show_info:
                    frame = add_info_overlay(
                        frame,
                        episode=ep + 1,
                        step=step,
                        reward=episode_reward,
                        train_side=train_side,
                        opponent=opponent_algo,
                        n_alive_train=len([a for a in train_agents if a in env.agents]),
                        n_alive_opponent=len([a for a in opponent_agents if a in env.agents])
                    )
                
                episode_frames.append(frame)
            
            # 获取动作
            actions = {}
            
            # 训练智能体的动作
            for agent_id in env.agents:
                if train_side in agent_id:
                    obs_agent = obs.get(agent_id, None)
                    if obs_agent is not None:
                        action, _ = trained_policy.predict(obs_agent, deterministic=True)
                        actions[agent_id] = action
                
                # 对手智能体的动作
                else:
                    policy = opponent_policies.get(agent_id)
                    if policy:
                        obs_agent = obs.get(agent_id, None)
                        if obs_agent is not None:
                            action, _ = policy.predict(obs_agent, deterministic=False)
                            actions[agent_id] = action
            
            # 执行动作
            obs, rewards, terminations, truncations, infos = env.step(actions)
            
            # 累积奖励（训练智能体）
            for agent_id in train_agents:
                if agent_id in rewards:
                    episode_reward += rewards[agent_id]
            
            step += 1
            
            # 检查是否结束
            if len(env.agents) == 0:
                done = True
        
        # 保存 episode 统计
        episode_stats.append({
            'episode': ep + 1,
            'steps': step,
            'total_reward': episode_reward,
            'avg_reward_per_step': episode_reward / step if step > 0 else 0,
            'frames': len(episode_frames)
        })
        
        print(f"  ✅ 步数: {step}, 总奖励: {episode_reward:.2f}, 帧数: {len(episode_frames)}")
        
        # 添加到总帧列表
        all_frames.extend(episode_frames)
    
    print(f"\n{'='*70}")
    print(f"📊 录制完成，共收集 {len(all_frames)} 帧")
    print(f"{'='*70}\n")
    
    # 7. 保存视频
    success = False
    
    if use_ffmpeg:
        success = save_frames_to_video_ffmpeg(all_frames, output_path, fps)
    else:
        success = save_frames_to_video_opencv(all_frames, output_path, fps, codec_info)
    
    # 如果 OpenCV 失败，尝试 FFmpeg
    if not success and not use_ffmpeg:
        print("\n⚠️ OpenCV 方案失败，尝试使用 FFmpeg...")
        success = save_frames_to_video_ffmpeg(all_frames, output_path, fps)
    
    if not success:
        print("\n❌ 所有视频生成方案都失败了")
        print("建议：")
        print("  1. 检查 OpenCV 安装: pip install opencv-python")
        print("  2. 安装 FFmpeg: https://ffmpeg.org/download.html")
        print("  3. 尝试更新 OpenCV: pip install --upgrade opencv-python")
        return False
    
    # 8. 保存统计信息
    stats_path = output_path.with_suffix('.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model_path': str(model_path),
            'train_side': train_side,
            'opponent_algo': opponent_algo,
            'env_config': env_config_name,
            'n_episodes': n_episodes,
            'fps': fps,
            'episode_stats': episode_stats,
            'total_frames': len(all_frames),
            'video_path': str(output_path),
            'method': 'ffmpeg' if use_ffmpeg else 'opencv'
        }, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 统计信息已保存: {stats_path}\n")
    
    # 9. 清理
    env_manager.close()
    
    # 10. 打印汇总
    print(f"\n{'='*70}")
    print("📈 录制汇总:")
    print(f"{'='*70}")
    for stat in episode_stats:
        print(f"  Episode {stat['episode']}: "
              f"{stat['steps']} 步, "
              f"总奖励 {stat['total_reward']:+.2f}, "
              f"平均奖励 {stat['avg_reward_per_step']:+.3f}, "
              f"{stat['frames']} 帧")
    print(f"{'='*70}\n")
    
    return True


def add_info_overlay(
    frame: np.ndarray,
    episode: int,
    step: int,
    reward: float,
    train_side: str,
    opponent: str,
    n_alive_train: int,
    n_alive_opponent: int
) -> np.ndarray:
    """
    在帧上添加信息覆盖层
    
    Args:
        frame: 原始帧
        episode: episode 编号
        step: 当前步数
        reward: 累积奖励
        train_side: 训练方
        opponent: 对手算法
        n_alive_train: 训练方存活数
        n_alive_opponent: 对手存活数
    
    Returns:
        添加了信息的帧
    """
    # 复制帧以避免修改原始数据
    frame = frame.copy()
    
    # 设置文本参数
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    color = (255, 255, 255)  # 白色
    bg_color = (0, 0, 0)      # 黑色背景
    
    # 准备文本
    texts = [
        f"Episode: {episode}  Step: {step}",
        f"Trained: {train_side.upper()} ({n_alive_train} alive)",
        f"Opponent: {opponent} ({n_alive_opponent} alive)",
        f"Reward: {reward:+.2f}"
    ]
    
    # 计算文本位置
    y_offset = 20
    x_offset = 10
    
    for i, text in enumerate(texts):
        y = y_offset + i * 25
        
        # 获取文本大小
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )
        
        # 绘制背景矩形
        cv2.rectangle(
            frame,
            (x_offset - 5, y - text_height - 5),
            (x_offset + text_width + 5, y + baseline + 5),
            bg_color,
            -1
        )
        
        # 绘制文本
        cv2.putText(
            frame,
            text,
            (x_offset, y),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )
    
    return frame


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='策略可视化脚本 (修复版)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本用法
  python visualize_policy.py --model models/PPO_predator.zip --side predator
  
  # 指定对手和输出路径
  python visualize_policy.py --model models/PPO_predator.zip --side predator \\
      --opponent RANDOM --output videos/my_video.mp4
  
  # 强制使用 FFmpeg
  python visualize_policy.py --model models/PPO_predator.zip --side predator \\
      --use-ffmpeg
  
  # 测试编解码器
  python visualize_policy.py --test-codecs
        """
    )
    
    parser.add_argument('--model', type=str,
                        help='训练好的模型路径')
    parser.add_argument('--side', type=str,
                        choices=['predator', 'prey'],
                        help='训练方')
    parser.add_argument('--opponent', type=str, default='RANDOM',
                        help='对手算法 (默认: RANDOM)')
    parser.add_argument('--env', type=str, default='waterworld_standard',
                        help='环境配置名称 (默认: waterworld_standard)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出视频路径 (默认: 自动生成)')
    parser.add_argument('--episodes', type=int, default=3,
                        help='录制的 episode 数 (默认: 3)')
    parser.add_argument('--max-steps', type=int, default=1000,
                        help='每个 episode 最大步数 (默认: 1000)')
    parser.add_argument('--fps', type=int, default=30,
                        help='视频帧率 (默认: 30)')
    parser.add_argument('--no-info', action='store_true',
                        help='不显示信息覆盖层')
    parser.add_argument('--use-ffmpeg', action='store_true',
                        help='强制使用 FFmpeg 生成视频')
    parser.add_argument('--test-codecs', action='store_true',
                        help='仅测试可用的编解码器')
    
    args = parser.parse_args()
    
    # 如果只是测试编解码器
    if args.test_codecs:
        test_available_codecs()
        print("\nFFmpeg 状态:")
        if check_ffmpeg_available():
            print("  ✅ FFmpeg 可用")
        else:
            print("  ❌ FFmpeg 不可用")
        return 0
    
    # 检查必需参数
    if not args.model or not args.side:
        parser.print_help()
        print("\n❌ 错误: --model 和 --side 是必需参数")
        return 1
    
    # 检查模型文件
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ 模型文件不存在: {model_path}")
        return 1
    
    # 生成输出路径
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = model_path.stem
        output_dir = Path("visualization_outputs")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{model_name}_{timestamp}.mp4"
    else:
        output_path = Path(args.output)
    
    # 创建输出目录
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        success = render_episode_to_video(
            model_path=model_path,
            train_side=args.side,
            output_path=output_path,
            env_config_name=args.env,
            opponent_algo=args.opponent,
            n_episodes=args.episodes,
            max_steps=args.max_steps,
            fps=args.fps,
            show_info=not args.no_info,
            use_ffmpeg=args.use_ffmpeg
        )
        
        if success:
            print(f"\n🎉 完成！视频已保存到: {output_path}")
            print(f"\n💡 提示:")
            print(f"   - 可以使用 VLC、Windows Media Player 或其他播放器打开")
            print(f"   - 统计信息保存在: {output_path.with_suffix('.json')}")
            return 0
        else:
            return 1
    
    except Exception as e:
        print(f"\n❌ 生成视频失败: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())