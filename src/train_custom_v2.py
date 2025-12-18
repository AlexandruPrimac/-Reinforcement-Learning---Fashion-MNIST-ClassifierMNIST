from custom_env_wrapper import CustomRewardWrapper
from utils import load_config, ensure_dir
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
import os


def train_custom_v2(cfg_path="config/config_custom_v2.yaml"):
    """Train DQN with custom300k reward v2 (lighter penalties)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir if os.path.exists(os.path.join(script_dir, 'config')) else os.path.dirname(script_dir)
    
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(project_root, cfg_path)
    
    cfg = load_config(cfg_path)
    
    print(f"Training DQN with CUSTOM REWARD V2 (lighter penalties) on {cfg['environment']}")
    print(f"Custom reward weights: {cfg.get('reward_weights', {})}")
    print(f"Project root: {project_root}\n")
    
    for trial in range(cfg['num_trials']):
        print(f"{'='*60}")
        print(f"Starting Trial {trial + 1}/{cfg['num_trials']}")
        print(f"{'='*60}\n")
        
        base_env = gym.make(cfg['environment'])
        env = CustomRewardWrapper(base_env, cfg)
        
        log_dir = os.path.join(project_root, f"logs/custom_v2/DQN_trial{trial + 1}/")
        checkpoint_dir = os.path.join(project_root, f"logs/custom_v2/DQN_trial{trial + 1}/checkpoints/")
        results_dir = os.path.join(project_root, "results/custom_v2/")
        
        ensure_dir(log_dir)
        ensure_dir(checkpoint_dir)
        ensure_dir(results_dir)
        
        model = DQN("MlpPolicy", env, verbose=1, tensorboard_log=log_dir)
        checkpoint_callback = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=checkpoint_dir,
            name_prefix="DQN_custom_v2"
        )
        
        model.learn(total_timesteps=cfg["timesteps"], callback=checkpoint_callback, progress_bar=True)
        
        model_path = os.path.join(results_dir, f"DQN_custom_v2_trial{trial + 1}")
        model.save(model_path)
        print(f"\nModel saved to: {model_path}")
        env.close()
    
    print(f"\n{'='*60}")
    print(f"Custom v2 training completed!")
    print(f"{'='*60}")


if __name__ == '__main__':
    train_custom_v2()
