"""
train_extension.py

Purpose:
--------
Train a Deep Reinforcement Learning (DRL) agent using a DIFFERENT algorithm
than the baseline, while keeping the CUSTOM reward function.

This script implements the "extension" part of the project, where we:
- Keep the same environment and custom300k reward
- Change the DRL algorithm (e.g., DQN → PPO)
- Run multiple trials for robustness
- Compare performance against the baseline algorithm

This allows us to study the impact of algorithm choice on learning behavior
under the same reward structure.
"""

from custom_env_wrapper import CustomRewardWrapper
from utils import load_config, ensure_dir
import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
import os


def train_extension(cfg_path="config/config_extension.yaml"):
    """
    Train a different DRL algorithm with custom300k reward function.
    This compares a different algorithm (e.g., PPO) with the baseline algorithm (e.g., DQN).
    Runs multiple trials for robustness.
    """
    # Get the project root directory (parent of src if we're in src/)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir if os.path.exists(os.path.join(script_dir, 'config')) else os.path.dirname(script_dir)

    # Make config path absolute
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(project_root, cfg_path)

    cfg = load_config(cfg_path)

    # Map algorithm names to classes
    algo_map = {
        "DQN": DQN,
        "PPO": PPO,
        "A2C": A2C,
        "SAC": SAC
    }

    # Get the algorithm class
    algo_class = algo_map.get(cfg['algorithm'])
    if algo_class is None:
        raise ValueError(f"Algorithm {cfg['algorithm']} not supported. Choose from {list(algo_map.keys())}")

    print(
        f"Training {cfg['algorithm']} (EXTENSION) with CUSTOM REWARD on {cfg['environment']} for {cfg['num_trials']} trials")
    print(f"Total timesteps per trial: {cfg['timesteps']}")
    print(f"Custom reward weights: {cfg.get('reward_weights', {})}")
    print(f"Project root: {project_root}")

    for trial in range(cfg['num_trials']):
        print(f"\n{'=' * 60}")
        print(f"Starting Trial {trial + 1}/{cfg['num_trials']}")
        print(f"{'=' * 60}\n")

        # Create environment with custom300k reward wrapper
        base_env = gym.make(cfg['environment'])
        env = CustomRewardWrapper(base_env, cfg)

        # Create directories for this trial (relative to project root)
        log_dir = os.path.join(project_root, f"logs/extension/{cfg['algorithm']}_trial{trial + 1}/")
        checkpoint_dir = os.path.join(project_root, f"logs/extension/{cfg['algorithm']}_trial{trial + 1}/checkpoints/")
        results_dir = os.path.join(project_root, "results/extension/")

        ensure_dir(log_dir)
        ensure_dir(checkpoint_dir)
        ensure_dir(results_dir)

        # Initialize the model
        model = algo_class(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            clip_range=0.2,
            verbose=1,
            tensorboard_log=log_dir
        )

        # Create checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=checkpoint_dir,
            name_prefix=f"{cfg['algorithm']}_extension_model"
        )

        # Train the model
        model.learn(
            total_timesteps=cfg["timesteps"],
            callback=checkpoint_callback,
            progress_bar=True
        )

        # Save the final model
        model_path = os.path.join(results_dir, f"{cfg['algorithm']}_extension_trial{trial + 1}")
        model.save(model_path)
        print(f"\nModel saved to: {model_path}")

        # Close environment
        env.close()

    print(f"\n{'=' * 60}")
    print(f"Extension training completed for all {cfg['num_trials']} trials!")
    print(f"{'=' * 60}")
    print(f"\nTo view training curves, run:")
    print(f"tensorboard --logdir {os.path.join(project_root, 'logs/extension/')}")


if __name__ == '__main__':
    train_extension()
