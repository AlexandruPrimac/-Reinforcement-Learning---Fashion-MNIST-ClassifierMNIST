"""
train_custom_reward.py

Purpose:
--------
Train a Deep Reinforcement Learning (DRL) agent on the LunarLander environment
using a CUSTOM reward function implemented via a Gymnasium RewardWrapper.

This script:
- Wraps the environment with a custom300k reward function
- Uses the same algorithm as the baseline (for fair comparison)
- Runs multiple independent trials
- Logs training with TensorBoard
- Saves checkpoints and final models

This experiment is used to evaluate the impact of reward engineering
compared to the baseline default reward.
"""

from custom_env_wrapper import CustomRewardWrapper
from utils import load_config, ensure_dir
import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
import os


def train_custom(cfg_path="config/config_custom.yaml"):
    """
    Train a DRL agent using a custom300k-shaped reward.

    Why this function exists:
    --------------------------
    - The project requires designing and implementing a custom300k reward function
    - The same DRL algorithm must be retrained using this reward
    - Multiple runs are required for robustness and fair comparison

    Args:
        cfg_path (str): Path to the YAML configuration file containing
                        algorithm choice, environment name, reward weights,
                        timesteps, and logging settings.
    """

    # Get the project root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir if os.path.exists(os.path.join(script_dir, 'config')) else os.path.dirname(script_dir)

    # Make config path absolute to avoid path issues
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(project_root, cfg_path)

    cfg = load_config(cfg_path)

    # This dictionary converts those strings into actual Python classes.
    algo_map = {
        "DQN": DQN,
        "PPO": PPO,
        "A2C": A2C,
        "SAC": SAC
    }

    # Select the algorithm specified in the config
    algo_class = algo_map.get(cfg['algorithm'])
    if algo_class is None:
        raise ValueError(f"Algorithm {cfg['algorithm']} not supported. Choose from {list(algo_map.keys())}")

    print(f"Training {cfg['algorithm']} with CUSTOM REWARD on {cfg['environment']} for {cfg['num_trials']} trials")
    print(f"Total timesteps per trial: {cfg['timesteps']}")
    print(f"Custom reward weights: {cfg.get('reward_weights', {})}")
    print(f"Project root: {project_root}")

    # Run multiple independent training trials
    # Running multiple trials ensures more reliable conclusions.
    # This allows us to report mean and standard deviation of performance.
    for trial in range(cfg['num_trials']):
        print(f"\n{'=' * 60}")
        print(f"Starting Trial {trial + 1}/{cfg['num_trials']}")
        print(f"{'=' * 60}\n")

        # First create the base Gymnasium environment,
        # then wrap it with the custom300k reward logic.
        base_env = gym.make(cfg['environment'])
        env = CustomRewardWrapper(base_env, cfg)

        # Create directories for this trial (relative to project root)
        log_dir = os.path.join(project_root, f"logs/custom300k/{cfg['algorithm']}_trial{trial + 1}/")
        checkpoint_dir = os.path.join(project_root, f"logs/custom300k/{cfg['algorithm']}_trial{trial + 1}/checkpoints/")
        results_dir = os.path.join(project_root, "results/custom300k/")

        ensure_dir(log_dir)
        ensure_dir(checkpoint_dir)
        ensure_dir(results_dir)

        # Initialize the model
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=100_000,
            learning_starts=10_000,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1000,
            exploration_fraction=0.2,
            exploration_final_eps=0.05,
            verbose=1,
            tensorboard_log=log_dir
        )

        # Create checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=checkpoint_dir,
            name_prefix=f"{cfg['algorithm']}_custom_model"
        )

        # Train the model
        model.learn(
            total_timesteps=cfg["timesteps"],
            callback=checkpoint_callback,
            progress_bar=True
        )

        # Save the final model
        model_path = os.path.join(results_dir, f"{cfg['algorithm']}_custom_trial{trial + 1}")
        model.save(model_path)
        print(f"\nModel saved to: {model_path}")

        # Close environment
        env.close()

    print(f"\n{'=' * 60}")
    print(f"Custom reward training completed for all {cfg['num_trials']} trials!")
    print(f"{'=' * 60}")
    print(f"\nTo view training curves, run:")
    print(f"tensorboard --logdir {os.path.join(project_root, 'logs/custom300k/')}")


if __name__ == '__main__':
    train_custom()