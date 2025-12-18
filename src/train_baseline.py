"""
train_baseline.py

Purpose:
--------
Train a baseline Deep Reinforcement Learning (DRL) agent on the LunarLander
environment using the DEFAULT reward function provided by Gymnasium.

This script:
- Uses Stable-Baselines3 algorithms (PPO, DQN, A2C, SAC)
- Runs multiple independent trials for robustness
- Logs training metrics with TensorBoard
- Saves checkpoints and final models for later evaluation

This baseline serves as the reference point for:
- Custom reward training
- Algorithm / extension comparisons
"""

import os

import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
from stable_baselines3.common.callbacks import CheckpointCallback

from utils import load_config, ensure_dir


def train_baseline(cfg_path="config/config_baseline.yaml"):
    """
       Train a baseline DRL agent using the default environment reward.

       Why this function exists:
       --------------------------
       - The project requires a baseline agent trained with the default reward
       - Multiple runs are required to account for randomness in RL
       - All future experiments are compared against this baseline

       Args:
           cfg_path (str): Path to the YAML configuration file containing
                           algorithm choice, environment name, timesteps,
                           number of trials, and logging settings.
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

    print(f"Training {cfg['algorithm']} on {cfg['environment']} for {cfg['num_trials']} trials")
    print(f"Total timesteps per trial: {cfg['timesteps']}")
    print(f"Project root: {project_root}")

    # Run multiple independent training trials
    # Running multiple trials ensures more reliable conclusions.
    for trial in range(cfg['num_trials']):
        print(f"\n{'=' * 60}")
        print(f"Starting Trial {trial + 1}/{cfg['num_trials']}")
        print(f"{'=' * 60}\n")

        # Create environment
        env = gym.make(cfg['environment'])

        # Create directories for this trial (relative to project root)
        log_dir = os.path.join(project_root, f"logs/baseline/{cfg['algorithm']}_trial{trial + 1}/")
        checkpoint_dir = os.path.join(project_root, f"logs/baseline/{cfg['algorithm']}_trial{trial + 1}/checkpoints/")
        results_dir = os.path.join(project_root, "results/baseline/")

        # Ensure directories exist
        ensure_dir(log_dir)
        ensure_dir(checkpoint_dir)
        ensure_dir(results_dir)

        # Initialize the model
        # MlpPolicy: neural network policy
        model = algo_class(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=log_dir
        )

        # Create checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=checkpoint_dir,
            name_prefix=f"{cfg['algorithm']}_model"
        )

        # Train the model
        model.learn(
            total_timesteps=cfg["timesteps"],
            callback=checkpoint_callback,
            progress_bar=True
        )

        # Save the final model
        model_path = os.path.join(results_dir, f"{cfg['algorithm']}_trial{trial + 1}")
        model.save(model_path)
        print(f"\nModel saved to: {model_path}")

        # Close environment
        env.close()

    print(f"\n{'=' * 60}")
    print(f"Baseline training completed for all {cfg['num_trials']} trials!")
    print(f"{'=' * 60}")
    print(f"\nTo view training curves, run:")
    print(f"tensorboard --logdir {os.path.join(project_root, 'logs/baseline/')}")


if __name__ == '__main__':
    train_baseline()
