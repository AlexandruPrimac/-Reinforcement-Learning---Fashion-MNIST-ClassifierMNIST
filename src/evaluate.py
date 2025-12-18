import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
import numpy as np
from typing import Dict, List
import json
import os


def evaluate(model_path: str, env_id: str, episodes: int = 10, deterministic: bool = True) -> Dict:
    """
    Evaluate a trained model on the environment.

    Args:
        model_path: Path to the saved model (without .zip extension)
        env_id: Gymnasium environment ID
        episodes: Number of episodes to evaluate
        deterministic: Whether to use deterministic actions (no exploration)

    Returns:
        Dictionary containing evaluation metrics
    """
    # Determine algorithm from model path
    algo_name = None
    for algo in ["DQN", "PPO", "A2C", "SAC"]:
        if algo in model_path.upper():
            algo_name = algo
            break

    if algo_name is None:
        raise ValueError(f"Could not determine algorithm from model path: {model_path}")

    # Map algorithm names to classes
    algo_map = {
        "DQN": DQN,
        "PPO": PPO,
        "A2C": A2C,
        "SAC": SAC
    }

    # Load the model
    print(f"Loading {algo_name} model from {model_path}")
    model = algo_map[algo_name].load(model_path)

    # Create environment
    env = gym.make(env_id)

    # Storage for metrics
    episode_rewards = []
    episode_lengths = []
    successful_landings = []
    crashes = []

    print(f"\nEvaluating for {episodes} episodes...")
    print(f"Deterministic actions: {deterministic}")

    for episode in range(episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0

        while not (done or truncated):
            # Predict action (deterministic=True for evaluation, no exploration)
            action, _states = model.predict(obs, deterministic=deterministic)

            # Apply action
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1

        # Record metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Check if landing was successful (reward > 200 typically indicates success)
        successful_landings.append(episode_reward > 200)
        crashes.append(episode_reward < -100)

        print(f"Episode {episode + 1}/{episodes}: Reward = {episode_reward:.2f}, Length = {episode_length}")

    env.close()

    # Calculate statistics
    metrics = {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "std_episode_length": float(np.std(episode_lengths)),
        "success_rate": float(np.mean(successful_landings)),
        "crash_rate": float(np.mean(crashes)),
        "num_episodes": episodes,
        "all_rewards": [float(r) for r in episode_rewards],
        "all_lengths": [int(l) for l in episode_lengths]
    }

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"Min/Max Reward: {metrics['min_reward']:.2f} / {metrics['max_reward']:.2f}")
    print(f"Mean Episode Length: {metrics['mean_episode_length']:.1f} ± {metrics['std_episode_length']:.1f}")
    print(f"Success Rate: {metrics['success_rate'] * 100:.1f}%")
    print(f"Crash Rate: {metrics['crash_rate'] * 100:.1f}%")
    print("=" * 60)

    return metrics


def evaluate_all_trials(base_path: str, env_id: str, num_trials: int = 3, episodes_per_trial: int = 10):
    """
    Evaluate all trials of a training run and aggregate results.

    Args:
        base_path: Base path to models (e.g., "results/baseline/DQN_trial")
        env_id: Gymnasium environment ID
        num_trials: Number of trials to evaluate
        episodes_per_trial: Number of episodes per trial
    """
    all_metrics = []

    for trial in range(1, num_trials + 1):
        model_path = f"{base_path}{trial}"
        print(f"\n{'=' * 60}")
        print(f"Evaluating Trial {trial}/{num_trials}")
        print(f"{'=' * 60}")

        if not os.path.exists(f"{model_path}.zip"):
            print(f"Warning: Model not found at {model_path}.zip")
            continue

        metrics = evaluate(model_path, env_id, episodes=episodes_per_trial)
        all_metrics.append(metrics)

    if not all_metrics:
        print("No models found for evaluation!")
        return None

    # Aggregate across trials
    aggregated = {
        "mean_reward_across_trials": float(np.mean([m["mean_reward"] for m in all_metrics])),
        "std_reward_across_trials": float(np.std([m["mean_reward"] for m in all_metrics])),
        "mean_success_rate": float(np.mean([m["success_rate"] for m in all_metrics])),
        "std_success_rate": float(np.std([m["success_rate"] for m in all_metrics])),
        "individual_trials": all_metrics
    }

    print("\n" + "=" * 60)
    print("AGGREGATED RESULTS ACROSS ALL TRIALS")
    print("=" * 60)
    print(f"Mean Reward: {aggregated['mean_reward_across_trials']:.2f} ± {aggregated['std_reward_across_trials']:.2f}")
    print(f"Success Rate: {aggregated['mean_success_rate'] * 100:.1f}% ± {aggregated['std_success_rate'] * 100:.1f}%")
    print("=" * 60)

    # Save aggregated results
    results_file = base_path.rsplit('_trial', 1)[0] + "_evaluation.json"
    with open(results_file, 'w') as f:
        json.dump(aggregated, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    return aggregated


if __name__ == '__main__':
    # Get project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir if os.path.exists(os.path.join(script_dir, 'results')) else os.path.dirname(script_dir)

    # Example usage - evaluate baseline models
    print("BASELINE EVALUATION")
    baseline_path = os.path.join(project_root, "results/baseline/DQN_trial")
    evaluate_all_trials(baseline_path, "LunarLander-v3", num_trials=3, episodes_per_trial=10)

    print("\n\nCUSTOM REWARD EVALUATION")
    custom_path = os.path.join(project_root, "results/custom300k/DQN_custom_trial")
    evaluate_all_trials(custom_path, "LunarLander-v3", num_trials=3, episodes_per_trial=10)

    print("\n\nEXTENSION EVALUATION")
    extension_path = os.path.join(project_root, "results/extension/PPO_extension_trial")
    evaluate_all_trials(extension_path, "LunarLander-v3", num_trials=3, episodes_per_trial=10)