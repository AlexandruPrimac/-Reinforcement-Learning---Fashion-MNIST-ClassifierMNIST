import gymnasium as gym
from stable_baselines3 import DQN, PPO
import os
import time


def watch_agent(model_path, env_id="LunarLander-v3", episodes=5, render_mode="human"):
    """
    Watch a trained agent play LunarLander with visual rendering.

    Args:
        model_path: Path to saved model (without .zip)
        env_id: Environment name
        episodes: Number of episodes to watch
        render_mode: "human" for window, "rgb_array" for programmatic
    """
    # Determine algorithm from path
    if "PPO" in model_path.upper():
        model = PPO.load(model_path)
        print("Loaded PPO model")
    else:
        model = DQN.load(model_path)
        print("Loaded DQN model")

    # Create environment with rendering
    env = gym.make(env_id, render_mode=render_mode)

    print(f"\nWatching agent play {env_id} for {episodes} episodes...")
    print("Close the window or press Ctrl+C to stop\n")

    for episode in range(episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        total_reward = 0
        steps = 0

        print(f"Episode {episode + 1}/{episodes}")

        while not (done or truncated):
            # Predict action (deterministic - no exploration)
            action, _states = model.predict(obs, deterministic=True)

            # Take action in environment
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

            # Render is automatic with render_mode="human"
            time.sleep(0.01)  # Slight delay to make it watchable

        print(f"  Reward: {total_reward:.2f}, Steps: {steps}")

        if done or truncated:
            time.sleep(1)  # Pause between episodes

    env.close()
    print("\nDone watching!")


if __name__ == "__main__":
    # Get project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir if os.path.exists(os.path.join(script_dir, 'results')) else os.path.dirname(script_dir)

    print("=" * 60)
    print("LUNARLANDER AGENT VISUALIZER")
    print("=" * 60)
    print("\nAvailable models to watch:\n")
    print("1. Baseline DQN (trial 1) - Best performer (~998)")
    print("2. Custom Reward DQN (trial 1)")
    print("3. Custom v2 DQN (trial 3) - Best custom300k attempt (~949)")
    print("4. Custom v3 DQN (trial 1)")
    print("5. PPO Extension (trial 1)")
    print()

    choice = input("Enter number (1-5) or press Enter for baseline: ").strip() or "1"

    model_paths = {
        "1": os.path.join(project_root, "results/baseline/DQN_trial1"),
        "2": os.path.join(project_root, "results/custom300k/DQN_custom_trial1"),
        "3": os.path.join(project_root, "results/custom_v2/DQN_custom_v2_trial3"),
        "4": os.path.join(project_root, "results/custom_v3/DQN_custom_v3_trial1"),
        "5": os.path.join(project_root, "results/extension/PPO_extension_trial1"),
    }

    model_path = model_paths.get(choice, model_paths["1"])

    if not os.path.exists(f"{model_path}.zip"):
        print(f"\nError: Model not found at {model_path}.zip")
        print("Make sure you've trained the model first!")
    else:
        print(f"\nLoading model from: {model_path}")
        episodes = int(input("How many episodes to watch? (default 5): ").strip() or "5")
        watch_agent(model_path, episodes=episodes)