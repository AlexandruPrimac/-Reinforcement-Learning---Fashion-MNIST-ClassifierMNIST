import gymnasium as gym
from stable_baselines3 import DQN, PPO
import os
import time


def watch_agent(model_path, env_id="LunarLander-v3", episodes=5, render_mode="human"):
    """
    Watch a trained agent play LunarLander with visual rendering.
    """

    # Determine algorithm from path
    if "PPO" in model_path.upper():
        model = PPO.load(model_path)
        algo_name = "PPO"
    else:
        model = DQN.load(model_path)
        algo_name = "DQN"

    print(f"Loaded {algo_name} model")

    # Create environment with rendering
    env = gym.make(env_id, render_mode=render_mode)

    print(f"\nWatching {algo_name} agent play {env_id}")
    print(f"Episodes: {episodes}")
    print("Close the window or press Ctrl+C to stop\n")

    for episode in range(episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        total_reward = 0
        steps = 0

        print(f"Episode {episode + 1}/{episodes}")

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)

            total_reward += reward
            steps += 1
            time.sleep(0.01)  # slow down for visibility

        print(f"  Total Reward: {total_reward:.2f}, Steps: {steps}")
        time.sleep(1)

    env.close()
    print("\nDone watching!")


if __name__ == "__main__":
    # Resolve project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = (
        script_dir
        if os.path.exists(os.path.join(script_dir, "results"))
        else os.path.dirname(script_dir)
    )

    print("=" * 60)
    print("LUNARLANDER AGENT VISUALIZER")
    print("=" * 60)
    print("Select a trained agent to watch:\n")

    print("1. Baseline DQN (best trial)")
    print("2. Custom Reward DQN (best trial)")
    print("3. PPO Extension (best trial)")
    print()

    choice = input("Enter choice [1-3] (default: 1): ").strip() or "1"

    model_paths = {
        "1": os.path.join(project_root, "results/baseline/DQN_trial3"),
        "2": os.path.join(project_root, "results/custom/DQN_custom_trial3"),
        "3": os.path.join(project_root, "results/extension/PPO_extension_trial1"),
    }

    model_path = model_paths.get(choice, model_paths["1"])

    if not os.path.exists(f"{model_path}.zip"):
        print(f"\nError: Model not found at {model_path}.zip")
        print("Make sure the model has been trained first.")
    else:
        episodes = int(input("How many episodes to watch? (default 5): ").strip() or "5")
        print(f"\nLoading model from: {model_path}\n")
        watch_agent(model_path, episodes=episodes)
