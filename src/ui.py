import gymnasium as gym
from stable_baselines3 import DQN, PPO
import os
import time
import sys


def diagnose_agent(model_path, env_id="LunarLander-v3", episodes=3, delay=0.02):
    """
    Run multiple episodes with live step-by-step stats and per-episode diagnosis.
    """

    # Load model
    if "PPO" in model_path.upper():
        model = PPO.load(model_path)
        algo = "PPO"
    else:
        model = DQN.load(model_path)
        algo = "DQN"

    print(f"\nLoaded {algo} model from: {model_path}")
    env = gym.make(env_id, render_mode="human")

    print("\n" + "=" * 80)
    print("LUNARLANDER DIAGNOSTIC VISUALIZER")
    print("=" * 80)
    print(f"Algorithm: {algo}")
    print(f"Episodes: {episodes}")
    print("Press Ctrl+C to stop early\n")

    action_names = {0: "Nothing", 1: "Left", 2: "Main", 3: "Right"}

    try:
        for ep in range(1, episodes + 1):
            obs, info = env.reset()
            done = False
            truncated = False
            total_reward = 0.0
            steps = 0
            action_counts = {a: 0 for a in action_names}

            print("\n" + "-" * 80)
            print(f"EPISODE {ep}/{episodes}")
            print("-" * 80)

            while not (done or truncated):
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)
                action_counts[action] += 1

                obs, reward, done, truncated, info = env.step(action)
                total_reward += reward
                steps += 1

                # Live per-step UI
                sys.stdout.write(
                    f"\rStep {steps:4d} | "
                    f"R: {total_reward:8.2f} | "
                    f"x={obs[0]:5.2f} y={obs[1]:5.2f} | "
                    f"vx={obs[2]:5.2f} vy={obs[3]:5.2f} | "
                    f"a={obs[4]:5.2f} av={obs[5]:5.2f} | "
                    f"legs={int(obs[6])},{int(obs[7])} | "
                    f"act={action_names[action]:7s}"
                )
                sys.stdout.flush()

                time.sleep(delay)

                if steps > 1500:
                    print("\n Episode exceeded 1500 steps — possible hovering")
                    break

            # Episode summary
            print("\n\nEpisode summary:")
            print(f"  Steps: {steps}")
            print(f"  Total reward: {total_reward:.2f}")
            print(f"  Terminated: {done}, Truncated: {truncated}")

            print("  Action distribution:")
            for a, name in action_names.items():
                pct = (action_counts[a] / steps) * 100 if steps > 0 else 0
                print(f"    {name:7s}: {pct:5.1f}%")

            # Episode diagnosis
            print("\n  Diagnosis:")
            if total_reward > 200:
                print("Successful landing")
            elif total_reward > 100:
                print("Good performance")
            elif total_reward > 0:
                print("Partial success")
            elif total_reward < -100:
                print("Crash")
            else:
                print("Mediocre / hovering")

            if truncated and not done:
                print("Timeout — agent did not finish landing")

            time.sleep(1)

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    env.close()
    print("\nDone.")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = (
        script_dir
        if os.path.exists(os.path.join(script_dir, "results"))
        else os.path.dirname(script_dir)
    )

    print("=" * 60)
    print("LUNARLANDER MAIN DIAGNOSTIC UI")
    print("=" * 60)
    print("\nSelect agent type:")

    print("1. Baseline DQN")
    print("2. Custom Reward DQN")
    print("3. PPO Extension")
    print()

    agent_choice = input("Enter choice [1–3] (default: 2): ").strip() or "2"

    print("\nSelect trial:")
    print("1. Trial 1")
    print("2. Trial 2")
    print("3. Trial 3")
    print()

    trial_choice = input("Enter trial [1–3] (default: 3): ").strip() or "3"

    model_paths = {
        "1": os.path.join(project_root, f"results/baseline/DQN_trial{trial_choice}"),
        "2": os.path.join(project_root, f"results/custom/DQN_custom_trial{trial_choice}"),
        "3": os.path.join(project_root, f"results/extension/PPO_extension_trial{trial_choice}"),
    }

    model_path = model_paths.get(agent_choice)

    if not os.path.exists(f"{model_path}.zip"):
        print(f"\nModel not found: {model_path}.zip")
    else:
        episodes = int(input("\nNumber of episodes to run (default: 3): ").strip() or "3")
        speed = input("Playback speed: slow / normal / fast (default: normal): ").strip().lower() or "normal"

        delay_map = {"slow": 0.05, "normal": 0.02, "fast": 0.0}
        delay = delay_map.get(speed, 0.02)

        diagnose_agent(model_path, episodes=episodes, delay=delay)
