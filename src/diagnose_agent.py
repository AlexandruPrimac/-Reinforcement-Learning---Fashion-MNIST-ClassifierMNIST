import gymnasium as gym
from stable_baselines3 import DQN, PPO
import os
import time


def diagnose_agent(model_path, env_id="LunarLander-v3"):
    """
    Diagnose what the agent is doing and print detailed info.
    """
    # Load model
    if "PPO" in model_path.upper():
        model = PPO.load(model_path)
        algo = "PPO"
    else:
        model = DQN.load(model_path)
        algo = "DQN"

    print(f"Loaded {algo} model from: {model_path}")

    # Create environment with rendering
    env = gym.make(env_id, render_mode="human")

    print("\n" + "=" * 60)
    print("DIAGNOSTIC MODE - Watching ONE episode with details")
    print("=" * 60 + "\n")

    obs, info = env.reset()
    done = False
    truncated = False
    total_reward = 0
    steps = 0

    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    action_names = {0: "Nothing", 1: "Left", 2: "Main", 3: "Right"}

    while not (done or truncated):
        # Predict action - DETERMINISTIC
        action, _states = model.predict(obs, deterministic=True)
        action_counts[int(action)] += 1

        # Take action
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1

        # Print every 100 steps
        if steps % 100 == 0:
            print(f"Step {steps}: Reward so far: {total_reward:.2f}")
            print(f"  Action distribution: {action_counts}")
            print(f"  Position: x={obs[0]:.2f}, y={obs[1]:.2f}")
            print(f"  Velocity: vx={obs[2]:.2f}, vy={obs[3]:.2f}")
            print(f"  Angle: {obs[4]:.2f}, Angular vel: {obs[5]:.2f}")
            print(f"  Legs: left={bool(obs[6])}, right={bool(obs[7])}\n")

        time.sleep(0.02)

        # Safety check - if stuck for too long
        if steps > 1500:
            print("\n⚠️ Episode exceeded 1500 steps - something is wrong!")
            break

    env.close()

    print("\n" + "=" * 60)
    print("EPISODE COMPLETE")
    print("=" * 60)
    print(f"Total Steps: {steps}")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Terminated: {done}")
    print(f"Truncated: {truncated}")
    print(f"\nAction Distribution:")
    for action, count in action_counts.items():
        pct = (count / steps) * 100 if steps > 0 else 0
        print(f"  {action_names[action]}: {count} times ({pct:.1f}%)")

    # Interpret results
    print("\n" + "=" * 60)
    print("DIAGNOSIS")
    print("=" * 60)

    if total_reward > 200:
        print("✅ SUCCESSFUL LANDING! Agent performed well.")
    elif total_reward > 0:
        print("⚠️ Partial success - landed but not optimally")
    elif total_reward < -100:
        print("❌ CRASHED")
    else:
        print("⚠️ Mediocre performance")

    if truncated and not done:
        print("⚠️ Episode was TRUNCATED (timeout) - agent didn't land in time")
        print("   This means the agent is hovering/flying too long")

    if action_counts[0] > steps * 0.8:
        print("⚠️ Agent is mostly doing NOTHING - might be stuck in local optimum")

    if action_counts[2] > steps * 0.5:
        print("⚠️ Agent is firing MAIN engine a lot - burning fuel")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir if os.path.exists(os.path.join(script_dir, 'results')) else os.path.dirname(script_dir)

    print("Which model to diagnose?")
    print("1. Baseline DQN trial 1 (scored ~998)")
    print("2. Baseline DQN trial 2 (scored ~972)")
    print("3. Baseline DQN trial 3 (scored ~981)")

    choice = input("\nEnter 1-3 (or press Enter for trial 1): ").strip() or "1"

    model_paths = {
        "1": os.path.join(project_root, "results/baseline/DQN_trial1"),
        "2": os.path.join(project_root, "results/baseline/DQN_trial2"),
        "3": os.path.join(project_root, "results/baseline/DQN_trial3"),
    }

    model_path = model_paths.get(choice, model_paths["1"])

    if not os.path.exists(f"{model_path}.zip"):
        print(f"\nError: Model not found at {model_path}.zip")
    else:
        diagnose_agent(model_path)