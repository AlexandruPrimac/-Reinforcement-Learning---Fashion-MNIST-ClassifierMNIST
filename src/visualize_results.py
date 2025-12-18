import os
import matplotlib.pyplot as plt
from utils import load_tb_scalar_runs, aggregate_runs_on_common_steps


def plot_group(project_root, title, experiments, tag="rollout/ep_rew_mean"):
    """
    Plot one figure comparing multiple experiments (mean ± std).

    experiments: dict[str, str] mapping label -> log subfolder
    """
    plt.figure()

    for label, subdir in experiments.items():
        log_root = os.path.join(project_root, subdir)
        runs = load_tb_scalar_runs(log_root, tag)
        agg = aggregate_runs_on_common_steps(runs)

        if agg is None:
            print(f"[WARN] No runs found for {label} at {log_root}")
            continue

        steps, mean, std = agg
        plt.plot(steps, mean, label=label)
        plt.fill_between(steps, mean - std, mean + std, alpha=0.2)

    plt.title(title)
    plt.xlabel("Timesteps")
    plt.ylabel("Mean Episode Reward")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_all(project_root):
    # Figure 1: Baseline vs Custom Reward (v1)
    plot_group(
        project_root,
        "Baseline vs Custom Reward (v1)",
        {
            "Baseline (DQN)": "logs/baseline/",
            "Custom Reward (DQN)": "logs/custom/",
        }
    )

    # Figure 2: Custom Reward vs Extension
    plot_group(
        project_root,
        "Custom Reward: DQN vs PPO",
        {
            "Custom Reward (DQN)": "logs/custom/",
            "Extension (PPO)": "logs/extension/",
        }
    )


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = (
        script_dir
        if os.path.exists(os.path.join(script_dir, "logs"))
        else os.path.dirname(script_dir)
    )

    plot_all(project_root)
