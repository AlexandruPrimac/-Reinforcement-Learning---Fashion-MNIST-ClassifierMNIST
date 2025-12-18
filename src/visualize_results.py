import os

import matplotlib.pyplot as plt

from utils import load_tb_scalar_runs, aggregate_runs_on_common_steps


def plot_group(project_root, group_name, experiments, tag="rollout/ep_rew_mean", show_std=True):
    """
    Plot one figure comparing multiple experiments.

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

        if show_std:
            plt.fill_between(steps, mean - std, mean + std, alpha=0.2)

    plt.title(group_name)
    plt.xlabel("Timesteps")
    plt.ylabel("Mean Episode Reward")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_all(project_root):
    # ---------- MAIN REPORT FIGURES ----------

    # Figure 1: Baseline vs Custom (v1)
    plot_group(
        project_root,
        "Baseline vs Custom Reward (v1)",
        {
            "Baseline": "logs/baseline/",
            "Custom v1": "logs/custom300k/",
        },
        show_std=True
    )

    # Figure 2: Custom (v1) vs Extension (PPO)
    plot_group(
        project_root,
        "Custom Reward (v1): DQN vs PPO",
        {
            "Custom v1 (DQN)": "logs/custom300k/",
            "Extension (PPO)": "logs/extension/",
        },
        show_std=True
    )

    # ---------- OPTIONAL / APPENDIX ----------

    # Figure 3: Reward variants comparison (mean only)
    plot_group(
        project_root,
        "Reward Variants Comparison (v1 vs v2 vs v3)",
        {
            "Custom v1": "logs/custom300k/",
            "Custom v2": "logs/custom_v2/",
            "Custom v3": "logs/custom_v3/",
        },
        show_std=False  # cleaner, less clutter
    )


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = (
        script_dir
        if os.path.exists(os.path.join(script_dir, "logs"))
        else os.path.dirname(script_dir)
    )

    plot_all(project_root)
