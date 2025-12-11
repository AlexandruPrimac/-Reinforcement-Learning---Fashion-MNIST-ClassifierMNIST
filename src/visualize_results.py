import json
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict
import os


def plot_training_curves(log_dirs: List[str], labels: List[str], output_path: str = "training_comparison.png"):
    """
    Plot training curves from multiple experiments for comparison.

    Args:
        log_dirs: List of directories containing TensorBoard logs
        labels: Labels for each experiment
        output_path: Where to save the plot
    """
    # Note: This is a placeholder - actual implementation would parse TensorBoard logs
    # For now, this serves as a template for creating comparison plots
    print(f"Plotting training curves for: {labels}")
    print(f"Output will be saved to: {output_path}")

    # You can use tensorboard.backend.event_processing.event_accumulator to read logs
    # Or export data from TensorBoard and plot here


def plot_evaluation_comparison(eval_files: List[str], labels: List[str],
                               output_path: str = "evaluation_comparison.png"):
    """
    Create comparison plots from evaluation JSON files.

    Args:
        eval_files: List of paths to evaluation JSON files
        labels: Labels for each experiment
        output_path: Where to save the plot
    """
    # Load all evaluation results
    results = []
    for file_path in eval_files:
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                results.append(json.load(f))
        else:
            print(f"Warning: {file_path} not found")
            results.append(None)

    if not any(results):
        print("No evaluation results found!")
        return

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Evaluation Comparison Across Experiments', fontsize=16, fontweight='bold')

    # Extract metrics
    mean_rewards = [r['mean_reward_across_trials'] if r else 0 for r in results]
    std_rewards = [r['std_reward_across_trials'] if r else 0 for r in results]
    success_rates = [r['mean_success_rate'] * 100 if r else 0 for r in results]
    std_success = [r['std_success_rate'] * 100 if r else 0 for r in results]

    # Plot 1: Mean Reward Comparison
    ax1 = axes[0, 0]
    x_pos = np.arange(len(labels))
    ax1.bar(x_pos, mean_rewards, yerr=std_rewards, capsize=5, color=['#1f77b4', '#ff7f0e', '#2ca02c'][:len(labels)])
    ax1.set_ylabel('Mean Reward', fontsize=12)
    ax1.set_title('Mean Episode Reward', fontsize=12, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, rotation=15, ha='right')
    ax1.grid(axis='y', alpha=0.3)

    # Plot 2: Success Rate Comparison
    ax2 = axes[0, 1]
    ax2.bar(x_pos, success_rates, yerr=std_success, capsize=5, color=['#1f77b4', '#ff7f0e', '#2ca02c'][:len(labels)])
    ax2.set_ylabel('Success Rate (%)', fontsize=12)
    ax2.set_title('Landing Success Rate', fontsize=12, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=15, ha='right')
    ax2.set_ylim([0, 100])
    ax2.grid(axis='y', alpha=0.3)

    # Plot 3: Reward Distribution (box plot)
    ax3 = axes[1, 0]
    all_rewards_by_exp = []
    for r in results:
        if r and 'individual_trials' in r:
            trial_rewards = []
            for trial in r['individual_trials']:
                trial_rewards.extend(trial['all_rewards'])
            all_rewards_by_exp.append(trial_rewards)
        else:
            all_rewards_by_exp.append([])

    if any(all_rewards_by_exp):
        bp = ax3.boxplot(all_rewards_by_exp, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], ['#1f77b4', '#ff7f0e', '#2ca02c'][:len(labels)]):
            patch.set_facecolor(color)
        ax3.set_ylabel('Episode Reward', fontsize=12)
        ax3.set_title('Reward Distribution', fontsize=12, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=15, ha='right')

    # Plot 4: Statistics Table
    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')

    table_data = [['Metric'] + labels]
    table_data.append(['Mean Reward'] + [f'{r:.1f}±{s:.1f}' for r, s in zip(mean_rewards, std_rewards)])
    table_data.append(['Success Rate'] + [f'{s:.1f}%±{std:.1f}%' for s, std in zip(success_rates, std_success)])

    # Calculate improvement if baseline is first
    if len(results) > 1 and results[0]:
        baseline_reward = mean_rewards[0]
        improvements = ['N/A'] + [f'{((r - baseline_reward) / abs(baseline_reward) * 100):.1f}%'
                                  if baseline_reward != 0 else 'N/A' for r in mean_rewards[1:]]
        table_data.append(['Improvement'] + improvements)

    table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                      colWidths=[0.3] + [0.35] * len(labels))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header row
    for i in range(len(labels) + 1):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    plt.close()


def plot_trial_variance(eval_file: str, output_path: str = "trial_variance.png"):
    """
    Plot variance across multiple trials for a single experiment.

    Args:
        eval_file: Path to evaluation JSON file
        output_path: Where to save the plot
    """
    if not os.path.exists(eval_file):
        print(f"Evaluation file not found: {eval_file}")
        return

    with open(eval_file, 'r') as f:
        results = json.load(f)

    if 'individual_trials' not in results:
        print("No individual trial data found")
        return

    trials = results['individual_trials']
    num_trials = len(trials)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Variance Across Training Trials', fontsize=14, fontweight='bold')

    # Plot 1: Mean rewards per trial
    ax1 = axes[0]
    trial_labels = [f'Trial {i + 1}' for i in range(num_trials)]
    mean_rewards = [t['mean_reward'] for t in trials]
    std_rewards = [t['std_reward'] for t in trials]

    x_pos = np.arange(num_trials)
    ax1.bar(x_pos, mean_rewards, yerr=std_rewards, capsize=5, color='steelblue')
    ax1.set_xlabel('Trial', fontsize=12)
    ax1.set_ylabel('Mean Reward', fontsize=12)
    ax1.set_title('Mean Reward per Trial', fontsize=12, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(trial_labels)
    ax1.grid(axis='y', alpha=0.3)

    # Plot 2: Reward distributions per trial
    ax2 = axes[1]
    all_rewards = [t['all_rewards'] for t in trials]
    bp = ax2.boxplot(all_rewards, labels=trial_labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('steelblue')
    ax2.set_xlabel('Trial', fontsize=12)
    ax2.set_ylabel('Episode Reward', fontsize=12)
    ax2.set_title('Reward Distribution per Trial', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    plt.close()


if __name__ == '__main__':
    # Get project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir if os.path.exists(os.path.join(script_dir, 'results')) else os.path.dirname(script_dir)

    # Example usage after running all experiments

    # Compare baseline, custom, and extension
    print("Creating comparison plots...")

    eval_files = [
        os.path.join(project_root, "results/baseline/DQN_evaluation.json"),
        os.path.join(project_root, "results/custom/DQN_custom_evaluation.json"),
        os.path.join(project_root, "results/extension/PPO_extension_evaluation.json")
    ]

    labels = ["Baseline (DQN)", "Custom Reward (DQN)", "Extension (PPO)"]

    output_path = os.path.join(project_root, "results/evaluation_comparison.png")
    plot_evaluation_comparison(eval_files, labels, output_path)

    # Plot variance for baseline
    print("\nCreating trial variance plots...")
    baseline_eval = os.path.join(project_root, "results/baseline/DQN_evaluation.json")
    baseline_output = os.path.join(project_root, "results/baseline_trial_variance.png")
    plot_trial_variance(baseline_eval, baseline_output)

    custom_eval = os.path.join(project_root, "results/custom/DQN_custom_evaluation.json")
    custom_output = os.path.join(project_root, "results/custom_trial_variance.png")
    plot_trial_variance(custom_eval, custom_output)

    print("\nAll plots generated successfully!")