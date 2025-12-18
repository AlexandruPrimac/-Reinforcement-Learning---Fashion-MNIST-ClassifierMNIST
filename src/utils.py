import glob
import os

import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_config(path):
    if not os.path.exists(path):
        parent_path = os.path.join('..', path)
        if os.path.exists(parent_path):
            path = parent_path

    with open(path) as f:
        return yaml.safe_load(f)


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def load_tb_scalar_runs(log_root: str, tag: str):
    """
    Reads TensorBoard event files under log_root and returns a list of runs.
    Each run is (steps_array, values_array).
    """
    run_paths = []
    # log_root contains trial folders; each trial folder contains TB event files
    for trial_dir in sorted(glob.glob(os.path.join(log_root, "*trial*/"))):
        # Find event files inside this trial folder (SB3 writes directly there)
        event_files = glob.glob(
            os.path.join(trial_dir, "**", "events.out.tfevents.*"),
            recursive=True
        )
        if event_files:
            run_paths.append(trial_dir)

    runs = []

    for trial_dir in sorted(glob.glob(os.path.join(log_root, "*trial*/"))):
        event_files = glob.glob(
            os.path.join(trial_dir, "**", "events.out.tfevents.*"),
            recursive=True
        )

        for ef in event_files:
            ea = EventAccumulator(os.path.dirname(ef))
            ea.Reload()

            if tag not in ea.Tags().get("scalars", []):
                continue

            scalars = ea.Scalars(tag)
            steps = np.array([s.step for s in scalars], dtype=np.int64)
            values = np.array([s.value for s in scalars], dtype=np.float64)

            runs.append((steps, values))

    return runs


def aggregate_runs_on_common_steps(runs):
    """
    Align runs by trimming to the shortest length and aggregating mean/std.
    Assumes each run has monotonically increasing steps.
    """
    if not runs:
        return None

    min_len = min(len(v) for _, v in runs)
    steps = runs[0][0][:min_len]

    vals = np.stack([v[:min_len] for _, v in runs], axis=0)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    return steps, mean, std
