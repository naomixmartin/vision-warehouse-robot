import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_data(directory):
    """Load experiment metadata, commands, and ground truth."""
    metadata = json.loads((directory / 'metadata.json').read_text())

    if not metadata['completed']:
        raise ValueError('Experiment incomplete')

    commands = pd.read_csv(directory / 'object_commands.csv')
    ground_truth = pd.read_csv(directory / 'object_ground_truth.csv')

    return metadata, commands, ground_truth


def get_object_data(object_id, commands, ground_truth, start, end):
    """Extract synchronized command and ground truth samples for an object."""
    object_commands = commands[commands.object_id == object_id].sort_values('timestamp').drop_duplicates('timestamp')
    object_truth = ground_truth[ground_truth.object_id == object_id].sort_values('timestamp').drop_duplicates('timestamp')

    # restrict evaluation to the common recording interval
    valid_start = max(start, object_commands.timestamp.min())
    valid_end = min(end, object_commands.timestamp.max())

    object_truth = object_truth[object_truth.timestamp.between(valid_start, valid_end)]

    if len(object_truth) < 2:
        raise ValueError(f'Insufficient samples for {object_id}')

    return object_commands, object_truth


def interpolate_positions(timestamps, commands):
    """Interpolate commanded positions at ground truth timestamps."""
    return np.column_stack([np.interp(timestamps, commands.timestamp, commands[axis]) for axis in 'xyz'])


def compute_object_metrics(timestamps, errors, start, end):
    """Calculate trajectory execution and sampling metrics."""
    gaps = np.diff(timestamps)
    duration = timestamps[-1] - timestamps[0]

    return {
        'samples': len(timestamps),
        'rate_hz': float((len(timestamps) - 1) / duration),
        'rmse_m': float(np.sqrt(np.mean(errors ** 2))),
        'mae_m': float(errors.mean()),
        'max_error_m': float(errors.max()),
        'max_gap_s': float(gaps.max()),
        'first_sample_offset_s': float(timestamps[0] - start),
        'last_sample_offset_s': float(end - timestamps[-1])
    }


def evaluate_object(object_id, commands, ground_truth, start, end):
    """Evaluate an object's actual trajectory against its commanded trajectory."""
    object_commands, object_truth = get_object_data(object_id, commands, ground_truth, start, end)

    timestamps = object_truth.timestamp.to_numpy()
    actual_positions = object_truth[['x', 'y', 'z']].to_numpy()
    expected_positions = interpolate_positions(timestamps, object_commands)

    errors = np.linalg.norm(actual_positions - expected_positions, axis=1)
    metrics = compute_object_metrics(timestamps, errors, start, end)

    return {
        'timestamps': timestamps,
        'actual_positions': actual_positions,
        'errors': errors,
        'metrics': metrics
    }


def evaluate_lidar(directory):
    """Evaluate LiDAR sampling frequency and recording gaps."""
    with np.load(directory / 'lidar_scans.npz') as scans:
        timestamps = np.unique(scans['timestamps'][scans['phases'] == 'motion'])

    sample_count = len(timestamps)
    rate = None
    max_gap = None

    if sample_count > 1:
        duration = timestamps[-1] - timestamps[0]
        rate = float((sample_count - 1) / duration)
        max_gap = float(np.diff(timestamps).max())

    return {
        'motion_scans': sample_count,
        'rate_hz': rate,
        'max_gap_s': max_gap
    }


def plot_evaluation(directory, results, start):
    """Plot actual object trajectories and trajectory execution errors."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for object_id, result in results.items():
        elapsed = result['timestamps'] - start
        positions = result['actual_positions']
        errors = result['errors']

        axes[0].plot(elapsed, positions[:, 0], label=f'{object_id} x')
        axes[0].plot(elapsed, positions[:, 1], '--', label=f'{object_id} y')
        axes[1].plot(elapsed, errors * 1000, label=object_id)

    axes[0].set_ylabel('World position (m)')
    axes[1].set_ylabel('Command vs actual error (mm)')
    axes[1].set_xlabel('Simulation time since motion start (s)')

    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(directory / 'object_motion_evaluation.png', dpi=150)
    plt.close(fig)


def save_metrics(directory, metrics):
    """Save and display experiment evaluation metrics."""
    output = json.dumps(metrics, indent=2)

    (directory / 'motion_metrics.json').write_text(output)

    print(output)


def evaluate(directory):
    """Evaluate object trajectories and LiDAR recording quality."""
    directory = Path(directory)
    metadata, commands, ground_truth = load_data(directory)

    start = metadata['motion_start']
    end = metadata['motion_end']

    results = {}

    for obj in metadata['scenario']['objects']:
        object_id = obj['id']
        results[object_id] = evaluate_object(object_id, commands, ground_truth, start, end)

    metrics = {object_id: result['metrics'] for object_id, result in results.items()}
    metrics['lidar'] = evaluate_lidar(directory)

    plot_evaluation(directory, results, start)
    save_metrics(directory, metrics)


def main():
    """Parse command-line arguments and run the evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    args = parser.parse_args()

    evaluate(args.directory)


if __name__ == '__main__':
    main()