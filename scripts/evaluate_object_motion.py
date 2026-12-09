import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def evaluate(directory):
    directory = Path(directory)
    meta = json.loads((directory / 'metadata.json').read_text())
    if not meta['completed']:
        raise ValueError('Experiment incomplete')
    commands = pd.read_csv(directory / 'object_commands.csv')
    truth = pd.read_csv(directory / 'object_ground_truth.csv')
    start, end = meta['motion_start'], meta['motion_end']
    metrics = {}
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for obj in meta['scenario']['objects']:
        name = obj['id']
        c = commands[commands.object_id == name].sort_values('timestamp').drop_duplicates('timestamp')
        g = truth[truth.object_id == name].sort_values('timestamp').drop_duplicates('timestamp')
        g = g[g.timestamp.between(max(start, c.timestamp.min()), min(end, c.timestamp.max()))]
        if len(g) < 2:
            raise ValueError(f'Insufficient samples for {name}')
        t = g.timestamp.to_numpy()
        actual = g[['x', 'y', 'z']].to_numpy()
        expected = np.column_stack([np.interp(t, c.timestamp, c[a]) for a in 'xyz'])
        error = np.linalg.norm(actual - expected, axis=1)
        gaps = np.diff(t)
        metrics[name] = {'samples': len(t), 'rate_hz': float((len(t)-1)/(t[-1]-t[0])), 'rmse_m': float(np.sqrt(np.mean(error**2))), 'mae_m': float(error.mean()), 'max_error_m': float(error.max()), 'max_gap_s': float(gaps.max()), 'first_sample_offset_s': float(t[0]-start), 'last_sample_offset_s': float(end-t[-1])}
        axes[0].plot(t-start, actual[:, 0], label=f'{name} x')
        axes[0].plot(t-start, actual[:, 1], '--', label=f'{name} y')
        axes[1].plot(t-start, error*1000, label=name)
    scans = np.load(directory / 'lidar_scans.npz')
    t = np.unique(scans['timestamps'][scans['phases']=='motion'])
    metrics['lidar'] = {'motion_scans': len(t), 'rate_hz': float((len(t)-1)/(t[-1]-t[0])) if len(t)>1 else None, 'max_gap_s': float(np.diff(t).max()) if len(t)>1 else None}
    for ax, label in zip(axes, ['World position (m)', 'Command vs actual error (mm)']):
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=.3)
    axes[1].set_xlabel('Simulation time since motion start (s)')
    fig.tight_layout()
    fig.savefig(directory / 'object_motion_evaluation.png', dpi=150)
    plt.close(fig)
    (directory / 'motion_metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    evaluate(parser.parse_args().directory)
