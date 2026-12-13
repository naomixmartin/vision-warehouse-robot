"""Render map growth, trajectory, and coverage from saved exploration snapshots."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.animation import FuncAnimation, PillowWriter


def read_snapshot(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def bounds(snapshot):
    h, w = snapshot['grid'].shape
    x, y, a = snapshot['origin']
    resolution = float(snapshot['resolution'])
    c, s = np.cos(a), np.sin(a)
    corners = np.array([[0, 0], [w*resolution, 0], [w*resolution, h*resolution], [0, h*resolution]]) @ np.array([[c, s], [-s, c]]) + [x, y]
    return corners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--max-frames', type=int, default=180)
    parser.add_argument('--fps', type=int, default=8)
    args = parser.parse_args()
    if args.max_frames < 2 or args.fps < 1:
        parser.error('Invalid animation parameters')
    directory = args.directory
    paths = sorted((directory/'snapshots').glob('*.npz'))
    if not paths:
        parser.error('No exploration snapshots found')
    trajectory = np.loadtxt(directory/'trajectory.csv', delimiter=',', skiprows=1, ndmin=2)
    coverage = np.loadtxt(directory/'coverage.csv', delimiter=',', skiprows=1, ndmin=2)
    times = np.asarray([float(read_snapshot(p)['time']) for p in paths])
    paths = [paths[i] for i in np.argsort(times, kind='stable')]
    indices = np.unique(np.linspace(0, len(paths)-1, min(len(paths), args.max_frames), dtype=int))
    selected = [paths[i] for i in indices]
    # use common world-coordinate limits even when the SLAM grid expands or changes origin
    corners = np.concatenate([bounds(read_snapshot(p)) for p in selected])
    low, high = corners.min(axis=0)-0.5, corners.max(axis=0)+0.5
    start_time = float(times.min())
    fig, ax = plt.subplots(figsize=(7, 7))

    def draw(index):
        snapshot = read_snapshot(selected[index])
        ax.clear()
        grid = snapshot['grid']
        h, w = grid.shape
        r = float(snapshot['resolution'])
        x, y, a = snapshot['origin']
        t = float(snapshot['time'])
        image = np.where(grid == 1, 0.0, np.where(grid == 0, 1.0, 0.65))
        transform = Affine2D().rotate(a).translate(x, y) + ax.transData
        ax.imshow(image, origin='lower', extent=(0, w*r, 0, h*r), transform=transform, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        if trajectory.size:
            history = trajectory[trajectory[:, 0] <= t]
            if len(history):
                ax.plot(history[:, 1], history[:, 2], '-', linewidth=1.0, label='Estimated trajectory')
        path = snapshot['path']
        if len(path) and np.isfinite(snapshot['goal']).all():
            ax.plot(*path.T, '--', linewidth=1.2, label='Active planned path')
            ax.scatter(*snapshot['goal'], marker='*', s=80, label='Frontier goal')
        pose = snapshot['pose']
        if np.isfinite(pose).all():
            ax.arrow(pose[0], pose[1], 0.35*np.cos(pose[2]), 0.35*np.sin(pose[2]), width=0.05, length_includes_head=True)
        area = np.count_nonzero(grid == 0)*r*r
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect='equal', xlabel='Map x (m)', ylabel='Map y (m)', title=f'Autonomous exploration | {t-start_time:.0f} s | {area:.1f} m² free')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout()

    draw(len(selected)-1)
    fig.savefig(directory/'exploration_final.png', dpi=160)
    FuncAnimation(fig, draw, frames=len(selected), interval=1000/args.fps).save(directory/'exploration.gif', writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    if coverage.size:
        fig, ax = plt.subplots(figsize=(8, 4))
        t = coverage[:, 0]-coverage[0, 0]
        ax.plot(t, coverage[:, 4], label='Free area')
        ax.plot(t, coverage[:, 5], label='Known area')
        ax.set(xlabel='Simulation elapsed (s)', ylabel='Mapped area (m²)', title='Map growth')
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory/'coverage.png', dpi=160)
        plt.close(fig)
    print(f'Visualizations saved to {directory}')


if __name__ == '__main__':
    main()
