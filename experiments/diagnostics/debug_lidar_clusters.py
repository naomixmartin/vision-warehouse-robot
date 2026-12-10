import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

from robotics.static_map import StaticOccupancyMap
from robotics.lidar_detection import compose_pose, scan_geometry, cluster_points
from experiments.perception.lidar_tracking_test import load_recordings

def inspect_scan(ranges, params, pose, lidar_pose, occupancy_map, tolerance, min_points):
    """Run the existing detector's spatial stages without tracking."""
    points, indices, distances, _ = scan_geometry(ranges, params, pose, lidar_pose)
    foreground, static, unknown = occupancy_map.classify(points, tolerance)
    clusters = cluster_points(points[foreground], indices[foreground], distances[foreground], len(ranges), params['angle_increment'], min_points=1)
    accepted = [cluster for cluster in clusters if len(cluster) >= min_points]
    rejected = [cluster for cluster in clusters if len(cluster) < min_points]
    return points, foreground, static, unknown, accepted, rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--map', default='maps/warehouse.yaml')
    parser.add_argument('--static-tolerance', type=float, default=0.12)
    parser.add_argument('--min-points', type=int, default=2)
    parser.add_argument('--map-from-odom', nargs=3, type=float, default=[0., 0., 0.])
    parser.add_argument('--bounds', nargs=4, type=float, default=[2.5, 7., -2.5, 2.5], metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'))
    parser.add_argument('--fps', type=int, default=5)
    args = parser.parse_args()
    output = args.directory / 'lidar_debug'
    output.mkdir(exist_ok=True)
    occupancy_map = StaticOccupancyMap(args.map)
    ranges, timestamps, phases, poses, valid, params, lidar_pose = load_recordings(args.directory, 0.25)
    poses = np.array([compose_pose(args.map_from_odom, pose) for pose in poses])
    frames = np.flatnonzero(valid)
    if not len(frames):
        raise ValueError('No synchronized LiDAR scans')
    rows = []
    records = {}
    # sample by simulation time, not scan index
    targets = np.arange(timestamps[frames[0]], timestamps[frames[-1]] + 1e-9, 1 / args.fps)
    sampled = np.unique(frames[np.minimum(np.searchsorted(timestamps[frames], targets), len(frames) - 1)])
    sample_set = set(sampled)
    for frame in frames:
        result = inspect_scan(ranges[frame], params, poses[frame], lidar_pose, occupancy_map, args.static_tolerance, args.min_points)
        points, foreground, static, unknown, accepted, rejected = result
        rows.append({'frame': frame, 'timestamp': timestamps[frame], 'phase': phases[frame], 'valid_points': len(points), 'foreground_points': int(foreground.sum()), 'static_points': int(static.sum()), 'unknown_points': int(unknown.sum()), 'accepted_clusters': len(accepted), 'rejected_clusters': len(rejected), 'cluster_sizes': ';'.join(str(len(c)) for c in accepted)})
        if frame in sample_set:
            records[frame] = result
    table = pd.DataFrame(rows)
    table.to_csv(output / 'scan_diagnostics.csv', index=False)
    print(table.groupby('phase')[['valid_points', 'foreground_points', 'accepted_clusters', 'rejected_clusters']].mean().to_string())
    xmin, xmax, ymin, ymax = args.bounds
    r, c = np.nonzero(occupancy_map.occupied)
    occupied = occupancy_map.grid_to_world(r, c)
    occupied = occupied[(occupied[:, 0] >= xmin) & (occupied[:, 0] <= xmax) & (occupied[:, 1] >= ymin) & (occupied[:, 1] <= ymax)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), constrained_layout=True)
    colors = plt.get_cmap('tab20')

    def draw(frame):
        points, foreground, static, unknown, accepted, rejected = records[frame]
        for ax, title in zip(axes, ['Raw LiDAR returns', 'Map subtraction', 'Spatial clusters (no tracker)']):
            ax.clear()
            ax.scatter(occupied[:, 0], occupied[:, 1], s=2, c='lightgray', alpha=0.6)
            ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect='equal', title=title, xlabel='Map x (m)', ylabel='Map y (m)')
            ax.grid(alpha=0.15)
        axes[0].scatter(*points.T, s=9, c='black')
        axes[1].scatter(*points[static].T, s=8, c='gray', label='Static')
        axes[1].scatter(*points[unknown].T, s=8, c='orange', label='Unknown')
        axes[1].scatter(*points[foreground].T, s=12, c='red', label='Foreground')
        axes[1].legend(loc='upper left', fontsize=7)
        for i, cluster in enumerate(accepted):
            axes[2].scatter(*cluster.T, s=20, color=colors(i % 20))
            center = cluster.mean(axis=0)
            if xmin <= center[0] <= xmax and ymin <= center[1] <= ymax:
                axes[2].annotate(f'{i + 1}:{len(cluster)}', center, xytext=(4, 4), textcoords='offset points', fontsize=7)
        for cluster in rejected:
            axes[2].scatter(*cluster.T, s=18, marker='x', c='gray')
        fig.suptitle(f'{phases[frame]} | t={timestamps[frame] - timestamps[frames[0]]:.2f}s | scan {frame} | {len(accepted)} accepted / {len(rejected)} rejected clusters (whole scan)')

    animation = FuncAnimation(fig, draw, frames=sampled, repeat=False, cache_frame_data=False)
    animation.save(output / 'cluster_debug.gif', writer=PillowWriter(fps=args.fps), dpi=85)
    plt.close(fig)
    print(f'Saved diagnostics to {output}')


if __name__ == '__main__':
    main()
