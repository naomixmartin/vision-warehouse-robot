import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN

from robotics.static_map import StaticOccupancyMap
from robotics.lidar_detection import compose_pose, scan_geometry, cluster_points
from experiments.perception.lidar_tracking_test import load_recordings

def euclidean_labels(points, epsilon):
    """Find connected components of the spatial neighborhood graph."""
    if not len(points):
        return np.empty(0, dtype=int)
    graph = cdist(points, points) <= epsilon
    return connected_components(graph, directed=False)[1]


def split_labels(points, labels, min_points):
    """Return accepted clusters and rejected points."""
    clusters = [points[labels == label] for label in np.unique(labels) if label >= 0]
    accepted = [cluster for cluster in clusters if len(cluster) >= min_points]
    rejected = [points[labels < 0]] + [cluster for cluster in clusters if len(cluster) < min_points]
    return accepted, np.concatenate(rejected, axis=0)


def compare_scan(points, indices, distances, scan_length, angle_increment, epsilons, min_points, dbscan_min_samples):
    """Compare methods on identical foreground points."""
    baseline = cluster_points(points, indices, distances, scan_length, angle_increment, min_points=1)
    accepted = [cluster for cluster in baseline if len(cluster) >= min_points]
    rejected = np.concatenate([np.empty((0, 2))] + [cluster for cluster in baseline if len(cluster) < min_points])
    results = {('adaptive', 0.0): (accepted, rejected)}
    for epsilon in epsilons:
        results[('euclidean', epsilon)] = split_labels(points, euclidean_labels(points, epsilon), min_points)
        labels = DBSCAN(eps=epsilon, min_samples=dbscan_min_samples).fit_predict(points) if len(points) else np.empty(0, dtype=int)
        results[('dbscan', epsilon)] = split_labels(points, labels, min_points)
    return results


def draw_frame(ax, occupied, points, result, bounds, title):
    """Display clusters without persistent identities or tracking predictions."""
    ax.clear()
    ax.scatter(*occupied.T, s=2, c='lightgray', alpha=0.5)
    ax.scatter(*points.T, s=7, c='gray', alpha=0.5)
    clusters, rejected = result
    colors = plt.get_cmap('tab20')
    for i, cluster in enumerate(clusters):
        ax.scatter(*cluster.T, s=18, color=colors(i % 20))
        center = cluster.mean(axis=0)
        ax.annotate(str(len(cluster)), center, xytext=(3, 4), textcoords='offset points', fontsize=7, clip_on=True)
    ax.scatter(*rejected.T, s=14, marker='x', c='black')
    xmin, xmax, ymin, ymax = bounds
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect='equal', title=f'{title}\n{len(clusters)} clusters | {len(rejected)} rejected points', xlabel='Map x (m)', ylabel='Map y (m)')
    ax.grid(alpha=0.15)


def draw_comparison(frame, fig, axes, records, occupied, bounds, epsilon, dbscan_min_samples, phases, timestamps, first_frame):
    """Draw all three clustering methods for one scan."""
    points, results = records[frame]
    keys = [('adaptive', 0.0), ('euclidean', epsilon), ('dbscan', epsilon)]
    titles = ['Original adaptive', f'Euclidean: {epsilon:.2f} m', f'DBSCAN: {epsilon:.2f} m, min={dbscan_min_samples}']
    for ax, key, title in zip(axes, keys, titles):
        draw_frame(ax, occupied, points, results[key], bounds, title)
    fig.suptitle(f'{phases[frame]} | t={timestamps[frame] - timestamps[first_frame]:.2f}s | scan {frame} | {len(points)} foreground points')


def export_comparison(output, epsilon, sampled, records, occupied, bounds, fps, dbscan_min_samples, phases, timestamps, first_frame):
    """Export one GIF and release its figure before exporting the next."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), constrained_layout=True)
    path = output / f'comparison_eps_{epsilon:.2f}.gif'
    print(f'Exporting {path.name}', flush=True)
    animation = FuncAnimation(fig, draw_comparison, frames=sampled, fargs=(fig, axes, records, occupied, bounds, epsilon, dbscan_min_samples, phases, timestamps, first_frame), repeat=False, cache_frame_data=False)
    try:
        animation.save(path, writer=PillowWriter(fps=fps), dpi=85)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--map', default='maps/warehouse.yaml')
    parser.add_argument('--epsilons', nargs='+', type=float, default=[0.10, 0.15, 0.20, 0.25, 0.30])
    parser.add_argument('--display-epsilon', type=float, default=None, help='Export only this threshold instead of all thresholds')
    parser.add_argument('--min-points', type=int, default=2)
    parser.add_argument('--dbscan-min-samples', type=int, default=3)
    parser.add_argument('--static-tolerance', type=float, default=0.12)
    parser.add_argument('--map-from-odom', nargs=3, type=float, default=[0., 0., 0.])
    parser.add_argument('--bounds', nargs=4, type=float, default=[2.5, 7., -2.5, 2.5])
    parser.add_argument('--fps', type=int, default=5)
    args = parser.parse_args()
    if min(args.epsilons + ([args.display_epsilon] if args.display_epsilon is not None else [])) <= 0 or min(args.min_points, args.dbscan_min_samples, args.fps) < 1:
        parser.error('Distances, point counts and fps must be positive')
    epsilons = sorted(set(args.epsilons + ([args.display_epsilon] if args.display_epsilon is not None else [])))
    display_epsilons = epsilons if args.display_epsilon is None else [args.display_epsilon]
    output = args.directory / 'lidar_cluster_comparison'
    output.mkdir(exist_ok=True)
    occupancy_map = StaticOccupancyMap(args.map)
    ranges, timestamps, phases, poses, valid, params, lidar_pose = load_recordings(args.directory, 0.25)
    poses = np.array([compose_pose(args.map_from_odom, pose) for pose in poses])
    frames = np.flatnonzero(valid)
    if not len(frames):
        raise ValueError('No synchronized scans')
    motion = frames[np.asarray(phases)[frames] == 'motion']
    if not len(motion):
        motion = frames
    targets = np.arange(timestamps[motion[0]], timestamps[motion[-1]] + 1e-9, 1 / args.fps)
    sampled = np.unique(motion[np.minimum(np.searchsorted(timestamps[motion], targets), len(motion) - 1)])
    sample_set = set(sampled)
    records, rows = {}, []
    for frame in frames:
        points, indices, distances, _ = scan_geometry(ranges[frame], params, poses[frame], lidar_pose)
        foreground, _, _ = occupancy_map.classify(points, args.static_tolerance)
        points = points[foreground]
        results = compare_scan(points, indices[foreground], distances[foreground], len(ranges[frame]), params['angle_increment'], epsilons, args.min_points, args.dbscan_min_samples)
        for (method, epsilon), (clusters, rejected) in results.items():
            rows.append({'frame': frame, 'timestamp': timestamps[frame], 'phase': phases[frame], 'method': method, 'epsilon_m': epsilon, 'foreground_points': len(points), 'clusters': len(clusters), 'rejected_points': len(rejected), 'retained_fraction': 1 - len(rejected) / len(points) if len(points) else np.nan, 'cluster_sizes': ';'.join(str(len(c)) for c in clusters)})
        if frame in sample_set:
            records[frame] = (points, results)
    table = pd.DataFrame(rows)
    table.to_csv(output / 'clustering_comparison.csv', index=False)
    summary = table.groupby(['phase', 'method', 'epsilon_m'])[['clusters', 'rejected_points', 'retained_fraction']].mean()
    summary.to_csv(output / 'clustering_summary.csv')
    print(summary.to_string())
    r, c = np.nonzero(occupancy_map.occupied)
    occupied = occupancy_map.grid_to_world(r, c)
    xmin, xmax, ymin, ymax = args.bounds
    occupied = occupied[(occupied[:, 0] >= xmin) & (occupied[:, 0] <= xmax) & (occupied[:, 1] >= ymin) & (occupied[:, 1] <= ymax)]
    for epsilon in display_epsilons:
        export_comparison(output, epsilon, sampled, records, occupied, args.bounds, args.fps, args.dbscan_min_samples, phases, timestamps, motion[0])
    print(f'Saved comparison to {output}')


if __name__ == '__main__':
    main()
