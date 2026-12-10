import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from robotics.lidar_detection import compose_pose, interpolate_poses, quaternion_yaw
from robotics.multi_object_tracking import gated_assignment


def load_truth(directory, timestamps):
    """Interpolate independent simulator object poses and velocities."""
    metadata = json.loads((directory / 'metadata.json').read_text())
    if not metadata['completed']:
        raise ValueError('Evaluation requires a completed experiment')

    truth = pd.read_csv(directory / 'object_ground_truth.csv')
    objects = metadata['scenario']['objects']
    positions, velocities, headings, available = [], [], [], []

    for obj in objects:
        rows = truth[truth.object_id == obj['id']].sort_values('timestamp').drop_duplicates('timestamp')
        if len(rows) < 2:
            raise ValueError(f'Insufficient ground truth for {obj["id"]}')

        times = rows.timestamp.to_numpy()
        xy = rows[['x', 'y']].to_numpy()
        velocity = np.gradient(xy, times, axis=0)
        positions.append(np.column_stack([np.interp(timestamps, times, xy[:, axis]) for axis in range(2)]))
        velocities.append(np.column_stack([np.interp(timestamps, times, velocity[:, axis]) for axis in range(2)]))
        headings.append(np.interp(timestamps, times, np.unwrap(quaternion_yaw(rows))))
        right = np.clip(np.searchsorted(times, timestamps), 1, len(times) - 1)
        available.append((timestamps >= times[0]) & (timestamps <= times[-1]) & (times[right] - times[right - 1] <= 0.25))

    return metadata, objects, np.stack(positions, axis=1), np.stack(velocities, axis=1), np.stack(headings, axis=1), np.stack(available, axis=1)


def ray_box_distance(origin, directions, center, yaw, size):
    """Find ray intersections with a planar oriented ground truth box."""
    c, s = np.cos(yaw), np.sin(yaw)
    inverse = np.array([[c, s], [-s, c]])
    local_origin = inverse @ (origin - center)
    local_directions = directions @ inverse.T
    half = np.asarray(size[:2]) / 2

    near = np.full(len(directions), -np.inf)
    far = np.full(len(directions), np.inf)
    valid = np.ones(len(directions), dtype=bool)
    for axis in range(2):
        direction = local_directions[:, axis]
        parallel = np.abs(direction) < 1e-10
        valid &= ~(parallel & (abs(local_origin[axis]) > half[axis]))
        denominator = np.where(parallel, 1.0, direction)
        t1 = (-half[axis] - local_origin[axis]) / denominator
        t2 = (half[axis] - local_origin[axis]) / denominator
        near = np.maximum(near, np.where(parallel, -np.inf, np.minimum(t1, t2)))
        far = np.minimum(far, np.where(parallel, np.inf, np.maximum(t1, t2)))

    hit = valid & (far >= np.maximum(near, 0))
    return np.where(hit, np.where(near >= 0, near, far), np.inf)


def visible_objects(ranges, scan_params, sensor_pose, objects, positions, headings, min_hits, hit_tolerance):
    """Label visible objects using actual ranges and ground truth ray intersections."""
    angles = scan_params['angle_min'] + np.arange(len(ranges)) * scan_params['angle_increment'] + sensor_pose[2]
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    distances = np.stack([ray_box_distance(sensor_pose[:2], directions, position, yaw, obj['size']) for obj, position, yaw in zip(objects, positions, headings)], axis=1)
    nearest = np.argmin(distances, axis=1)
    expected = distances[np.arange(len(ranges)), nearest]
    finite = np.isfinite(expected) & np.isfinite(ranges) & (ranges >= scan_params['range_min']) & (ranges <= scan_params['range_max'])
    hits = np.zeros(len(ranges), dtype=bool)
    hits[finite] = np.abs(ranges[finite] - expected[finite]) <= hit_tolerance
    counts = np.bincount(nearest[hits], minlength=len(objects))
    return counts >= min_hits, counts


def match_positions(observations, truth, gate):
    """Match estimated positions to evaluation labels within a distance gate."""
    cost = np.linalg.norm(observations[:, None, :] - truth[None, :, :], axis=2)
    return gated_assignment(cost, cost <= gate)


def summarize_counts(tp, fp, fn):
    """Calculate precision and recall from aggregate frame-level counts."""
    return {'true_positives': int(tp), 'false_positives': int(fp), 'false_negatives': int(fn), 'precision': float(tp / (tp + fp)) if tp + fp else None, 'recall': float(tp / (tp + fn)) if tp + fn else None}


def rmse(errors):
    """Return root mean squared Euclidean error or null if unmatched."""
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else None


def evaluate_frames(observations, tracks, detections, metadata, objects, positions, velocities, headings, available, robot_poses, robot_valid, scan_params, gate, min_hits, hit_tolerance):
    """Evaluate detection, tracking, identity, velocity, and visibility."""
    timestamps = observations['timestamps']
    valid = observations['valid'] & robot_valid & available.all(axis=1) & (observations['phases'] == 'motion')
    lidar_pose = np.array([*metadata['lidar_translation'][:2], metadata['lidar_yaw']])
    detection_groups = dict(tuple(detections.groupby('frame')))
    track_groups = dict(tuple(tracks.groupby('frame')))
    det_counts = np.zeros(3, dtype=int)
    track_counts = np.zeros(3, dtype=int)
    position_errors, velocity_errors = [], []
    previous_ids = {}
    was_matched = {}
    per_object = {obj['id']: {'frames': 0, 'visible_frames': 0, 'visible_detection_matches': 0, 'track_matches': 0, 'occluded_track_matches': 0, 'id_switches': 0, 'fragmentations': 0, 'position_errors': [], 'velocity_errors': []} for obj in objects}
    matched_rows, visibility_rows = [], []

    for frame in np.flatnonzero(valid):
        timestamp = timestamps[frame]
        truth = positions[frame]
        sensor = compose_pose(robot_poses[frame], lidar_pose)
        visible, hit_counts = visible_objects(observations['ranges'][frame], scan_params, sensor, objects, truth, headings[frame], min_hits, hit_tolerance)
        visible_indices = np.flatnonzero(visible)
        det = detection_groups.get(frame, detections.iloc[:0])
        track = track_groups.get(frame, tracks.iloc[:0])

        # detection recall is conditioned on sufficient actual lidar returns
        matches = match_positions(det[['x', 'y']].to_numpy(), truth[visible], gate)
        det_counts += [len(matches), len(det) - len(matches), len(visible_indices) - len(matches)]
        for _, j in matches:
            per_object[objects[visible_indices[j]]['id']]['visible_detection_matches'] += 1

        # confirmed tracks may persist through fully occluded frames
        matches = match_positions(track[['x', 'y']].to_numpy(), truth, gate)
        track_counts += [len(matches), len(track) - len(matches), len(objects) - len(matches)]
        matched_objects = set()
        for i, j in matches:
            obj_id = objects[j]['id']
            row = track.iloc[i]
            track_id = int(row.track_id)
            stats = per_object[obj_id]
            matched_objects.add(obj_id)
            if obj_id in previous_ids and previous_ids[obj_id] != track_id:
                stats['id_switches'] += 1
            if obj_id in previous_ids and not was_matched.get(obj_id, False):
                stats['fragmentations'] += 1
            previous_ids[obj_id] = track_id

            position_error = float(np.linalg.norm(row[['x', 'y']].to_numpy(dtype=float) - truth[j]))
            velocity_error = float(np.linalg.norm(row[['vx', 'vy']].to_numpy(dtype=float) - velocities[frame, j]))
            stats['track_matches'] += 1
            stats['occluded_track_matches'] += int(not visible[j])
            stats['position_errors'].append(position_error)
            stats['velocity_errors'].append(velocity_error)
            position_errors.append(position_error)
            velocity_errors.append(velocity_error)
            matched_rows.append([frame, timestamp, obj_id, track_id, row.x, row.y, *truth[j], position_error, velocity_error, bool(visible[j]), bool(row.matched)])

        for j, obj in enumerate(objects):
            obj_id = obj['id']
            stats = per_object[obj_id]
            stats['frames'] += 1
            stats['visible_frames'] += int(visible[j])
            was_matched[obj_id] = obj_id in matched_objects
            visibility_rows.append([frame, timestamp, obj_id, int(hit_counts[j]), bool(visible[j]), was_matched[obj_id]])

    for stats in per_object.values():
        stats['position_rmse_m'] = rmse(stats.pop('position_errors'))
        stats['velocity_rmse_mps'] = rmse(stats.pop('velocity_errors'))
        stats['visible_detection_recall'] = stats['visible_detection_matches'] / stats['visible_frames'] if stats['visible_frames'] else None
        occluded = stats['frames'] - stats['visible_frames']
        stats['occluded_track_coverage'] = stats['occluded_track_matches'] / occluded if occluded else None

    metrics = {
        'evaluated_frames': int(valid.sum()),
        'skipped_motion_frames': int(np.sum(observations['phases'] == 'motion') - valid.sum()),
        'match_gate_m': gate,
        'visibility_min_beams': min_hits,
        'visibility_hit_tolerance_m': hit_tolerance,
        'detection_visible_only': summarize_counts(*det_counts),
        'tracking_all_present_objects': summarize_counts(*track_counts),
        'position_rmse_m': rmse(position_errors),
        'velocity_rmse_mps': rmse(velocity_errors),
        'id_switches': sum(stats['id_switches'] for stats in per_object.values()),
        'fragmentations': sum(stats['fragmentations'] for stats in per_object.values()),
        'objects': per_object
    }
    matches = pd.DataFrame(matched_rows, columns=['frame', 'timestamp', 'object_id', 'track_id', 'x', 'y', 'truth_x', 'truth_y', 'position_error', 'velocity_error', 'visible', 'matched_detection'])
    visibility = pd.DataFrame(visibility_rows, columns=['frame', 'timestamp', 'object_id', 'lidar_hits', 'visible', 'track_matched'])
    return metrics, matches, visibility, valid


def plot_evaluation(output, matches, visibility, objects, positions, valid, motion_start):
    """Plot actual paths, matched estimates, and per-object visibility."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for j, obj in enumerate(objects):
        name = obj['id']
        xy = positions[valid, j]
        line, = axes[0].plot(xy[:, 0], xy[:, 1], '--', label=f'{name} truth')
        group = matches[matches.object_id == name]
        axes[0].scatter(group.x, group.y, color=line.get_color(), s=5, label=f'{name} estimate')
        group = visibility[visibility.object_id == name]
        axes[1].plot(group.timestamp - motion_start, group.lidar_hits, label=name)

    axes[0].set_aspect('equal')
    axes[0].set_xlabel('World / map x (m)')
    axes[0].set_ylabel('World / map y (m)')
    axes[0].set_title('Matched tracking positions versus actual centers')
    axes[1].set_xlabel('Motion time (s)')
    axes[1].set_ylabel('Ground-truth-consistent LiDAR returns')
    axes[1].set_title('Per-object LiDAR visibility')
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'tracking_evaluation.png', dpi=150)
    plt.close(fig)


def evaluate(directory, gate=0.45, min_hits=3, hit_tolerance=0.06, profile="lidar_tracking"):
    """Evaluate offline tracking without passing ground truth to the detector."""
    directory = Path(directory)
    output = directory / profile
    with np.load(output / 'observations.npz') as archive:
        observations = {key: archive[key] for key in archive.files}
    tracks = pd.read_csv(output / 'tracks.csv')
    detections = pd.read_csv(output / 'detections.csv')
    timestamps = observations['timestamps']
    metadata, objects, positions, velocities, headings, available = load_truth(directory, timestamps)
    robot = pd.read_csv(directory / 'robot_pose.csv')
    robot_poses, robot_valid = interpolate_poses(robot, timestamps)
    with np.load(directory / 'lidar_scans.npz') as scans:
        scan_params = {key: float(scans[key]) for key in ('angle_min', 'angle_increment', 'range_min', 'range_max')}

    metrics, matches, visibility, valid = evaluate_frames(observations, tracks, detections, metadata, objects, positions, velocities, headings, available, robot_poses, robot_valid, scan_params, gate, min_hits, hit_tolerance)
    if not metrics['evaluated_frames']:
        raise ValueError('No motion frames have synchronized tracking and ground truth')

    matches.to_csv(output / 'evaluation_matches.csv', index=False)
    visibility.to_csv(output / 'object_visibility.csv', index=False)
    (output / 'tracking_metrics.json').write_text(json.dumps(metrics, indent=2))
    plot_evaluation(output, matches, visibility, objects, positions, valid, metadata['motion_start'])
    print(json.dumps(metrics, indent=2))


def main():
    """Parse evaluation parameters."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--match-gate', type=float, default=0.45)
    parser.add_argument('--min-visible-hits', type=int, default=3)
    parser.add_argument('--hit-tolerance', type=float, default=0.06)
    parser.add_argument('--profile', default='lidar_tracking')
    args = parser.parse_args()
    if args.match_gate <= 0 or args.min_visible_hits < 1 or args.hit_tolerance <= 0:
        parser.error('Invalid evaluation parameters')
    evaluate(args.directory, args.match_gate, args.min_visible_hits, args.hit_tolerance, args.profile)


if __name__ == '__main__':
    main()
