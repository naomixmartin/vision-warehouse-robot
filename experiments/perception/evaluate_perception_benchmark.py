"""Evaluate saved stationary-robot LiDAR and RGB-D benchmarks without rerunning tracking."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/perception/object_motion_test'
SCENARIOS = ('pedestrian_crossing', 'pedestrian_crossing_identical', 'pedestrian_proximity', 'forklift_occlusion', 'camera_coverage', 'dense_warehouse')
PROFILES = {'lidar': 'lidar_tracking_benchmark', 'ray': 'lidar_tracking_ray_filter', 'depth': 'camera_depth_benchmark'}


def pose_matrix(row):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw]).as_matrix()
    matrix[:3, 3] = [row.x, row.y, row.z]
    return matrix


def camera_transform(directory, frame):
    """Resolve the static base-to-camera transform from the recorded TF graph."""
    graph = {}
    table = pd.read_csv(directory / 'transforms.csv')
    for row in table[table.static.astype(str).str.lower().isin(['true', '1'])].drop_duplicates(['parent_frame', 'child_frame']).itertuples():
        matrix = pose_matrix(row)
        graph.setdefault(row.parent_frame, []).append((row.child_frame, matrix))
        graph.setdefault(row.child_frame, []).append((row.parent_frame, np.linalg.inv(matrix)))
    queue, seen = [('base_link', np.eye(4))], set()
    while queue:
        name, matrix = queue.pop(0)
        if name == frame:
            return matrix
        if name in seen:
            continue
        seen.add(name)
        queue.extend((child, matrix @ transform) for child, transform in graph.get(name, []) if child not in seen)
    raise ValueError(f'No static transform from base_link to {frame}')


def interpolate(table, times):
    table = table.sort_values('timestamp').drop_duplicates('timestamp')
    t = table.timestamp.to_numpy()
    if len(t) < 2:
        raise ValueError('Insufficient ground truth poses')
    right = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    valid = (times >= t[0]) & (times <= t[-1]) & (t[right] - t[right - 1] <= 0.25)
    xyz = np.column_stack([np.interp(times, t, table[c]) for c in ('x', 'y', 'z')])
    yaw = Rotation.from_quat(table[['qx', 'qy', 'qz', 'qw']].to_numpy()).as_euler('xyz')[:, 2]
    return xyz, np.interp(times, t, np.unwrap(yaw)), valid


def footprint_distances(points, centers, yaws, sizes):
    """Distance to the exterior of each oriented ground-truth footprint."""
    delta = points[:, None, :] - centers[None, :, :2]
    c, s = np.cos(yaws), np.sin(yaws)
    local = np.stack((delta[:, :, 0] * c + delta[:, :, 1] * s, -delta[:, :, 0] * s + delta[:, :, 1] * c), axis=-1)
    outside = np.maximum(np.abs(local) - sizes[None, :, :2] / 2, 0)
    return np.linalg.norm(outside, axis=-1), np.linalg.norm(delta, axis=-1)


def associate(points, centers, yaws, sizes, gate):
    if not len(points):
        return []
    outside, center = footprint_distances(points, centers, yaws, sizes)
    valid = outside <= gate
    cost = outside + 0.1 * center
    rows, cols = linear_sum_assignment(np.where(valid, cost, 1e9))
    return [(i, j) for i, j in zip(rows, cols) if valid[i, j]]


def support_counts(points, centers, yaws, sizes, tolerance):
    if not len(points):
        return np.zeros(len(centers), dtype=int)
    outside, distance = footprint_distances(points, centers, yaws, sizes)
    eligible = outside <= tolerance
    if points.shape[1] != 2:
        raise ValueError('Support points must be planar')
    nearest = np.argmin(np.where(eligible, outside + 0.1 * distance, np.inf), axis=1)
    return np.bincount(nearest[eligible.any(axis=1)], minlength=len(centers))


def counts(tp, fp, fn):
    return {'true_positives': int(tp), 'false_positives': int(fp), 'false_negatives': int(fn), 'precision': float(tp / (tp + fp)) if tp + fp else None, 'recall': float(tp / (tp + fn)) if tp + fn else None}


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values)))) if values else None


def world_xy(optical_xz, transform, height):
    """Recover planar positions at the reference height from optical X/Z."""
    r, t = transform[:3, :3], transform[:3, 3]
    # optical y is not tracked; solve world z = reference height
    if abs(r[2, 1]) < 0.5:
        raise ValueError('Camera is not approximately upright')
    x, z = optical_xz.T
    y = (height - t[2] - r[2, 0] * x - r[2, 2] * z) / r[2, 1]
    return (np.column_stack((x, y, z)) @ r.T + t)[:, :2]


def evaluate(directory, profile, modality, gate=0.20, support_tolerance=0.15):
    output = directory / profile
    metadata = json.loads((directory / 'metadata.json').read_text())
    if not metadata['completed']:
        raise ValueError('Incomplete recording')
    objects = metadata['scenario']['objects']
    sizes = np.asarray([o['size'] for o in objects], dtype=float)
    truth = pd.read_csv(directory / 'object_ground_truth.csv')
    robot = pd.read_csv(directory / 'robot_pose.csv').sort_values('timestamp')
    # this evaluator intentionally covers the stationary benchmark, not moving-camera evaluation
    if np.ptp(robot.x) > 0.02 or np.ptp(robot.y) > 0.02:
        raise ValueError('Stationary robot evaluation requires a stationary recording')
    base = pose_matrix(robot.iloc[0])
    if modality == 'depth':
        frame_counts = pd.read_csv(output / 'depth_track_counts.csv')
        times = frame_counts.timestamp.to_numpy()
        tracks = pd.read_csv(output / 'depth_tracks.csv')
        detections = pd.read_csv(output / 'depth_clusters.csv')
        if detections.epsilon_m.nunique() > 1:
            raise ValueError('Expected one clustering epsilon for tracking')
        manifest = pd.read_csv(directory / 'depth_frames.csv').drop_duplicates('timestamp').set_index('timestamp')
        frame = manifest.frame_id.iloc[0]
        info = json.loads((directory / 'camera_info.json').read_text())[frame][0]
        if any(abs(x) > 1e-9 for x in info['d']):
            raise ValueError('Undistorted depth required')
        k = info['k']
        camera = base @ camera_transform(directory, frame)
        u, v = np.meshgrid(np.arange(info['width'])[::2], np.arange(info['height'])[::2])
        coord = ['x_m', 'z_m']
        min_support = 10
    else:
        with np.load(output / 'observations.npz') as archive:
            mask = archive['valid'] & (archive['phases'] == 'motion')
            times = archive['timestamps'][mask]
            ranges = archive['ranges'][mask]
            poses = archive['robot_poses'][mask]
        with np.load(directory / 'lidar_scans.npz') as scans:
            angles = float(scans['angle_min']) + np.arange(ranges.shape[1]) * float(scans['angle_increment'])
            range_min, range_max = float(scans['range_min']), float(scans['range_max'])
        tracks = pd.read_csv(output / 'tracks.csv')
        detections = pd.read_csv(output / 'detections.csv')
        coord = ['x', 'y']
        min_support = 3
    positions, headings, available = [], [], []
    for obj in objects:
        xyz, yaw, valid = interpolate(truth[truth.object_id == obj['id']], times)
        positions.append(xyz)
        headings.append(yaw)
        available.append(valid)
    positions, headings = np.stack(positions, axis=1), np.stack(headings, axis=1)
    available = np.stack(available, axis=1).all(axis=1)
    dg = {round(t, 6): group for t, group in detections.groupby('timestamp')}
    tg = {round(t, 6): group for t, group in tracks.groupby('timestamp')}
    stats = {o['id']: {'frames': 0, 'supported_frames': 0, 'detections': 0, 'supported_detections': 0, 'tracks': 0, 'supported_tracks': 0, 'id_switches': 0, 'fragmentations': 0, 'position_errors': []} for o in objects}
    det_total, track_total = np.zeros(3, int), np.zeros(3, int)
    det_supported = track_supported = support_total = 0
    previous, active, errors, matches, support_rows = {}, {}, [], [], []
    for i in np.flatnonzero(available):
        time = times[i]
        centers, yaw = positions[i], headings[i]
        if modality == 'depth':
            row = manifest.loc[time]
            depth = np.load(directory / row.file)[::2, ::2]
            valid = np.isfinite(depth) & (depth > 0)
            z = depth[valid]
            optical = np.column_stack(((u[valid] - k[2]) * z / k[0], (v[valid] - k[5]) * z / k[4], z))
            world = optical @ camera[:3, :3].T + camera[:3, 3]
            # exclude floor/ceiling returns; model heights are approximate
            world = world[(world[:, 2] > 0.05) & (world[:, 2] < sizes[:, 2].max() + support_tolerance)]
            points = world[:, :2]
        else:
            r = ranges[i]
            valid = np.isfinite(r) & (r >= range_min) & (r <= range_max)
            # use independent simulator robot pose for support labels, not tracker odometry
            robot_yaw = Rotation.from_matrix(base[:3, :3]).as_euler('xyz')[2]
            sensor = base[:2, 3] + base[:2, :2] @ np.asarray(metadata['lidar_translation'][:2])
            a = angles[valid] + robot_yaw + metadata['lidar_yaw']
            points = sensor + np.column_stack((r[valid] * np.cos(a), r[valid] * np.sin(a)))
        hits = support_counts(points, centers, yaw, sizes, support_tolerance)
        supported = hits >= min_support
        support_total += int(supported.sum())
        det = dg.get(round(time, 6), detections.iloc[:0])
        track = tg.get(round(time, 6), tracks.iloc[:0])
        det_points, track_points = det[coord].to_numpy(), track[coord].to_numpy()
        if modality == 'depth':
            # tracked X/Z lacks vertical coordinate; evaluate at camera height
            det_points = world_xy(det_points, camera, camera[2, 3])
            track_points = world_xy(track_points, camera, camera[2, 3])
        dm = associate(det_points, centers, yaw, sizes, gate)
        tm = associate(track_points, centers, yaw, sizes, gate)
        det_total += [len(dm), len(det) - len(dm), len(objects) - len(dm)]
        track_total += [len(tm), len(track) - len(tm), len(objects) - len(tm)]
        dset, tset = {j for _, j in dm}, {j for _, j in tm}
        det_supported += sum(supported[j] for j in dset)
        track_supported += sum(supported[j] for j in tset)
        for j, obj in enumerate(objects):
            stat = stats[obj['id']]
            stat['frames'] += 1
            stat['supported_frames'] += int(supported[j])
            stat['detections'] += int(j in dset)
            stat['supported_detections'] += int(j in dset and supported[j])
            stat['tracks'] += int(j in tset)
            stat['supported_tracks'] += int(j in tset and supported[j])
            support_rows.append([time, obj['id'], hits[j], bool(supported[j]), j in dset, j in tset])
        for index, j in tm:
            name = objects[j]['id']
            track_id = int(track.iloc[index].track_id)
            stat = stats[name]
            if name in previous:
                stat['id_switches'] += int(previous[name] != track_id)
                stat['fragmentations'] += int(not active[name])
            previous[name] = track_id
            error = float(np.linalg.norm(track_points[index] - centers[j, :2]))
            errors.append(error)
            stat['position_errors'].append(error)
            matches.append([time, name, track_id, *track_points[index], *centers[j, :2], error, bool(supported[j])])
        active = {obj['id']: j in tset for j, obj in enumerate(objects)}
    if not available.any():
        raise ValueError('No synchronized ground truth frames')
    for stat in stats.values():
        stat['position_rmse_to_model_origin_m'] = rmse(stat.pop('position_errors'))
    metrics = {'evaluated_frames': int(available.sum()), 'skipped_frames': int((~available).sum()), 'footprint_gate_m': gate, 'support_tolerance_m': support_tolerance, 'min_support_points': min_support, 'detection_all_present': counts(*det_total), 'tracking_all_present': counts(*track_total), 'sensor_supported_object_frames': support_total, 'detection_sensor_supported_recall': float(det_supported / support_total) if support_total else None, 'tracking_sensor_supported_recall': float(track_supported / support_total) if support_total else None, 'position_rmse_to_model_origin_m': rmse(errors), 'id_switches': sum(s['id_switches'] for s in stats.values()), 'fragmentations': sum(s['fragmentations'] for s in stats.values()), 'objects': stats, 'limitations': 'Approximate oriented model footprints and raw sensor support, not exact visibility. Model-origin RMSE includes surface bias. All-present recall includes occluded and out-of-view objects. Identity changes counted across gaps. Stationary robot only.'}
    (output / 'tracking_metrics_v2.json').write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(matches, columns=['timestamp', 'object_id', 'track_id', 'x', 'y', 'truth_x', 'truth_y', 'position_error', 'sensor_supported']).to_csv(output / 'evaluation_matches_v2.csv', index=False)
    pd.DataFrame(support_rows, columns=['timestamp', 'object_id', 'support_points', 'sensor_supported', 'detected', 'tracked']).to_csv(output / 'object_support_v2.csv', index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=None)
    parser.add_argument('--modality', choices=('all', *PROFILES), default='all')
    parser.add_argument('--gate', type=float, default=0.20)
    parser.add_argument('--support-tolerance', type=float, default=0.15)
    parser.add_argument('--track-age-sweep', action='store_true', help='Evaluate depth baseline and track-age sweep profiles')
    parser.add_argument('--appearance', action='store_true', help='Compare the 1.6s depth baseline with appearance tracking')
    parser.add_argument('--appearance-sweep', action='store_true')
    args = parser.parse_args()
    if args.appearance_sweep:
        args.appearance = True
    if args.scenarios is None:
        args.scenarios = ('forklift_occlusion', 'camera_coverage') if args.appearance_sweep else SCENARIOS
    if args.appearance and (args.modality not in ('all', 'depth') or args.track_age_sweep):
        parser.error('--appearance requires depth evaluation without --track-age-sweep')
    if args.track_age_sweep and args.modality not in ('all', 'depth'):
        parser.error('--track-age-sweep requires depth evaluation')
    if args.gate <= 0 or args.support_tolerance < 0:
        parser.error('Invalid evaluation tolerances')
    summary, failures = [], []
    for scenario in args.scenarios:
        directory = DATA / scenario
        selections = [('depth', prefix) for prefix in (PROFILES['depth'], 'camera_depth_age_1.2s', 'camera_depth_age_1.6s', 'camera_depth_age_2.0s')] if args.track_age_sweep else PROFILES.items()
        if args.appearance:
            selections = [('depth', prefix) for prefix in ('camera_depth_age_1.6s', 'camera_depth_appearance')]
        if args.appearance_sweep:
            selections += [('depth', f'camera_depth_appearance_{trial}') for trial in ('A', 'B', 'C', 'D')]
        for kind, prefix in selections:
            if args.modality not in ('all', kind):
                continue
            profiles = sorted(p.name for p in directory.glob(prefix + '*') if p.is_dir() and (p.name == prefix or p.name[len(prefix):].lstrip('_').isdigit()))
            if not profiles:
                failures.append(f'{scenario}/{prefix}: no saved profiles')
            for profile in profiles:
                try:
                    metrics = evaluate(directory, profile, 'depth' if kind == 'depth' else 'lidar', args.gate, args.support_tolerance)
                    row = {'scenario': scenario, 'profile': profile, 'precision': metrics['tracking_all_present']['precision'], 'all_present_recall': metrics['tracking_all_present']['recall'], 'supported_recall': metrics['tracking_sensor_supported_recall'], 'detection_precision': metrics['detection_all_present']['precision'], 'detection_supported_recall': metrics['detection_sensor_supported_recall'], 'rmse_m': metrics['position_rmse_to_model_origin_m'], 'id_switches': metrics['id_switches'], 'fragmentations': metrics['fragmentations']}
                    summary.append(row)
                    print(f'Evaluated {scenario}/{profile}', flush=True)
                except (OSError, ValueError, KeyError, IndexError) as error:
                    failures.append(f'{scenario}/{profile}: {error}')
    if summary:
        table = pd.DataFrame(summary)
        print(table.to_string(index=False))
        filename = 'track_age_summary.csv' if args.track_age_sweep else 'evaluation_summary_v2.csv'
        if args.appearance:
            filename = 'appearance_sweep_summary.csv' if args.appearance_sweep else 'appearance_summary.csv'
        table.to_csv(DATA / filename, index=False)
    for failure in failures:
        print(f'FAILED: {failure}')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
