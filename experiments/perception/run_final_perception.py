"""Regenerate and evaluate finalized stationary warehouse perception experiments."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from experiments.perception.evaluate_perception_benchmark import camera_transform, pose_matrix, interpolate, footprint_distances, support_counts, world_xy
from robotics.lidar_detection import compose_pose, interpolate_poses

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/perception/object_motion_test'
SCENARIOS = ('20261210_000457', 'pedestrian_crossing', 'pedestrian_crossing_identical', 'pedestrian_proximity', 'forklift_occlusion', 'camera_coverage', 'dense_warehouse')
METHODS = ('lidar', 'camera', 'fusion')
LABELS = {'lidar': 'LiDAR', 'camera': 'RGB-D', 'fusion': 'LiDAR + depth'}
COLORS = {'lidar': '#2563eb', 'camera': '#0d9488', 'fusion': '#9333ea'}
GIFS = {'lidar': 'lidar_tracking.gif', 'camera': 'depth_tracking.gif', 'fusion': 'fusion_tracking.gif'}


def write_json(path, value):
    """Save portable JSON without NaN or Infinity."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def ratio(a, b):
    return float(a / b) if b else None


def read_json(path):
    return json.loads(path.read_text())


def run_methods(directory, staging, temporary):
    """Run existing experiment entry points without changing prior recording outputs."""
    configs = {key: read_json(ROOT / 'configs' / folder / 'stationary_robot.json') for key, folder in (('lidar', 'lidar_tracking'), ('camera', 'camera_tracking'), ('fusion', 'fusion_tracking'))}
    configs['lidar'].update(ray_filter=True, track_guided=True, guide_radius=0.65, tracking_only=False, no_gif=False, debug=False, no_publish=True)
    configs['camera'].update(depth_tracking=True, diagnostics=False, depth_diagnostics=False, foreground='depth', depth_epsilons=[0.4], appearance=True, max_age=1.6, appearance_weight=0.5, appearance_gate=0.70, reid_gate=0.70, reid_margin=0.05, reid_age=5.0, reid_speed=1.5, no_publish=True)
    configs['fusion'].update(lidar_config=str(temporary / 'lidar.json'), camera_config=str(temporary / 'camera.json'))
    modules = {'lidar': 'lidar_tracking_test', 'camera': 'camera_tracking_test', 'fusion': 'fusion_tracking_test'}
    for method in METHODS:
        config = configs[method]
        config.pop('publish_results', None)
        profile = f'final_{method}_{uuid.uuid4().hex[:10]}'
        config['profile'] = profile
        if method != 'fusion':
            config['directory'] = str(directory)
        path = temporary / f'{method}.json'
        write_json(path, config)
        command = [sys.executable, '-m', f'experiments.perception.{modules[method]}']
        if method == 'fusion':
            command.append(str(directory))
        command += ['--config', str(path)]
        print(f'\n=== {directory.name}: {LABELS[method]} ===', flush=True)
        source = directory / profile
        try:
            subprocess.run(command, cwd=ROOT, check=True)
            if not (source / GIFS[method]).is_file():
                raise RuntimeError(f'Missing GIF: {source / GIFS[method]}')
            shutil.copytree(source, staging / method)
            # preserve the resolved configuration rather than relying on temporary paths
            saved = dict(config)
            if method == 'fusion':
                saved.update(lidar_config=configs['lidar'], camera_config=configs['camera'])
            write_json(staging / method / 'run_config.json', saved)
        finally:
            if source.is_dir():
                shutil.rmtree(source)


def latest_indices(source, target, max_age):
    """Select the most recent available observation, never a future observation."""
    idx = np.searchsorted(source, target, side='right') - 1
    safe = np.maximum(idx, 0)
    return safe, (idx >= 0) & (target - source[safe] <= max_age + 1e-9)


def grouped(table, key):
    return {value: rows for value, rows in table.groupby(key, sort=False)}


def frame_sources(staging, camera):
    """Load complete event timelines, including frames with no tracks."""
    result = {}
    folder = staging / 'lidar'
    with np.load(folder / 'observations.npz') as archive:
        indices = np.flatnonzero(archive['valid'] & (archive['phases'] == 'motion'))
        times = archive['timestamps'][indices]
    table = pd.read_csv(folder / 'tracks.csv')
    result['lidar'] = (times, indices, grouped(table, 'frame'), table, ['x', 'y'])
    folder = staging / 'camera'
    times = pd.read_csv(folder / 'depth_track_counts.csv').timestamp.to_numpy()
    table = pd.read_csv(folder / 'depth_tracks.csv')
    if len(table):
        table[['x_map', 'y_map']] = world_xy(table[['x_m', 'z_m']].to_numpy(), camera, camera[2, 3])
    else:
        table['x_map'], table['y_map'] = [], []
    result['camera'] = (times, times, grouped(table, 'timestamp'), table, ['x_map', 'y_map'])
    folder = staging / 'fusion'
    frames = pd.read_csv(folder / 'fusion_frames.csv')
    frames = frames[frames.phase == 'motion'].sort_values(['timestamp', 'event'])
    table = pd.read_csv(folder / 'fusion_tracks.csv')
    result['fusion'] = (frames.timestamp.to_numpy(), frames.event.to_numpy(), grouped(table, 'event'), table, ['x', 'y'])
    if any(not len(value[0]) for value in result.values()):
        raise ValueError('Missing motion-phase timeline')
    return result


def prepare_truth(directory, staging, hz, max_age):
    """Build shared sampling times, synchronized truth, and raw-sensor support labels."""
    metadata = read_json(directory / 'metadata.json')
    if not metadata.get('completed'):
        raise ValueError('Incomplete recording')
    objects = metadata['scenario']['objects']
    sizes = np.asarray([obj['size'] for obj in objects])
    robot = pd.read_csv(directory / 'robot_pose.csv').sort_values('timestamp')
    rotation = Rotation.from_quat(robot[['qx', 'qy', 'qz', 'qw']].to_numpy())
    if np.ptp(robot.x) > .02 or np.ptp(robot.y) > .02 or np.max((rotation[0].inv() * rotation).magnitude()) > .02:
        raise ValueError('This evaluator requires a stationary robot')
    base = pose_matrix(robot.iloc[0])
    depth = pd.read_csv(directory / 'depth_frames.csv').sort_values('timestamp').drop_duplicates('timestamp')
    depth = depth[depth.phase == 'motion'].reset_index(drop=True)
    frame = depth.frame_id.iloc[0]
    info = read_json(directory / 'camera_info.json')[frame][0]
    extrinsic = camera_transform(directory, frame)
    camera = base @ extrinsic
    odom = pd.read_csv(directory / 'odometry.csv')
    pose, valid_pose = interpolate_poses(odom, np.array([float(depth.timestamp.iloc[0])]), .25)
    if not valid_pose[0]:
        raise ValueError('No synchronized stationary camera pose')
    map_pose = compose_pose(read_json(staging / 'lidar' / 'run_config.json')['map_from_odom'], pose[0])
    x, y, angle = map_pose
    c, s = np.cos(angle), np.sin(angle)
    map_from_base = np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1]])
    estimated_camera = map_from_base @ extrinsic
    sources = frame_sources(staging, estimated_camera)
    start, end = metadata['motion_start'], metadata['motion_end']
    times = start + np.arange(int(np.floor((end - start) * hz)) + 1) / hz
    truth = pd.read_csv(directory / 'object_ground_truth.csv')
    interpolated = [interpolate(truth[truth.object_id == obj['id']], times) for obj in objects]
    centers = np.stack([item[0] for item in interpolated], axis=1)
    yaws = np.stack([item[1] for item in interpolated], axis=1)
    valid = np.stack([item[2] for item in interpolated], axis=1).all(axis=1)
    selection = {}
    for method, source in sources.items():
        selection[method], available = latest_indices(source[0], times, max_age)
        valid &= available
    with np.load(directory / 'lidar_scans.npz') as scans:
        order = np.argsort(scans['timestamps'], kind='stable')
        order = order[scans['phases'][order] == 'motion']
        lidar_times, ranges = scans['timestamps'][order], scans['ranges'][order]
        angles = float(scans['angle_min']) + np.arange(ranges.shape[1]) * float(scans['angle_increment'])
        range_min, range_max = float(scans['range_min']), float(scans['range_max'])
    li, lv = latest_indices(lidar_times, times, max_age)
    di, dv = latest_indices(depth.timestamp.to_numpy(), times, max_age)
    valid &= lv & dv
    if not valid.any():
        raise ValueError('No common evaluation timestamps')
    yaw = rotation[0].as_euler('xyz')[2]
    origin = base[:2, 3] + base[:2, :2] @ np.asarray(metadata['lidar_translation'][:2])
    angles += yaw + metadata['lidar_yaw']
    k = info['k']
    u, v = np.meshgrid(np.arange(info['width'])[::2], np.arange(info['height'])[::2])
    support = {}
    for i in np.flatnonzero(valid):
        r = ranges[li[i]]
        mask = np.isfinite(r) & (r >= range_min) & (r <= range_max)
        points = origin + np.column_stack((r[mask] * np.cos(angles[mask]), r[mask] * np.sin(angles[mask])))
        ls = support_counts(points, centers[i], yaws[i], sizes, .15) >= 3
        values = np.load(directory / depth.iloc[di[i]].file)[::2, ::2]
        mask = np.isfinite(values) & (values > 0)
        z = values[mask]
        optical = np.column_stack(((u[mask] - k[2]) * z / k[0], (v[mask] - k[5]) * z / k[4], z))
        world = optical @ camera[:3, :3].T + camera[:3, 3]
        points = world[(world[:, 2] > .05) & (world[:, 2] < sizes[:, 2].max() + .15), :2]
        ds = support_counts(points, centers[i], yaws[i], sizes, .15) >= 10
        support[i] = {'lidar': ls, 'camera': ds, 'fusion': ls | ds}
    return objects, sizes, times, centers, yaws, valid, selection, sources, support, estimated_camera


def match_points(points, centers, yaws, sizes, gate):
    """Maximize eligible match count, then minimize footprint and center distance."""
    outside, center = footprint_distances(points, centers, yaws, sizes)
    eligible = outside <= gate
    cost = outside + .1 * center
    if not eligible.any():
        return [], eligible
    penalty = (cost[eligible].max() + 1) * (min(cost.shape) + 1)
    rows, cols = linear_sum_assignment(np.where(eligible, cost, penalty))
    return [(int(a), int(b)) for a, b in zip(rows, cols) if eligible[a, b]], eligible


def tracking_metrics(method, truth_data, gate):
    """Evaluate all-present tracking and global identity assignment on shared timestamps."""
    objects, sizes, times, centers, yaws, valid, selection, sources, support, _ = truth_data
    source_times, keys, groups, table, coord = sources[method]
    object_ids = [obj['id'] for obj in objects]
    pred_ids = sorted(table.track_id.unique())
    columns = {tid: i for i, tid in enumerate(pred_ids)}
    identity = np.zeros((len(objects), len(pred_ids)), dtype=int)
    tp = fp = fn = switches = fragments = 0
    total_pred = total_gt = support_total = support_match = union_total = union_match = 0
    previous, active, errors, records, states, per_object = {}, {}, [], [], [], []
    object_stats = {name: dict(present=0, matched=0, supported=0, supported_matched=0, identity_switches=0, fragmentations=0) for name in object_ids}
    for i in np.flatnonzero(valid):
        index = selection[method][i]
        frame = groups.get(keys[index], table.iloc[:0])
        points = frame[coord].to_numpy(dtype=float)
        ids = frame.track_id.to_numpy()
        matches, eligible = match_points(points, centers[i], yaws[i], sizes, gate)
        total_pred += len(points)
        total_gt += len(objects)
        tp += len(matches)
        fp += len(points) - len(matches)
        fn += len(objects) - len(matches)
        for a, tid in enumerate(ids):
            identity[:, columns[tid]] += eligible[a].astype(int)
            states.append({'timestamp': times[i], 'source_timestamp': source_times[index], 'track_id': int(tid), 'x': points[a, 0], 'y': points[a, 1]})
        assigned = {b: a for a, b in matches}
        supported = support[i][method]
        union = support[i]['fusion']
        support_total += int(supported.sum())
        union_total += int(union.sum())
        for b, name in enumerate(object_ids):
            stat = object_stats[name]
            matched = b in assigned
            stat['present'] += 1
            stat['matched'] += int(matched)
            stat['supported'] += int(supported[b])
            stat['supported_matched'] += int(matched and supported[b])
            support_match += int(matched and supported[b])
            union_match += int(matched and union[b])
            per_object.append({'timestamp': times[i], 'object_id': name, 'truth_x': centers[i,b,0], 'truth_y': centers[i,b,1], 'tracked': matched, 'sensor_supported': bool(supported[b]), 'union_supported': bool(union[b])})
            if matched:
                a = assigned[b]
                tid = int(ids[a])
                if name in previous:
                    switch = int(previous[name] != tid)
                    fragment = int(not active[name])
                    switches += switch
                    fragments += fragment
                    stat['identity_switches'] += switch
                    stat['fragmentations'] += fragment
                previous[name] = tid
                error = float(np.linalg.norm(points[a] - centers[i,b,:2]))
                errors.append(error)
                records.append({'timestamp': times[i], 'object_id': name, 'track_id': tid, 'x': points[a,0], 'y': points[a,1], 'truth_x': centers[i,b,0], 'truth_y': centers[i,b,1], 'position_error_m': error})
            active[name] = matched
    rows, cols = linear_sum_assignment(-identity)
    idtp = int(identity[rows, cols].sum())
    idfp, idfn = total_pred - idtp, total_gt - idtp
    for stat in object_stats.values():
        stat['recall'] = ratio(stat['matched'], stat['present'])
        stat['supported_recall'] = ratio(stat['supported_matched'], stat['supported'])
    metrics = {'evaluated_frames': int(valid.sum()), 'true_positives': tp, 'false_positives': fp, 'false_negatives': fn, 'precision': ratio(tp, tp+fp), 'recall': ratio(tp,tp+fn), 'f1': ratio(2*tp,2*tp+fp+fn), 'idtp': idtp, 'idfp': idfp, 'idfn': idfn, 'idf1': ratio(2*idtp,2*idtp+idfp+idfn), 'mota': 1-(fp+fn+switches)/total_gt, 'identity_switches': switches, 'fragmentations': fragments, 'position_rmse_m': float(np.sqrt(np.mean(np.square(errors)))) if errors else None, 'position_error_p95_m': float(np.percentile(errors,95)) if errors else None, 'sum_squared_error_m2': float(np.square(errors).sum()), 'position_match_count': len(errors), 'sensor_supported_frames': support_total, 'sensor_supported_matches': support_match, 'sensor_supported_recall': ratio(support_match,support_total), 'union_supported_frames': union_total, 'union_supported_matches': union_match, 'union_supported_recall': ratio(union_match,union_total), 'objects': object_stats}
    return metrics, pd.DataFrame(records, columns=['timestamp','object_id','track_id','x','y','truth_x','truth_y','position_error_m']), pd.DataFrame(states, columns=['timestamp','source_timestamp','track_id','x','y']), pd.DataFrame(per_object)


def detection_metrics(directory, staging, method, truth_data, gate):
    """Score native sensor detections separately, including empty observation frames."""
    objects, sizes, _, _, _, _, _, sources, _, camera = truth_data
    metadata = read_json(directory / 'metadata.json')
    truth = pd.read_csv(directory / 'object_ground_truth.csv')
    folder = staging / method
    if method == 'lidar':
        source = sources[method]
        frames = pd.DataFrame({'timestamp': source[0], 'frame': source[1]})
        detections = pd.read_csv(folder / 'detections.csv')
        inputs = [('lidar', frames, detections, 'frame', ['x','y'])]
    elif method == 'camera':
        frames = pd.read_csv(folder / 'depth_track_counts.csv')
        detections = pd.read_csv(folder / 'depth_clusters.csv')
        if len(detections):
            # the detector saves full XYZ, so no height approximation is needed here
            detections[['x_map','y_map']] = (detections[['x_m','y_m','z_m']].to_numpy() @ camera[:3,:3].T + camera[:3,3])[:,:2]
        else:
            detections['x_map'], detections['y_map'] = [], []
        inputs = [('depth', frames, detections, 'timestamp', ['x_map','y_map'])]
    else:
        frames = pd.read_csv(folder / 'fusion_frames.csv')
        detections = pd.read_csv(folder / 'fusion_detections.csv')
        inputs = [(sensor, frames[(frames.sensor == sensor) & (frames.phase == 'motion')], detections[detections.sensor == sensor], 'event', ['x','y']) for sensor in ('lidar','depth')]
    results = {}
    for sensor, frames, detections, key, coord in inputs:
        frames = frames[(frames.timestamp >= metadata['motion_start']) & (frames.timestamp <= metadata['motion_end'])]
        times = frames.timestamp.to_numpy()
        if not len(times):
            raise ValueError(f'No motion detections timeline for {method}/{sensor}')
        samples = [interpolate(truth[truth.object_id == obj['id']], times) for obj in objects]
        centers = np.stack([item[0] for item in samples], axis=1)
        yaws = np.stack([item[1] for item in samples], axis=1)
        valid = np.stack([item[2] for item in samples], axis=1).all(axis=1)
        if not valid.any():
            raise ValueError(f'No synchronized detection ground truth for {method}/{sensor}')
        groups = grouped(detections, key)
        tp = fp = fn = 0
        keys = frames[key].to_numpy()
        for i in np.flatnonzero(valid):
            points = groups.get(keys[i], detections.iloc[:0])[coord].to_numpy(dtype=float)
            matches, _ = match_points(points, centers[i], yaws[i], sizes, gate)
            tp += len(matches)
            fp += len(points) - len(matches)
            fn += len(objects) - len(matches)
        results[sensor] = {'evaluated_frames': int(valid.sum()), 'true_positives': tp, 'false_positives': fp, 'false_negatives': fn, 'precision': ratio(tp,tp+fp), 'all_present_recall': ratio(tp,tp+fn), 'f1': ratio(2*tp,2*tp+fp+fn)}
    return results


def processing_metrics(folder, method):
    """Report measured timings with explicit timing scope rather than implied end-to-end latency."""
    if method == 'lidar':
        settings = read_json(folder / 'tracking_settings.json')
        return {'scope': 'LiDAR detector and tracker per valid scan', 'mean_ms': settings['mean_processing_ms'], 'p95_ms': settings['p95_processing_ms'], 'events': settings['processed_frames']}
    if method == 'camera':
        stats = read_json(folder / 'depth_tracking_stats.json')
        clusters = pd.read_csv(folder / 'depth_clustering_diagnostics.csv').clustering_ms
        return {'scope': 'DBSCAN and tracking only; excludes background subtraction, back-projection, image loading and appearance extraction', 'mean_clustering_ms': float(clusters.mean()), 'mean_tracking_ms': stats['mean_tracking_ms'], 'mean_ms': float(clusters.mean()) + stats['mean_tracking_ms'], 'p95_ms': None, 'events': stats['processed_frames'], 'appearance_reidentifications': stats.get('appearance_reidentifications', 0)}
    frames = pd.read_csv(folder / 'fusion_frames.csv')
    by_sensor = {sensor: {'mean_ms': float(group.processing_ms.mean()), 'p95_ms': float(group.processing_ms.quantile(.95)), 'events': len(group)} for sensor, group in frames.groupby('sensor')}
    return {'scope': 'Per-event detector and shared tracker, excludes GIF rendering; depth includes recorded depth loading', 'mean_ms': float(frames.processing_ms.mean()), 'p95_ms': float(frames.processing_ms.quantile(.95)), 'events': len(frames), 'by_sensor': by_sensor, 'extent_associations': len(pd.read_csv(folder / 'extent_association.csv'))}


def plot_bars(path, rows, categories, metric, ylabel, percent=False):
    """Plot grouped method comparisons with consistent colors and units."""
    fig, ax = plt.subplots(figsize=(max(7, 1.65*len(categories)), 4.8), layout='constrained')
    x = np.arange(len(categories))
    for j, method in enumerate(METHODS):
        values = [rows.get((category, method), {}).get(metric) for category in categories]
        values = np.array([np.nan if value is None else value for value in values], dtype=float)
        if percent:
            values *= 100
        bars = ax.bar(x + (j-1)*.25, values, width=.24, label=LABELS[method], color=COLORS[method])
        if len(categories) <= 2:
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.annotate(f'{value:.1f}' if percent else f'{value:.2f}', (bar.get_x()+bar.get_width()/2, value), xytext=(0,4), textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks(x, [category.replace('_','\n') if category != '20261210_000457' else 'Original\nwarehouse' for category in categories], fontsize=9)
    ax.set_ylabel(ylabel)
    if percent and metric != 'mota':
        ax.set_ylim(0, 112)
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper center', bbox_to_anchor=(.5,1.13), ncol=3, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_overview(folder, metrics, tables):
    """Save scenario-specific summary, trajectories, error distributions and coverage."""
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    groups = [('precision','recall','idf1'), ('sensor_supported_recall','union_supported_recall'), ('identity_switches','fragmentations'), ('position_rmse_m','position_error_p95_m')]
    titles = ['Tracking accuracy (%)','Supported tracking recall (%)','Identity failures (count)','Position error (m)']
    pretty = {'precision':'Precision','recall':'Recall','idf1':'IDF1','sensor_supported_recall':'Own sensor','union_supported_recall':'Either sensor','identity_switches':'ID switches','fragmentations':'Fragments','position_rmse_m':'RMSE','position_error_p95_m':'P95'}
    for index, (ax, keys, title) in enumerate(zip(axes.ravel(), groups, titles)):
        x = np.arange(len(keys))
        for j, method in enumerate(METHODS):
            values = [metrics[method]['tracking'][key] for key in keys]
            values = [np.nan if value is None else value * (100 if index < 2 else 1) for value in values]
            ax.bar(x+(j-1)*.24, values, width=.23, color=COLORS[method], label=LABELS[method])
        ax.set_xticks(x, [pretty[key] for key in keys])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
        if index < 2:
            ax.set_ylim(0,105)
    axes[0,0].legend(frameon=False, ncol=3, fontsize=8)
    fig.savefig(folder / 'tracking_summary.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(15,5),layout='constrained',sharex=True,sharey=True)
    for ax, method in zip(axes,METHODS):
        matches, states, objects = tables[method]
        for _, group in objects.groupby('object_id'):
            ax.plot(group.truth_x,group.truth_y,color='#111827',linestyle='--',linewidth=1.5,alpha=.8)
        for tid, group in states.groupby('track_id'):
            ax.plot(group.x,group.y,linewidth=1.2,label=f'ID {tid}')
        ax.set_title(LABELS[method]); ax.set_xlabel('Map x (m)'); ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.2)
        if states.track_id.nunique() <= 12 and len(states):
            ax.legend(fontsize=7,frameon=False)
    axes[0].set_ylabel('Map y (m)')
    fig.suptitle('Estimated trajectories (colored) and ground truth (dashed black)')
    fig.savefig(folder / 'trajectories.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4.5),layout='constrained')
    for method in METHODS:
        errors = np.sort(tables[method][0].position_error_m.to_numpy())
        if len(errors):
            ax.step(errors, np.arange(1,len(errors)+1)/len(errors),where='post',label=LABELS[method],color=COLORS[method])
    ax.set(xlabel='Position error to model origin (m)',ylabel='Cumulative fraction',ylim=(0,1.03)); ax.grid(alpha=.2)
    if ax.lines: ax.legend(frameon=False)
    fig.savefig(folder / 'position_error_cdf.png',dpi=160); plt.close(fig)
    fig, axes = plt.subplots(3,1,figsize=(11,7),layout='constrained',sharex=True)
    for ax, method in zip(axes,METHODS):
        objects = tables[method][2]
        for j,(name, group) in enumerate(objects.groupby('object_id',sort=False)):
            t = group.timestamp.to_numpy() - objects.timestamp.min()
            ax.scatter(t[group.sensor_supported],np.full(int(group.sensor_supported.sum()),j),s=8,color='#cbd5e1',marker='s')
            ax.scatter(t[group.tracked],np.full(int(group.tracked.sum()),j),s=8,color=COLORS[method],marker='s')
        ax.set_yticks(range(objects.object_id.nunique()),objects.object_id.drop_duplicates(),fontsize=8); ax.set_title(LABELS[method],loc='left',fontsize=10); ax.grid(axis='x',alpha=.15)
    axes[-1].set_xlabel('Evaluation time (s)'); fig.suptitle('Object coverage: gray = sensor support, color = tracked')
    fig.savefig(folder / 'tracking_coverage.png',dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    entries = [(f'{LABELS[m]}\n{s}', d) for m in METHODS for s,d in metrics[m]['detections_by_sensor'].items()]
    for i,(key,label) in enumerate((('precision','Detection precision (%)'),('all_present_recall','All-present detection recall (%)'))):
        axes[i].bar(range(len(entries)), [np.nan if d[key] is None else 100*d[key] for _,d in entries],color='#2563eb'); axes[i].set_xticks(range(len(entries)),[name for name,_ in entries],fontsize=8); axes[i].set_ylim(0,105); axes[i].set_ylabel(label); axes[i].grid(axis='y',alpha=.2)
    fig.savefig(folder / 'detection_accuracy.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4.5),layout='constrained')
    names, values = ['LiDAR','RGB-D partial','Fusion LiDAR','Fusion depth'], [metrics['lidar']['processing']['mean_ms'],metrics['camera']['processing']['mean_ms'],metrics['fusion']['processing']['by_sensor']['lidar']['mean_ms'],metrics['fusion']['processing']['by_sensor']['depth']['mean_ms']]
    ax.bar(names,values,color=['#2563eb','#0d9488','#9333ea','#9333ea']); ax.set_ylabel('Measured mean processing time (ms)'); ax.set_title('Timing scopes differ; RGB-D excludes several stages'); ax.grid(axis='y',alpha=.2)
    fig.savefig(folder / 'processing_latency.png',dpi=160); plt.close(fig)


def evaluate_scenario(directory, staging, hz, max_age, gate):
    """Evaluate and save each modality and the scenario-level comparison."""
    truth_data = prepare_truth(directory, staging, hz, max_age)
    metadata = read_json(directory / 'metadata.json')
    metrics, tables = {}, {}
    for method in METHODS:
        tracking, matches, states, coverage = tracking_metrics(method, truth_data, gate)
        metrics[method] = {'tracking': tracking, 'detections_by_sensor': detection_metrics(directory, staging, method, truth_data, gate), 'processing': processing_metrics(staging / method, method)}
        tables[method] = (matches, states, coverage)
        matches.to_csv(staging / method / 'evaluation_matches.csv', index=False)
        states.to_csv(staging / method / 'evaluation_states.csv', index=False)
        coverage.to_csv(staging / method / 'object_coverage.csv', index=False)
        write_json(staging / method / 'metrics.json', metrics[method])
    fused = pd.read_csv(staging / 'fusion' / 'fusion_tracks.csv')
    frames = pd.read_csv(staging / 'fusion' / 'fusion_frames.csv')
    fused = fused[fused.event.isin(frames.loc[frames.phase == 'motion','event'])]
    l, d = fused.lidar_age_s.le(.15), fused.depth_age_s.le(.15)
    counts = {'both': int((l & d).sum()), 'lidar_only': int((l & ~d).sum()), 'depth_only': int((~l & d).sum()), 'prediction_only': int((~l & ~d).sum())}
    metrics['fusion']['recent_sensor_support'] = {'window_s': .15, 'sampling': 'native fusion events, not independent object observations', 'counts': counts, 'fractions': {key: ratio(value,len(fused)) for key,value in counts.items()}}
    write_json(staging / 'fusion' / 'metrics.json', metrics['fusion'])
    total = len(truth_data[2]); evaluated = int(truth_data[5].sum())
    report = {'scenario': directory.name, 'scenario_name': metadata['scenario']['name'], 'evaluation': {'stationary_robot': True, 'sampling_hz': hz, 'max_snapshot_age_s': max_age, 'footprint_gate_m': gate, 'candidate_frames': total, 'common_evaluated_frames': evaluated, 'excluded_frames': total-evaluated, 'matching': 'One-to-one oriented footprint distance with center distance tie-break; IDF1 uses global assignment of eligible identity pairs.', 'position_error_reference': 'Simulator object model origin, not exact visible surface center.', 'coverage': 'All-present recall includes occluded and out-of-view objects. Own-sensor and either-sensor recall use approximate raw-return support.', 'alignment': 'Assumes occupancy map is aligned with simulator world. Stationary RGB-D tracks are converted using recorded static calibration and odometry pose.', 'timing': 'Instrumented processing scopes differ; not end-to-end live latency.', 'identity_switches': 'Count changes across missed observations; fragmentations count resumed tracks after gaps.', 'fusion': 'Geometry-only LiDAR + depth with extent-aware association; no RGB appearance.'}, 'methods': metrics}
    write_json(staging / 'metrics.json', report)
    plot_overview(staging / 'plots', metrics, tables)
    return report


def aggregate(results, reports):
    """Pool counts across scenarios without treating IDs from different scenes as shared."""
    plot_dir = results / 'plots'; plot_dir.mkdir(exist_ok=True)
    categories = [report['scenario'] for report in reports]
    rows = {(report['scenario'], method): report['methods'][method]['tracking'] for report in reports for method in METHODS}
    flat = []
    for report in reports:
        for method in METHODS:
            row = {key:value for key,value in report['methods'][method]['tracking'].items() if key != 'objects'}
            flat.append({'scenario':report['scenario'],'method':method,**row})
    pd.DataFrame(flat).to_csv(results / 'metrics_summary.csv',index=False)
    pooled = {}
    for method in METHODS:
        records = [rows[(category,method)] for category in categories]
        keys = ('true_positives','false_positives','false_negatives','idtp','idfp','idfn','identity_switches','fragmentations','sum_squared_error_m2','position_match_count','sensor_supported_frames','sensor_supported_matches','union_supported_frames','union_supported_matches','evaluated_frames')
        m = {key:sum(record[key] for record in records) for key in keys}
        tp,fp,fn = (m[key] for key in ('true_positives','false_positives','false_negatives'))
        m.update(precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),idf1=ratio(2*m['idtp'],2*m['idtp']+m['idfp']+m['idfn']),mota=1-(fp+fn+m['identity_switches'])/(tp+fn),position_rmse_m=float(np.sqrt(m['sum_squared_error_m2']/m['position_match_count'])) if m['position_match_count'] else None,sensor_supported_recall=ratio(m['sensor_supported_matches'],m['sensor_supported_frames']),union_supported_recall=ratio(m['union_supported_matches'],m['union_supported_frames']))
        pooled[method] = m
    detection_rows, timing_rows = [], []
    for report in reports:
        for method in METHODS:
            data = report['methods'][method]
            for sensor, values in data['detections_by_sensor'].items():
                detection_rows.append({'scenario':report['scenario'],'method':method,'sensor':sensor,**values})
            processing = data['processing']
            timing_rows.append({'scenario':report['scenario'],'method':method,**{key:value for key,value in processing.items() if key != 'by_sensor'}})
    detection_table = pd.DataFrame(detection_rows)
    detection_table.to_csv(results / 'detection_metrics_summary.csv',index=False)
    pd.DataFrame(timing_rows).to_csv(results / 'processing_metrics_summary.csv',index=False)
    pooled_detection = {}
    for (method,sensor), group in detection_table.groupby(['method','sensor']):
        tp,fp,fn = [int(group[key].sum()) for key in ('true_positives','false_positives','false_negatives')]
        pooled_detection.setdefault(method,{})[sensor] = {'true_positives':tp,'false_positives':fp,'false_negatives':fn,'precision':ratio(tp,tp+fp),'all_present_recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn)}
    write_json(results / 'metrics.json', {'scenarios':categories,'methods':pooled,'detections_by_method_and_sensor':pooled_detection,'aggregation':'Micro-averaged counts over shared evaluation frames; identity assignment is solved independently per scenario. RMSE pooled from matched squared errors.'})
    pd.DataFrame([{'method':method,**m} for method,m in pooled.items()]).to_csv(results / 'aggregate_metrics.csv',index=False)
    for key, ylabel, percent in [('precision','Tracking precision (%)',True),('recall','Tracking recall (%)',True),('idf1','IDF1 (%)',True),('union_supported_recall','Either-sensor-supported recall (%)',True),('identity_switches','Identity switches',False),('fragmentations','Track fragmentations',False),('position_rmse_m','Position RMSE (m)',False),('mota','MOTA (%)',True)]:
        plot_bars(plot_dir / f'{key}_by_scenario.png',rows,categories,key,ylabel,percent)
        plot_bars(plot_dir / f'{key}_overall.png',{('All scenarios',method):m for method,m in pooled.items()},['All scenarios'],key,ylabel,percent)
    print('\nPooled tracking metrics:',flush=True)
    print(pd.DataFrame(pooled).T[['precision','recall','idf1','mota','position_rmse_m','identity_switches','fragmentations']].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument('--hz',type=float,default=10.0)
    parser.add_argument('--max-age',type=float,default=.15,help='Maximum age of a common-time snapshot')
    parser.add_argument('--gate',type=float,default=.20,help='Oriented footprint association tolerance in meters')
    args = parser.parse_args()
    if any(not np.isfinite(value) or value <= 0 for value in (args.hz,args.max_age,args.gate)):
        parser.error('Evaluation settings must be positive')
    scenarios = list(dict.fromkeys(args.scenarios))
    results = ROOT / 'results'; results.mkdir(exist_ok=True)
    reports = []
    # only replace a scenario after all three runs, metrics and plots succeed
    for scenario in scenarios:
        directory = DATA / scenario
        if not read_json(directory / 'metadata.json').get('completed'):
            raise ValueError(f'Incomplete recording: {directory}')
        with tempfile.TemporaryDirectory(prefix='.final_perception_',dir=results) as stage, tempfile.TemporaryDirectory(prefix='warehouse_configs_') as configs:
            staging = Path(stage) / scenario; staging.mkdir()
            run_methods(directory, staging, Path(configs))
            report = evaluate_scenario(directory, staging, args.hz, args.max_age, args.gate)
            destination = results / scenario
            backup = Path(stage) / 'previous'
            if destination.exists():
                destination.rename(backup)
            try:
                staging.rename(destination)
            except OSError:
                if backup.exists(): backup.rename(destination)
                raise
            reports.append(report)
            print(f'Saved {destination}',flush=True)
    # aggregate only this invocation, so subsets never silently include stale runs
    aggregate(results,reports)
    print(f'Final results saved in {results}')


if __name__ == '__main__':
    main()
