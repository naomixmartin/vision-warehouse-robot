"""Replay LiDAR and depth detections into a shared asynchronous tracker."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from robotics.camera_detection import DepthClusterDetector
from robotics.fusion_tracking import FusionTracker, depth_detection_to_map
from robotics.lidar_detection import LidarDetector, compose_pose, interpolate_poses
from robotics.static_map import StaticOccupancyMap
from experiments.perception.camera_tracking_test import load_rgb_manifest, read_depth, read_frame
from experiments.perception.evaluate_perception_benchmark import camera_transform
from experiments.perception.lidar_tracking_test import load_recordings


TRACK_FIELDS = ['event', 'timestamp', 'sensor', 'track_id', 'x', 'y', 'vx', 'vy', 'matched', 'hits', 'position_std', 'last_sensor', 'lidar_hits', 'depth_hits', 'lidar_age_s', 'depth_age_s']
DETECTION_FIELDS = ['event', 'timestamp', 'sensor', 'detection_id', 'track_id', 'confirmed', 'x', 'y', 'point_count', 'bbox_x', 'bbox_y', 'bbox_width', 'bbox_height']
COLORS = [(70, 220, 255), (80, 225, 100), (255, 150, 55), (210, 100, 245), (90, 120, 255), (245, 230, 100)]


def load_depth_recording(directory, config):
    """Load camera calibration and train on pre-spawn depth frames only."""
    depth = pd.read_csv(directory / 'depth_frames.csv').sort_values('timestamp', kind='stable').drop_duplicates('timestamp').reset_index(drop=True)
    frames = set(depth.frame_id)
    if len(frames) != 1:
        raise ValueError('Expected one depth optical frame')
    frame = next(iter(frames))
    calibration = json.loads((directory / 'camera_info.json').read_text())[frame]
    if len(calibration) != 1:
        raise ValueError('Expected one constant depth calibration')
    info = calibration[0]
    if any(abs(value) > 1e-9 for value in info['d']):
        raise ValueError('Depth undistortion is required')
    if not ((depth.width == info['width']) & (depth.height == info['height'])).all():
        raise ValueError('Depth resolution does not match camera calibration')
    k = info['k']
    intrinsics = (k[0], k[4], k[2], k[5])
    detector = DepthClusterDetector(intrinsics, config['depth_threshold'], config['depth_stride'], config['depth_min_samples'], config['depth_min_points'])
    background = depth[depth.phase == 'background']
    if len(background) < 3:
        raise ValueError('At least three clean depth frames are required')
    detector.train([read_depth(directory, row) for row in background.itertuples(index=False)])
    motion = depth[depth.phase == 'motion'].reset_index(drop=True)
    if motion.empty:
        raise ValueError('No motion-phase depth frames')
    transform = camera_transform(directory, frame)
    return motion, detector, transform, frame


def depth_measurements(directory, row, detector, epsilon, map_pose, transform):
    """Reuse depth foreground segmentation and 3D DBSCAN without RGB appearance."""
    depth = read_depth(directory, row)
    mask = detector.foreground(depth)
    points, u, v = detector.back_project(depth, mask)
    detections, labels = detector.cluster(points, u, v, epsilon)
    for detection in detections:
        detection['cluster_points'] = points[labels == detection['label']]
    measurements = [depth_detection_to_map(detection, map_pose, transform) for detection in detections]
    for measurement in measurements:
        measurement.pop('cluster_points', None)
    return measurements


def color_for(track_id):
    """Use the original LiDAR palette in both panels."""
    from matplotlib.colors import to_rgb
    from experiments.perception.visualize_lidar_tracking import COLORS
    return tuple(int(round(v * 255)) for v in reversed(to_rgb(COLORS[(int(track_id) - 1) % len(COLORS)])))


def camera_panel(image, detections, assignments, confirmed):
    """Draw measured depth boxes with global IDs."""
    view = image.copy()
    for index, detection in enumerate(detections):
        track_id = assignments[index]
        if track_id not in confirmed:
            continue
        x, y, w, h = map(int, detection['bbox'])
        color = color_for(track_id)
        cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.putText(view, f'ID {track_id} | {detection["xyz"][2]:.1f}m', (max(0, x), max(12, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)
    return view


def save_gif(output, previews, fps, start, occupancy_map):
    """Render one side-by-side GIF using the original LiDAR plot style."""
    if not previews:
        print('No synchronized RGB preview frames; skipping GIF')
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.markers import MarkerStyle
    from matplotlib.transforms import Affine2D
    from matplotlib.animation import FuncAnimation, PillowWriter
    from experiments.perception.visualize_lidar_tracking import map_points, COLORS
    positions = [entry['robot'][:2].reshape(1, 2) for entry in previews]
    positions.extend(np.array([[state['x'], state['y']] for state in entry['states']]) for entry in previews if entry['states'])
    positions = np.concatenate(positions)
    low, high = positions.min(axis=0) - .65, positions.max(axis=0) + .65
    fig, (camera, ax) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=100, gridspec_kw={'width_ratios': [1, 1.25]})
    fig.subplots_adjust(left=.04, right=.97, bottom=.13, top=.83, wspace=.25)
    fig.suptitle('LiDAR–depth multi-object tracking', fontsize=18, fontweight='bold')
    occupied = map_points(occupancy_map, low, high)
    ax.scatter(occupied[:, 0], occupied[:, 1], s=3, c='#cbd5e1', label='Static map')
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel='Map x (m)', ylabel='Map y (m)', aspect='equal')
    ax.grid(alpha=.15)
    ax.set_title('Shared tracks | solid: recently observed · dashed: predicted', fontsize=10)
    static = ax.scatter([], [], s=7, c='#94a3b8', alpha=.6, label='Static returns')
    foreground = ax.scatter([], [], s=12, c='#2563eb', label='Foreground returns')
    robot = ax.scatter([], [], s=65, c='#111827', marker='^', label='Robot')
    ax.legend(loc='upper left', fontsize=8)
    camera.axis('off')
    camera.set_title('Depth detections | global IDs', fontsize=10)
    image = camera.imshow(cv2.cvtColor(previews[0]['image'], cv2.COLOR_BGR2RGB))
    clock = fig.text(.96, .035, '', ha='right', fontsize=10)
    fig.text(.04, .035, 'L: LiDAR   D: depth   LD: both   pred: prediction', fontsize=9)
    artists = []

    def update(index):
        for artist in artists:
            artist.remove()
        artists.clear()
        entry = previews[index]
        image.set_data(cv2.cvtColor(entry['image'], cv2.COLOR_BGR2RGB))
        static.set_offsets(entry['static_points'])
        foreground.set_offsets(entry['lidar_points'])
        x, y, yaw = entry['robot']
        robot.set_offsets([[x, y]])
        marker = MarkerStyle('^')
        robot.set_paths([marker.get_path().transformed(marker.get_transform() + Affine2D().rotate(yaw - np.pi / 2))])
        for state in entry['states']:
            tid = state['track_id']
            color = COLORS[(tid - 1) % len(COLORS)]
            support = ''.join(letter for sensor, letter in [('lidar', 'L'), ('depth', 'D')] if state[f'{sensor}_age_s'] is not None and state[f'{sensor}_age_s'] <= .15) or 'pred'
            xy = (state['x'], state['y'])
            circle = Circle(xy, .23, fill=False, color=color, linewidth=2, linestyle='--' if support == 'pred' else '-')
            ax.add_patch(circle)
            label = ax.annotate(f'ID {tid} | {np.hypot(state["vx"], state["vy"]):.2f} m/s | {support}', xy, xytext=(0, 20), textcoords='offset points', ha='center', color=color, fontsize=8, fontweight='bold')
            artists.extend([circle, label])
        clock.set_text(f'Simulation time: {entry["timestamp"] - start:.2f} s')

    animation = FuncAnimation(fig, update, frames=len(previews), interval=1000 / fps, cache_frame_data=False)
    animation.save(output / 'fusion_tracking.gif', writer=PillowWriter(fps=fps))
    plt.close(fig)


def run(directory, config, profile, no_gif=False):
    """Replay geometry-only detections in timestamp order without ground-truth input."""
    directory = Path(directory)
    lidar_config = json.loads(Path(config['lidar_config']).read_text())
    depth_config = json.loads(Path(config['camera_config']).read_text())
    if depth_config['foreground'] != 'depth' or len(depth_config['depth_epsilons']) != 1:
        raise ValueError('Fusion expects depth-only foreground and one DBSCAN epsilon')
    metadata = json.loads((directory / 'metadata.json').read_text())
    if not metadata.get('completed'):
        raise ValueError('Incomplete recording')
    output = directory / profile
    if output.exists():
        raise FileExistsError(f'Profile exists; select a new --profile: {output}')
    occupancy_map = StaticOccupancyMap(lidar_config['map'])
    detector = LidarDetector(occupancy_map, tolerance=lidar_config['static_tolerance'], min_points=lidar_config['min_points'], center_offset=lidar_config['center_offset'], max_extent=lidar_config['max_extent'] or None, clustering=lidar_config['clustering'], epsilon=lidar_config['epsilon'], dbscan_min_samples=lidar_config['dbscan_min_samples'], ray_filter=lidar_config['ray_filter'], track_guided=lidar_config['track_guided'], guide_radius=lidar_config['guide_radius'])
    tracker = FusionTracker(lidar_std=lidar_config['measurement_std'], depth_std=depth_config['depth_measurement_std'], max_age=config['max_age'], tentative_age=config['tentative_age'], min_hits=config['min_hits'], distance_gate=config['distance_gate'], mahalanobis_gate=config['mahalanobis_gate'], acceleration_std=config['acceleration_std'], sparse_min_hits=lidar_config['sparse_min_hits'])
    ranges, times, phases, poses, valid, scan_params, lidar_pose = load_recordings(directory, lidar_config['max_pose_gap'])
    depth, depth_detector, transform, optical_frame = load_depth_recording(directory, depth_config)
    odometry = pd.read_csv(directory / 'odometry.csv')
    depth_poses, depth_valid = interpolate_poses(odometry, depth.timestamp.to_numpy(), lidar_config['max_pose_gap'])
    map_poses = np.array([compose_pose(lidar_config['map_from_odom'], pose) for pose in poses])
    depth_map_poses = np.array([compose_pose(lidar_config['map_from_odom'], pose) for pose in depth_poses])
    if not valid.any() or not depth_valid.any():
        raise ValueError('Missing synchronized odometry for a sensor')
    events = [(float(times[i]), 0, i) for i in np.flatnonzero(valid)]
    events.extend((float(depth.timestamp.iloc[i]), 1, i) for i in np.flatnonzero(depth_valid))
    events.sort()
    rgb = None if no_gif else load_rgb_manifest(directory)
    if rgb is not None:
        rgb = rgb[rgb.phase == 'motion'].reset_index(drop=True)
        if rgb.empty or set(rgb.frame_id) != {optical_frame}:
            raise ValueError('RGB preview and depth must share the optical frame')
    rgb_times = None if rgb is None else rgb.timestamp.to_numpy()
    fps = config['fps']
    start = float(metadata['motion_start'])
    next_preview = start
    last_lidar_points = np.empty((0, 2))
    last_static_points = np.empty((0, 2))
    last_lidar_time = -np.inf
    track_rows, detection_rows, frame_rows, refinement_rows, lifecycle_rows, previews = [], [], [], [], [], []
    output.mkdir(parents=True, exist_ok=False)
    extent_rows = []

    for event, (timestamp, source, index) in enumerate(events):
        sensor = 'lidar' if source == 0 else 'depth'
        t0 = time.perf_counter()
        if sensor == 'lidar':
            pose = map_poses[index]
            predictions = tracker.predicted_tracks(timestamp) if detector.track_guided else None
            detections, points, foreground, static, _ = detector.detect(ranges[index], scan_params, pose, lidar_pose, predictions=predictions)
            last_lidar_points, last_lidar_time = points[foreground].copy(), timestamp
            last_static_points = points[static].copy()
            refinement_rows.extend({'event': event, 'timestamp': timestamp, **entry} for entry in detector.last_refinement_events)
            phase = str(phases[index])
        else:
            pose = depth_map_poses[index]
            row = depth.iloc[index]
            detections = depth_measurements(directory, row, depth_detector, depth_config['depth_epsilons'][0], pose, transform)
            phase = str(row.phase)
        states = tracker.update_sensor(detections, timestamp, sensor)
        extent_rows.extend({'event': event, 'timestamp': timestamp, **entry} for entry in tracker.last_extent_matches)
        elapsed = (time.perf_counter() - t0) * 1000
        confirmed = {state['track_id'] for state in states}
        track_rows.extend({'event': event, 'timestamp': timestamp, 'sensor': sensor, **state} for state in states)
        lifecycle_rows.extend({'event_index': event, 'timestamp': timestamp, 'sensor': sensor, **entry} for entry in tracker.last_events)
        for j, detection in enumerate(detections):
            track_id = tracker.last_assignments[j]
            bbox = detection.get('bbox', [None] * 4)
            detection_rows.append([event, timestamp, sensor, j, track_id, track_id in confirmed, *detection['position'], detection.get('point_count', detection.get('points')), *bbox])
        frame_rows.append({'event': event, 'timestamp': timestamp, 'sensor': sensor, 'phase': phase, 'detections': len(detections), 'confirmed_tracks': len(states), 'matched_tracks': sum(state['matched'] for state in states), 'processing_ms': elapsed})
        if sensor == 'depth' and rgb_times is not None and timestamp + 1e-9 >= next_preview:
            rgb_index = int(np.argmin(np.abs(rgb_times - timestamp)))
            if abs(float(rgb_times[rgb_index]) - timestamp) <= depth_config['max_sync_gap']:
                image = read_frame(directory, rgb.iloc[rgb_index])
                if image.shape[:2] != (int(row.height), int(row.width)):
                    raise ValueError('RGB preview resolution differs from depth')
                image = camera_panel(image, detections, tracker.last_assignments, confirmed)
                recent_points = last_lidar_points.copy() if timestamp - last_lidar_time <= .15 else np.empty((0, 2))
                previews.append({'timestamp': timestamp, 'image': image, 'states': states, 'robot': pose.copy(), 'lidar_points': recent_points, 'static_points': last_static_points.copy() if timestamp - last_lidar_time <= .15 else np.empty((0, 2))})
            next_preview += (np.floor((timestamp - next_preview + 1e-9) * fps) + 1) / fps

    pd.DataFrame(extent_rows, columns=['event', 'timestamp', 'track_id', 'detection_id', 'sensor', 'residual_m', 'measurement_std_m']).to_csv(output / 'extent_association.csv', index=False)
    frames = pd.DataFrame(frame_rows)
    pd.DataFrame(track_rows, columns=TRACK_FIELDS).to_csv(output / 'fusion_tracks.csv', index=False)
    pd.DataFrame(detection_rows, columns=DETECTION_FIELDS).to_csv(output / 'fusion_detections.csv', index=False)
    frames.to_csv(output / 'fusion_frames.csv', index=False)
    pd.DataFrame(refinement_rows, columns=['event', 'timestamp', 'action', 'track_ids', 'input_clusters', 'output_clusters', 'point_count', 'gap_m']).to_csv(output / 'cluster_refinement.csv', index=False)
    pd.DataFrame(lifecycle_rows, columns=['event_index', 'timestamp', 'sensor', 'track_id', 'event', 'confirmed']).to_csv(output / 'fusion_lifecycle.csv', index=False)
    stats = {'tracking_frame': 'map', 'appearance': False, 'ground_truth_used': False, 'stationary_depth_background': True, 'confirmed_track_ids': sorted({int(row['track_id']) for row in track_rows}), 'processed_events': frames.sensor.value_counts().to_dict(), 'skipped_lidar_pose': int((~valid).sum()), 'skipped_depth_pose': int((~depth_valid).sum()), 'mean_processing_ms_by_sensor': frames.groupby('sensor').processing_ms.mean().to_dict(), 'camera_to_base': transform.tolist(), 'optical_frame': optical_frame, 'fusion_config': config, 'lidar_config': lidar_config, 'camera_config': depth_config, 'depth_centroid_offset_m': 0.0, 'preview_frames': len(previews)}
    (output / 'fusion_settings.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps({key: stats[key] for key in ('confirmed_track_ids', 'processed_events', 'skipped_lidar_pose', 'skipped_depth_pose', 'mean_processing_ms_by_sensor', 'preview_frames')}, indent=2))
    if not no_gif:
        save_gif(output, previews, fps, start, occupancy_map)
    print(f'Saved geometry fusion results to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--config', type=Path, default=Path('configs/fusion_tracking/stationary_robot.json'))
    parser.add_argument('--profile')
    parser.add_argument('--no-gif', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    profile = args.profile or config['profile']
    if Path(profile).name != profile or profile in ('.', '..'):
        parser.error('Profile must be a single directory name')
    positive = ('max_age', 'tentative_age', 'distance_gate', 'mahalanobis_gate', 'acceleration_std', 'fps')
    if any(not np.isfinite(config[key]) or config[key] <= 0 for key in positive) or config['min_hits'] < 1:
        parser.error('Invalid fusion settings')
    run(args.directory, config, profile, args.no_gif)


if __name__ == '__main__':
    main()
