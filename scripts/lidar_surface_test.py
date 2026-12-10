import argparse
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

from robotics.static_map import StaticOccupancyMap
from robotics.lidar_detection import compose_pose, interpolate_poses
from robotics.lidar_surface_tracking import StationaryBackground, SurfaceLidarDetector, SurfaceTracker


DETECTION_FIELDS = ['frame', 'timestamp', 'detection_id', 'x', 'y', 'surface_x', 'surface_y', 'width', 'height', 'point_count', 'closest_x', 'closest_y', 'clearance_m', 'fragment_count']
TRACK_FIELDS = ['frame', 'timestamp', 'track_id', 'x', 'y', 'vx', 'vy', 'matched', 'hits', 'position_std', 'closest_x', 'closest_y', 'clearance_m', 'fragment_count']


def load_recordings(directory, max_pose_gap):
    """Load only sensor measurements, odometry, and sensor calibration."""
    metadata = json.loads((directory / 'metadata.json').read_text())
    with np.load(directory / 'lidar_scans.npz') as scans:
        scan_data = {key: scans[key] for key in scans.files}

    # preserve scan ordering and remove duplicate scan timestamps
    timestamps = scan_data['timestamps']
    order = np.argsort(timestamps, kind='stable')
    _, unique = np.unique(timestamps[order], return_index=True)
    indices = order[unique]
    ranges = scan_data['ranges'][indices]
    timestamps = timestamps[indices]
    phases = scan_data['phases'][indices]

    odometry = pd.read_csv(directory / 'odometry.csv')
    poses, valid = interpolate_poses(odometry, timestamps, max_pose_gap)
    scan_params = {key: float(scan_data[key]) for key in ('angle_min', 'angle_increment', 'range_min', 'range_max')}
    lidar_pose = np.array([*metadata['lidar_translation'][:2], metadata['lidar_yaw']])
    return ranges, timestamps, phases, poses, valid, scan_params, lidar_pose


def detection_rows(detections, frame, timestamp):
    """Convert frame detections into a flat table for evaluation."""
    return [[frame, timestamp, i, *detection['position'], *detection['surface'], *detection['extent'], detection['points'], *detection['closest'], detection['clearance'], detection.get('fragment_count', 1)] for i, detection in enumerate(detections)]


def save_background_diagnostics(output, phases, valid, foreground_counts, static_counts, unknown_counts, point_counts):
    """Measure how closely the reference map matches empty-scene scans."""
    mask = valid & (phases == 'background')
    total = int(point_counts[mask].sum())
    metrics = {
        'background_frames': int(mask.sum()),
        'valid_background_returns': total,
        'static_fraction': float(static_counts[mask].sum() / total) if total else None,
        'foreground_fraction': float(foreground_counts[mask].sum() / total) if total else None,
        'unknown_fraction': float(unknown_counts[mask].sum() / total) if total else None
    }
    (output / 'map_alignment.json').write_text(json.dumps(metrics, indent=2))
    print('Map alignment diagnostics:', json.dumps(metrics, indent=2))
    if total and metrics['foreground_fraction'] > 0.10:
        print('Warning: many empty-scene points fall in mapped free space. Check map alignment or obstacle tolerance before interpreting tracking scores.')


def run_tracking(directory, map_path, map_from_odom, tolerance, min_points, merge_gap, max_age, max_pose_gap, stationary_background=False):
    """Run offline map-based detection and multi-object tracking."""
    directory = Path(directory)
    map_path = Path(map_path).resolve()
    output = directory / 'lidar_tracking_v2'
    output.mkdir(parents=True, exist_ok=True)

    occupancy_map = StaticOccupancyMap(map_path)
    ranges, timestamps, phases, odom_poses, valid, scan_params, lidar_pose = load_recordings(directory, max_pose_gap)
    if not np.any(valid):
        raise ValueError('No LiDAR scans have synchronized odometry')

    map_poses = np.array([compose_pose(map_from_odom, pose) for pose in odom_poses])
    background_mask = valid & (phases == 'background')
    background_ranges = ranges[background_mask].copy()
    background_ranges[(background_ranges < scan_params['range_min']) | (background_ranges > scan_params['range_max'])] = np.nan
    background = StationaryBackground(background_ranges, map_poses[background_mask]) if stationary_background and background_mask.sum() >= 5 else None
    detector = SurfaceLidarDetector(occupancy_map, background, tolerance, min_points)
    tracker = SurfaceTracker(max_age=max_age, merge_gap=merge_gap)
    detection_table = []
    raw_detection_table = []
    track_table = []
    all_points, all_classes = [], []
    offsets = [0]
    point_counts = np.zeros(len(timestamps), dtype=int)
    foreground_counts = np.zeros_like(point_counts)
    static_counts = np.zeros_like(point_counts)
    unknown_counts = np.zeros_like(point_counts)
    latencies = []

    for frame, timestamp in enumerate(timestamps):
        if not valid[frame]:
            offsets.append(offsets[-1])
            continue

        start = time.perf_counter()
        detections, points, foreground, static, unknown = detector.detect(ranges[frame], scan_params, map_poses[frame], lidar_pose)
        tracks = tracker.update(detections, float(timestamp))
        latencies.append(time.perf_counter() - start)

        raw_detection_table.extend(detection_rows(detections, frame, timestamp))
        detection_table.extend(detection_rows(tracker.merged_detections, frame, timestamp))
        track_table.extend({'frame': frame, 'timestamp': timestamp, **track} for track in tracks)
        classes = np.full(len(points), -1, dtype=np.int8)
        classes[static] = 0
        classes[foreground] = 1
        all_points.append(points.astype(np.float32))
        all_classes.append(classes)
        offsets.append(offsets[-1] + len(points))

        point_counts[frame] = len(points)
        foreground_counts[frame] = foreground.sum()
        static_counts[frame] = static.sum()
        unknown_counts[frame] = unknown.sum()

    pd.DataFrame(raw_detection_table, columns=DETECTION_FIELDS).to_csv(output / 'raw_detections.csv', index=False)
    pd.DataFrame(detection_table, columns=DETECTION_FIELDS).to_csv(output / 'detections.csv', index=False)
    pd.DataFrame(track_table, columns=TRACK_FIELDS).to_csv(output / 'tracks.csv', index=False)
    np.savez_compressed(output / 'observations.npz', points=np.concatenate(all_points), classes=np.concatenate(all_classes), offsets=offsets, timestamps=timestamps, phases=phases, robot_poses=map_poses, valid=valid, ranges=ranges)

    settings = {
        'map_path': str(map_path),
        'map_from_odom': list(map_from_odom),
        'static_tolerance_m': tolerance,
        'min_cluster_points': min_points,
        'center_offset_m': 0.0,
        'merge_gap_m': merge_gap,
        'background_subtraction': background is not None,
        'raw_detection_count': len(raw_detection_table),
        'grouped_detection_count': len(detection_table),
        'foreground_method': 'occupancy_map' if background is None else 'occupancy_map_with_stationary_background',
        'merge_method': 'jointly_observed_physical_gap_and_relative_motion',
        'merge_history_window_s': 0.8,
        'merge_min_history_s': 0.35,
        'candidate_decision_time_s': tracker.decision_time,
        'position_reference': 'visible_front_surface',
        'max_track_age_s': max_age,
        'max_pose_gap_s': max_pose_gap,
        'processed_frames': int(valid.sum()),
        'skipped_frames': int((~valid).sum()),
        'mean_processing_ms': float(np.mean(latencies) * 1000),
        'p95_processing_ms': float(np.percentile(latencies, 95) * 1000),
        'tracking_frame': 'map',
        'assumes_map_matches_gazebo_world': True
    }
    (output / 'tracking_settings.json').write_text(json.dumps(settings, indent=2))
    save_background_diagnostics(output, phases, valid, foreground_counts, static_counts, unknown_counts, point_counts)
    print(f'Processed {valid.sum()} scans; skipped {(~valid).sum()} scans without synchronized poses')
    print(f'Saved {len(detection_table)} detections and {len(track_table)} track states to {output}')
    print(f'Mean processing time: {settings["mean_processing_ms"]:.2f} ms/scan')


def main():
    """Parse tracking parameters and run the offline experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--map', default='maps/warehouse.yaml')
    parser.add_argument('--map-from-odom', nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=('X', 'Y', 'YAW'))
    parser.add_argument('--static-tolerance', type=float, default=0.12)
    parser.add_argument('--min-points', type=int, default=2)
    parser.add_argument('--merge-gap', type=float, default=0.34)
    parser.add_argument('--max-age', type=float, default=1.2)
    parser.add_argument('--stationary-background', action='store_true', help='Optionally supplement map filtering with stationary background scans')
    parser.add_argument('--max-pose-gap', type=float, default=0.25)
    args = parser.parse_args()
    if args.static_tolerance < 0 or args.min_points < 1 or args.merge_gap < 0 or args.max_age <= 0 or args.max_pose_gap <= 0:
        parser.error('Invalid tracking parameters')

    run_tracking(args.directory, args.map, args.map_from_odom, args.static_tolerance, args.min_points, args.merge_gap, args.max_age, args.max_pose_gap, args.stationary_background)


if __name__ == '__main__':
    main()
