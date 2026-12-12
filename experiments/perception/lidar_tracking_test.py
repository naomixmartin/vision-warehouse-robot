import argparse
import json
import time
import shutil

from pathlib import Path

import numpy as np
import pandas as pd

from robotics.static_map import StaticOccupancyMap
from robotics.lidar_detection import LidarDetector, compose_pose, interpolate_poses
from robotics.multi_object_tracking import MultiObjectTracker


DETECTION_FIELDS = ['frame', 'timestamp', 'detection_id', 'x', 'y', 'surface_x', 'surface_y', 'width', 'height', 'point_count', 'sparse']
TRACK_FIELDS = ['frame', 'timestamp', 'track_id', 'x', 'y', 'vx', 'vy', 'matched', 'hits', 'position_std']


DEBUG_FIELDS = ['frame', 'timestamp', 'phase', 'track_id', 'event', 'confirmed', 'detection_id', 'pred_x', 'pred_y', 'pred_vx', 'pred_vy', 'det_x', 'det_y', 'distance_m', 'mahalanobis_squared', 'distance_ok', 'mahalanobis_ok', 'selected', 'reason', 'sparse']


class DiagnosticTracker(MultiObjectTracker):
    """Observe the existing tracker without changing association decisions."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rows = []
        self.frame = None
        self.phase = None

    def record(self, track, event, **values):
        """Record a candidate or lifecycle event."""
        self.rows.append({'frame': self.frame, 'timestamp': self.last_timestamp, 'phase': self.phase, 'track_id': track.id, 'event': event, 'confirmed': track.confirmed, **values})

    def associate(self, detections):
        """Record all gates and actual assignments using the original tracker."""
        matches = super().associate(detections)
        selected = set(matches)
        matched_tracks = {i for i, _ in matches}
        for i, track in enumerate(self.tracks):
            x, y, vx, vy = track.filter.state
            prediction = {'pred_x': x, 'pred_y': y, 'pred_vx': vx, 'pred_vy': vy}
            distance_pass, both_pass = False, False
            for j, detection in enumerate(detections):
                position = detection['position']
                distance = float(np.linalg.norm(position - track.filter.state[:2]))
                cost = float(track.filter.mahalanobis_squared(position))
                distance_ok = distance <= self.distance_gate
                mahalanobis_ok = cost <= self.mahalanobis_gate
                distance_pass |= distance_ok
                both_pass |= distance_ok and mahalanobis_ok
                self.record(track, 'candidate', **prediction, detection_id=j, det_x=position[0], det_y=position[1], distance_m=distance, mahalanobis_squared=cost, distance_ok=distance_ok, mahalanobis_ok=mahalanobis_ok, selected=(i, j) in selected, sparse=detection.get('sparse', False))
            if i not in matched_tracks:
                if not detections:
                    reason = 'no detections in scan'
                elif not distance_pass:
                    reason = 'all outside distance gate'
                elif not both_pass:
                    reason = 'no candidate passes both gates'
                else:
                    reason = 'eligible candidate not assigned'
                self.record(track, 'missed', **prediction, reason=reason)
        return matches

    def update_frame(self, detections, timestamp, frame, phase):
        """Capture births, confirmations, and expirations during an update."""
        self.frame, self.phase = frame, phase
        before = {track.id: (track, track.confirmed) for track in self.tracks}
        states = self.update(detections, timestamp)
        after = {track.id: track for track in self.tracks}
        for track_id in before.keys() - after.keys():
            self.record(before[track_id][0], 'expired')
        for track_id, track in after.items():
            if track_id not in before:
                self.record(track, 'created')
            elif track.confirmed and not before[track_id][1]:
                self.record(track, 'confirmed')
        return states

    def save(self, output):
        """Save one diagnostic table and print the motion-phase summary."""
        table = pd.DataFrame(self.rows, columns=DEBUG_FIELDS)
        table.to_csv(output / 'association_debug.csv', index=False)
        motion = table[table.phase.eq('motion')]
        misses = motion[motion.event.eq('missed')]
        print('Motion-phase unmatched track predictions:')
        print(misses.groupby(['confirmed', 'reason']).size().to_string() if not misses.empty else 'None')
        print('Motion-phase lifecycle events:')
        print(motion[motion.event.isin(['created', 'confirmed', 'expired'])].event.value_counts().to_string())
        print(f'Saved association diagnostics to {output / "association_debug.csv"}')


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
    return [[frame, timestamp, i, *detection['position'], *detection['surface'], *detection['extent'], detection['points'], detection.get('sparse', False)] for i, detection in enumerate(detections)]


def save_background_diagnostics(output, phases, valid, foreground_counts, static_counts, unknown_counts, point_counts, rejected_counts):
    """Measure how closely the reference map matches empty-scene scans."""
    mask = valid & (phases == 'background')
    total = int(point_counts[mask].sum())
    metrics = {
        'background_frames': int(mask.sum()),
        'valid_background_returns': total,
        'static_fraction': float(static_counts[mask].sum() / total) if total else None,
        'foreground_fraction': float(foreground_counts[mask].sum() / total) if total else None,
        'unknown_fraction': float((unknown_counts[mask] - rejected_counts[mask]).sum() / total) if total else None,
        'ray_rejected_fraction': float(rejected_counts[mask].sum() / total) if total else None,
        'ray_rejected_background_returns': int(rejected_counts[mask].sum()),
        'ray_rejected_motion_returns': int(rejected_counts[valid & (phases == 'motion')].sum())
    }
    (output / 'map_alignment.json').write_text(json.dumps(metrics, indent=2))
    print('Map alignment diagnostics:', json.dumps(metrics, indent=2))
    if total and metrics['foreground_fraction'] > 0.10:
        print('Warning: many empty-scene points fall in mapped free space. Check map alignment or obstacle tolerance before interpreting tracking scores.')


def run_tracking(directory, map_path, map_from_odom, tolerance, min_points, center_offset, max_age, max_pose_gap, clustering="adaptive", epsilon=0.40, dbscan_min_samples=3, max_extent=1.5, profile="lidar_tracking", debug=False, distance_gate=0.65, mahalanobis_gate=9.21, measurement_std=0.12, acceleration_std=0.8, min_hits=3, tentative_age=0.2, sparse_min_hits=6, ray_filter=False, track_guided=False, guide_radius=0.65):
    """Run offline map-based detection and multi-object tracking."""
    directory = Path(directory)
    map_path = Path(map_path).resolve()
    output = directory / profile
    output.mkdir(parents=True, exist_ok=True)

    occupancy_map = StaticOccupancyMap(map_path)
    detector = LidarDetector(occupancy_map, tolerance=tolerance, min_points=min_points, center_offset=center_offset, max_extent=max_extent, clustering=clustering, epsilon=epsilon, dbscan_min_samples=dbscan_min_samples, ray_filter=ray_filter, track_guided=track_guided, guide_radius=guide_radius)
    tracker_class = DiagnosticTracker if debug else MultiObjectTracker
    tracker = tracker_class(max_age=max_age, distance_gate=distance_gate, mahalanobis_gate=mahalanobis_gate, measurement_std=measurement_std, acceleration_std=acceleration_std, min_hits=min_hits, tentative_age=tentative_age, sparse_min_hits=sparse_min_hits)
    ranges, timestamps, phases, odom_poses, valid, scan_params, lidar_pose = load_recordings(directory, max_pose_gap)
    if not np.any(valid):
        raise ValueError('No LiDAR scans have synchronized odometry')

    map_poses = np.array([compose_pose(map_from_odom, pose) for pose in odom_poses])
    detection_table = []
    refinement_table = []
    track_table = []
    all_points, all_classes = [], []
    offsets = [0]
    point_counts = np.zeros(len(timestamps), dtype=int)
    foreground_counts = np.zeros_like(point_counts)
    static_counts = np.zeros_like(point_counts)
    unknown_counts = np.zeros_like(point_counts)
    rejected_counts = np.zeros_like(point_counts)
    latencies = []

    for frame, timestamp in enumerate(timestamps):
        if not valid[frame]:
            offsets.append(offsets[-1])
            continue

        start = time.perf_counter()
        predictions = tracker.predicted_tracks(float(timestamp)) if track_guided else None
        detections, points, foreground, static, unknown = detector.detect(ranges[frame], scan_params, map_poses[frame], lidar_pose, predictions=predictions)
        refinement_table.extend({'frame': frame, 'timestamp': timestamp, **event} for event in detector.last_refinement_events)
        tracks = tracker.update_frame(detections, float(timestamp), frame, phases[frame]) if debug else tracker.update(detections, float(timestamp))
        latencies.append(time.perf_counter() - start)

        detection_table.extend(detection_rows(detections, frame, timestamp))
        track_table.extend({'frame': frame, 'timestamp': timestamp, **track} for track in tracks)
        classes = np.full(len(points), -1, dtype=np.int8)
        classes[static] = 0
        classes[foreground] = 1
        classes[detector.last_ray_rejected] = -2
        all_points.append(points.astype(np.float32))
        all_classes.append(classes)
        offsets.append(offsets[-1] + len(points))

        point_counts[frame] = len(points)
        foreground_counts[frame] = foreground.sum()
        static_counts[frame] = static.sum()
        unknown_counts[frame] = unknown.sum()
        rejected_counts[frame] = detector.last_ray_rejected.sum()

    if track_guided:
        pd.DataFrame(refinement_table, columns=['frame', 'timestamp', 'action', 'track_ids', 'input_clusters', 'output_clusters', 'point_count', 'gap_m']).to_csv(output / 'cluster_refinement.csv', index=False)
        print(f'Cluster refinement events: {len(refinement_table)}')
    pd.DataFrame(detection_table, columns=DETECTION_FIELDS).to_csv(output / 'detections.csv', index=False)
    pd.DataFrame(track_table, columns=TRACK_FIELDS).to_csv(output / 'tracks.csv', index=False)
    np.savez_compressed(output / 'observations.npz', points=np.concatenate(all_points), classes=np.concatenate(all_classes), offsets=offsets, timestamps=timestamps, phases=phases, robot_poses=map_poses, valid=valid, ranges=ranges)

    settings = {
        'map_path': str(map_path),
        'map_from_odom': list(map_from_odom),
        'static_tolerance_m': tolerance,
        'ray_filter': ray_filter,
        'track_guided': track_guided,
        'guide_radius_m': guide_radius,
        'refinement_splits': sum(event['action'] == 'split' for event in refinement_table),
        'refinement_merges': sum(event['action'] == 'merge' for event in refinement_table),
        'min_cluster_points': min_points,
        'center_offset_m': center_offset,
        'clustering': clustering,
        'dbscan_epsilon_m': epsilon if clustering in ('dbscan', 'two-stage') else None,
        'dbscan_min_samples': dbscan_min_samples if clustering in ('dbscan', 'two-stage') else None,
        'max_cluster_extent_m': max_extent,
        'max_track_age_s': max_age,
        'distance_gate_m': distance_gate,
        'mahalanobis_gate_squared': mahalanobis_gate,
        'measurement_std_m': measurement_std,
        'acceleration_std': acceleration_std,
        'min_hits': min_hits,
        'sparse_min_hits': sparse_min_hits,
        'tentative_age_s': tentative_age,
        'debug': debug,
        'max_pose_gap_s': max_pose_gap,
        'processed_frames': int(valid.sum()),
        'skipped_frames': int((~valid).sum()),
        'mean_processing_ms': float(np.mean(latencies) * 1000),
        'p95_processing_ms': float(np.percentile(latencies, 95) * 1000),
        'tracking_frame': 'map',
        'assumes_map_matches_gazebo_world': True
    }
    (output / 'tracking_settings.json').write_text(json.dumps(settings, indent=2))
    if debug:
        tracker.save(output)
    save_background_diagnostics(output, phases, valid, foreground_counts, static_counts, unknown_counts, point_counts, rejected_counts)
    print(f'Processed {valid.sum()} scans; skipped {(~valid).sum()} scans without synchronized poses')
    print(f'Saved {len(detection_table)} detections and {len(track_table)} track states to {output}')
    print(f'Mean processing time: {settings["mean_processing_ms"]:.2f} ms/scan')


def main():
    """Parse tracking parameters and run the offline experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', nargs='?', help='Recorded experiment directory')
    parser.add_argument('--config', type=Path, help='Load experiment settings from JSON')
    parser.add_argument('--publish-results', type=Path, help='Copy final GIF, settings and metrics to this directory')
    parser.add_argument('--map', default='maps/warehouse.yaml')
    parser.add_argument('--map-from-odom', nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=('X', 'Y', 'YAW'))
    parser.add_argument('--track-guided', action='store_true', help='Refine ambiguous clusters using recent confirmed track predictions')
    parser.add_argument('--guide-radius', type=float, default=0.65, help='Maximum distance for track-guided support in meters')
    parser.add_argument('--no-publish', action='store_true', help='Do not publish results even if configured')
    parser.add_argument('--ray-filter', action='store_true', help='Reject foreground returns behind occupied map cells')
    parser.add_argument('--static-tolerance', type=float, default=0.12)
    parser.add_argument('--min-points', type=int, default=3)
    parser.add_argument('--center-offset', type=float, default=0.10)
    parser.add_argument('--max-age', type=float, default=1.2)
    parser.add_argument('--max-pose-gap', type=float, default=0.25)
    parser.add_argument('--clustering', choices=['adaptive', 'dbscan', 'two-stage'], default='adaptive')
    parser.add_argument('--epsilon', type=float, default=0.40)
    parser.add_argument('--dbscan-min-samples', type=int, default=3)
    parser.add_argument('--max-extent', type=float, default=1.5, help='Maximum cluster diagonal in meters; 0 disables filtering')
    parser.add_argument('--profile', default=None, help='Output subdirectory name')
    parser.add_argument('--debug', action='store_true', help='Log association decisions in the same result directory')
    parser.add_argument('--distance-gate', type=float, default=0.65)
    parser.add_argument('--mahalanobis-gate', type=float, default=9.21)
    parser.add_argument('--measurement-std', type=float, default=0.12)
    parser.add_argument('--acceleration-std', type=float, default=0.8)
    parser.add_argument('--min-hits', type=int, default=3)
    parser.add_argument('--sparse-min-hits', type=int, default=6)
    parser.add_argument('--tentative-age', type=float, default=0.2)
    parser.add_argument('--tracking-only', action='store_true', help='Skip evaluation and visualization')
    parser.add_argument('--no-gif', action='store_true', help='Skip GIF export')
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--speed', type=float, default=2.0)
    # load saved defaults before parsing explicit command-line overrides
    config_args, _ = parser.parse_known_args()
    if config_args.config is not None:
        try:
            config = json.loads(config_args.config.read_text())
            if not isinstance(config, dict):
                raise ValueError('Expected a JSON object')
            supported = {action.dest for action in parser._actions} - {'help', 'config'}
            unknown = set(config) - supported
            if unknown:
                raise ValueError(f'Unknown settings: {sorted(unknown)}')
            parser.set_defaults(**config)
        except (OSError, ValueError) as error:
            parser.error(f'Cannot load configuration: {error}')
    args = parser.parse_args()
    if args.directory is None:
        parser.error('Provide an experiment directory or a configuration containing directory')
    if args.no_publish:
        args.publish_results = None
    if not np.isfinite(args.guide_radius) or args.guide_radius <= 0:
        parser.error('Invalid track guidance radius')
    if args.publish_results and (args.tracking_only or args.no_gif):
        parser.error('Publishing final results requires evaluation and GIF export')
    if not np.isfinite(args.epsilon) or args.epsilon <= 0 or args.dbscan_min_samples < 1 or not np.isfinite(args.max_extent) or args.max_extent < 0:
        parser.error('Invalid clustering parameters')
    profile = args.profile or ('lidar_tracking' if args.clustering == 'adaptive' else 'lidar_tracking_' + args.clustering.replace('-', '_'))
    if args.track_guided and args.profile is None:
        profile += '_guided'
    if Path(profile).name != profile or profile in ('.', '..'):
        parser.error('Profile must be a single directory name')
    if args.static_tolerance < 0 or args.min_points < 1 or args.center_offset < 0 or args.max_age <= 0 or args.max_pose_gap <= 0:
        parser.error('Invalid tracking parameters')

    positive = [args.distance_gate, args.mahalanobis_gate, args.measurement_std, args.acceleration_std, args.tentative_age, args.speed]
    if any(not np.isfinite(value) or value <= 0 for value in positive) or args.min_hits < 1 or args.sparse_min_hits < args.min_hits or args.fps < 1:
        parser.error('Invalid tracker or GIF parameters')

    run_tracking(args.directory, args.map, args.map_from_odom, args.static_tolerance, args.min_points, args.center_offset, args.max_age, args.max_pose_gap, args.clustering, args.epsilon, args.dbscan_min_samples, args.max_extent or None, profile, args.debug, args.distance_gate, args.mahalanobis_gate, args.measurement_std, args.acceleration_std, args.min_hits, args.tentative_age, args.sparse_min_hits, args.ray_filter, args.track_guided, args.guide_radius)
    output = Path(args.directory) / profile
    settings_path = output / 'tracking_settings.json'
    settings = json.loads(settings_path.read_text())
    settings.update({'gif_fps': args.fps, 'gif_speed': args.speed, 'experiment_directory': str(args.directory), 'profile': profile})
    settings_path.write_text(json.dumps(settings, indent=2) + '\n')
    if not args.tracking_only:
        from experiments.perception.evaluate_lidar_tracking import evaluate
        from experiments.perception.visualize_lidar_tracking import visualize
        evaluate(args.directory, profile=profile)
        visualize(args.directory, args.map, profile=profile)
        if not args.no_gif:
            from experiments.perception.export_lidar_tracking import export
            output = Path(args.directory) / profile
            if pd.read_csv(output / 'tracks.csv').empty:
                print('Skipping GIF: no confirmed tracks')
            else:
                export(args.directory, args.map, args.fps, args.speed, False, profile=profile)
                if args.publish_results:
                    destination = Path(args.publish_results)
                    destination.mkdir(parents=True, exist_ok=True)
                    for name in ('lidar_tracking.gif', 'tracking_metrics.json', 'tracking_settings.json'):
                        source = output / name
                        target = destination / name
                        if source.resolve() != target.resolve():
                            shutil.copy2(source, target)
                    print(f'Published final results to {destination}')
            if args.publish_results and pd.read_csv(output / 'tracks.csv').empty:
                raise RuntimeError('No confirmed tracks; final results were not published')


if __name__ == '__main__':
    main()
