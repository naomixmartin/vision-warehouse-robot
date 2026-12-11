import argparse
import json
import time
import shutil

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from robotics.camera_detection import CameraDetector, DepthClusterDetector
from robotics.camera_tracking import CameraTracker, DepthCameraTracker, AppearanceDepthTracker, cluster_histogram


DETECTION_FIELDS = ['frame', 'timestamp', 'detection_id', 'x', 'y', 'width', 'height', 'area']
TRACK_FIELDS = ['frame', 'timestamp', 'track_id', 'cx', 'cy', 'vx', 'vy', 'x', 'y', 'width', 'height', 'matched', 'hits']


def load_rgb_manifest(directory):
    """Load RGB frame paths, timestamps, and experiment phases."""
    manifest = pd.read_csv(directory / 'rgb_frames.csv')
    manifest = manifest.sort_values('timestamp', kind='stable').drop_duplicates('timestamp').reset_index(drop=True)
    manifest.insert(0, 'frame', np.arange(len(manifest)))
    if manifest.empty:
        raise ValueError('No recorded RGB frames')
    return manifest


def read_frame(directory, row):
    """Read a lossless camera frame from the experiment dataset."""
    image = cv2.imread(str(directory / row.file), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f'Could not read frame {row.file}')
    if image.shape[:2] != (row.height, row.width):
        raise ValueError(f'Image dimensions differ from manifest: {row.file}')
    return image


def train_background(directory, manifest, detector):
    """Fit the background model using only pre-spawn camera observations."""
    background = manifest[manifest.phase == 'background']
    if len(background) < 3:
        raise ValueError('Insufficient clean background frames')

    for row in background.itertuples(index=False):
        detector.train(read_frame(directory, row))

    print(f'Learned background from {len(background)} RGB frames')


def summarize_recording(manifest, detection_rows, track_rows, latencies, detector):
    """Report processing and sampling statistics without claiming ground truth accuracy."""
    motion = manifest[manifest.phase == 'motion'].timestamp.to_numpy()
    rate = float((len(motion) - 1) / (motion[-1] - motion[0])) if len(motion) > 1 else None
    return {
        'background_frames': detector.background_count,
        'processed_frames': len(latencies),
        'motion_frames': len(motion),
        'motion_rgb_rate_hz': rate,
        'detection_count': len(detection_rows),
        'confirmed_track_ids': sorted({row['track_id'] for row in track_rows}),
        'track_state_count': len(track_rows),
        'mean_processing_ms': float(np.mean(latencies) * 1000),
        'p95_processing_ms': float(np.percentile(latencies, 95) * 1000),
        'tracking_frame': 'image_pixels',
        'background_frozen': True,
        'requires_stationary_camera': True,
        'ground_truth_used': False
    }


def run_tracking(directory, min_area_fraction, variance_threshold, max_age, profile="camera_tracking", **detector_options):
    """Run the complete classical camera detection and tracking pipeline."""
    directory = Path(directory)
    output = directory / profile
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_rgb_manifest(directory)
    detector = CameraDetector(min_area_fraction, variance_threshold, **detector_options)
    train_background(directory, manifest, detector)
    tracker = CameraTracker(int(manifest.width.iloc[0]), max_age=max_age)
    detection_rows = []
    track_rows = []
    latencies = []
    preview_written = False

    foreground_frames = manifest[manifest.phase != 'background']
    if foreground_frames.empty:
        raise ValueError('No post-background RGB frames')

    for row in foreground_frames.itertuples(index=False):
        image = read_frame(directory, row)
        start = time.perf_counter()
        detections, mask = detector.detect(image)
        tracks = tracker.update(detections, float(row.timestamp))
        latencies.append(time.perf_counter() - start)

        detection_rows.extend([row.frame, row.timestamp, i, *detection['bbox'], detection['area']] for i, detection in enumerate(detections))
        track_rows.extend({'frame': row.frame, 'timestamp': row.timestamp, **track} for track in tracks)
        if row.phase == 'motion' and not preview_written:
            cv2.imwrite(str(output / 'foreground_preview.png'), mask)
            preview_written = True

    pd.DataFrame(detection_rows, columns=DETECTION_FIELDS).to_csv(output / 'detections.csv', index=False)
    pd.DataFrame(track_rows, columns=TRACK_FIELDS).to_csv(output / 'tracks.csv', index=False)
    stats = summarize_recording(manifest, detection_rows, track_rows, latencies, detector)
    stats.update({'min_area_fraction': min_area_fraction, 'variance_threshold': variance_threshold, 'max_track_age_s': max_age, **detector_options})
    (output / 'camera_tracking_stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f'Saved camera detections and tracks to {output}')


def diagnostic_panel(image, foreground, opened, closed, contours, watershed_detections, labels, timestamp):
    """Create a six-panel view of the same RGB observation."""
    colors = [(40, 220, 255), (70, 240, 80), (255, 150, 40), (240, 80, 230), (220, 220, 60)]
    contour_view = image.copy()
    watershed_view = image.copy()
    for index in np.unique(labels):
        if index > 0:
            region = labels == index
            color = np.asarray(colors[(index - 1) % len(colors)])
            watershed_view[region] = (0.60 * image[region] + 0.40 * color).astype(np.uint8)
    for view, detections in ((contour_view, contours), (watershed_view, watershed_detections)):
        for detection in detections:
            x, y, w, h = detection['bbox'].astype(int)
            cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), (70, 240, 80), 1)
    panels = [image.copy(), cv2.cvtColor(foreground, cv2.COLOR_GRAY2BGR), cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR), cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR), contour_view, watershed_view]
    titles = [f'RGB | {timestamp:.2f}s', 'MOG2 foreground (no shadows)', 'After opening', 'After closing', f'Contours: {len(contours)}', f'Watershed: {len(watershed_detections)}']
    for index, (panel, title) in enumerate(zip(panels, titles)):
        panel = cv2.copyMakeBorder(panel, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(panel, title, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        panels[index] = panel
    return np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))


def run_diagnostics(directory, min_area_fraction, variance_threshold, profile, fps, **detector_options):
    """Compare mask stages and segmentation on every motion frame, without tracking."""
    from PIL import Image

    directory = Path(directory)
    manifest = load_rgb_manifest(directory)
    detector = CameraDetector(min_area_fraction, variance_threshold, **detector_options)
    train_background(directory, manifest, detector)
    motion = manifest[manifest.phase == 'motion']
    if motion.empty:
        raise ValueError('No motion RGB frames')
    output = directory / profile
    output.mkdir(parents=True, exist_ok=True)
    timestamps = motion.timestamp.to_numpy()
    targets = np.arange(timestamps[0], timestamps[-1] + 1e-9, 1 / fps)
    selected = set(motion.frame.iloc[np.unique(np.searchsorted(timestamps, targets).clip(0, len(motion) - 1))])
    frames, rows = [], []
    for row in motion.itertuples(index=False):
        image = read_frame(directory, row)
        foreground, opened, closed = detector.mask_stages(detector.raw_mask(image))
        contours = detector.extract_detections(closed)
        separated, labels = detector.watershed_detections(closed)
        record = {'frame': row.frame, 'timestamp': row.timestamp}
        for name, mask in (('raw', foreground), ('opened', opened), ('closed', closed)):
            record[f'{name}_pixels'] = int(np.count_nonzero(mask))
            record[f'{name}_detections'] = len(detector.extract_detections(mask))
        record['watershed_detections'] = len(separated)
        rows.append(record)
        if row.frame in selected:
            panel = diagnostic_panel(image, foreground, opened, closed, contours, separated, labels, row.timestamp - timestamps[0])
            frames.append(Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)))
    table = pd.DataFrame(rows)
    table.to_csv(output / 'segmentation_diagnostics.csv', index=False)
    counts = table.filter(like='_detections').apply(pd.Series.value_counts).fillna(0).astype(int).sort_index()
    counts.index.name = 'detections_per_frame'
    counts.to_csv(output / 'segmentation_counts.csv')
    settings = {'min_area_fraction': min_area_fraction, 'variance_threshold': variance_threshold, **detector_options, 'fps': fps, 'motion_frames': len(motion)}
    (output / 'diagnostic_settings.json').write_text(json.dumps(settings, indent=2))
    frames[0].save(output / 'segmentation_comparison.gif', save_all=True, append_images=frames[1:], duration=max(20, round(1000 / fps)), loop=0, disposal=2, optimize=False)
    if tracker is not None:
        fields = ['timestamp', 'rgb_frame', 'track_id', 'x_m', 'z_m', 'vx_mps', 'vz_mps', 'matched', 'hits', 'position_std_m', 'cluster_id', 'observed_x_m', 'observed_y_m', 'observed_z_m', 'x', 'y', 'width', 'height']
        pd.DataFrame(track_rows, columns=fields).to_csv(output / 'depth_tracks.csv', index=False)
        pd.DataFrame(frame_counts).to_csv(output / 'depth_track_counts.csv', index=False)
        stats = {'coordinate_frame': 'camera_optical_XZ', 'confirmed_track_ids': sorted({track['track_id'] for track in track_rows}), 'confirmed_track_observations': len(track_rows), 'matched_observations': sum(track['matched'] for track in track_rows), 'processed_frames': len(frame_counts), 'mean_tracking_ms': float(np.mean(tracking_times)), 'ground_truth_used': False}
        if args.appearance:
            stats['appearance_reidentifications'] = tracker.reidentifications
        (output / 'depth_tracking_stats.json').write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
    print(counts.to_string())
    print(f'Saved diagnostics to {output}')


def read_depth(directory, row):
    """Read native metric depth with manifest validation."""
    if row.encoding != '32FC1':
        raise ValueError(f'Unsupported depth encoding: {row.encoding}')
    depth = np.load(directory / row.file, allow_pickle=False)
    if depth.shape != (row.height, row.width) or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError(f'Invalid depth array: {row.file}')
    return depth


def depth_panel(image, mask, u, v, results, timestamp, stride):
    """Render identical observations with several metric clustering radii."""
    colors = [(40, 220, 255), (70, 240, 80), (255, 150, 40), (240, 80, 230), (220, 220, 60)]
    panels = [image.copy(), cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)]
    titles = [f'RGB | {timestamp:.2f}s', 'Depth foreground']
    for epsilon, detections, labels in results:
        view = image.copy()
        for detection in detections:
            selected = labels == detection['label']
            color = colors[detection['label'] % len(colors)]
            for px, py in zip(u[selected], v[selected]):
                cv2.circle(view, (int(px), int(py)), max(1, stride // 2), color, -1)
            x, y, w, h = detection['bbox']
            cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), color, 1)
            cv2.putText(view, f"{detection['xyz'][2]:.1f}m", (x, max(10, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
        panels.append(view)
        titles.append(f'DBSCAN {epsilon:.2f}m | {len(detections)} clusters')
    for index, (panel, title) in enumerate(zip(panels, titles)):
        panel = cv2.copyMakeBorder(panel, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(panel, title, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        panels[index] = panel
    while len(panels) % 3:
        panels.append(np.zeros_like(panels[0]))
    return np.vstack([np.hstack(panels[i:i + 3]) for i in range(0, len(panels), 3)])


def depth_tracking_panel(image, tracks, intrinsics, timestamp):
    """Draw persistent IDs on measured boxes and mark unmatched predictions."""
    from experiments.perception.visualize_camera_tracking import COLORS, dashed_line

    view = image.copy()
    fx, fy, cx, cy = intrinsics
    for track in tracks:
        color = COLORS[(track['track_id'] - 1) % len(COLORS)]
        x, y, w, h = [track[key] for key in ('x', 'y', 'width', 'height')]
        if track['matched']:
            cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), color, 2)
        else:
            # project the predicted horizontal displacement; use last observed height
            z = track['z_m']
            if z <= 0:
                continue
            du = fx * (track['x_m'] / z - track['observed_x_m'] / track['observed_z_m'])
            dv = fy * track['observed_y_m'] * (1 / z - 1 / track['observed_z_m'])
            x, y = int(round(x + du)), int(round(y + dv))
            corners = [(x, y), (x + w - 1, y), (x + w - 1, y + h - 1), (x, y + h - 1)]
            for a, b in zip(corners, corners[1:] + corners[:1]):
                dashed_line(view, a, b, color, 1)
        label = f"ID {track['track_id']} | {track['z_m']:.1f}m" + ('' if track['matched'] else ' pred')
        cv2.putText(view, label, (max(0, min(x, view.shape[1] - 115)), max(12, min(y - 3, view.shape[0] - 4))), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
    view = cv2.copyMakeBorder(view, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    cv2.putText(view, f'Depth tracking | {timestamp:.2f}s | {len(tracks)} tracks', (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def run_depth_diagnostics(args, profile, options):
    """Compare 3D clustering radii on synchronized motion observations."""
    from PIL import Image

    directory = Path(args.directory)
    rgb = load_rgb_manifest(directory)
    depth = pd.read_csv(directory / 'depth_frames.csv').sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
    calibration = json.loads((directory / 'camera_info.json').read_text())
    frames = set(rgb.frame_id) | set(depth.frame_id)
    if len(frames) != 1 or len(calibration.get(next(iter(frames)), [])) != 1:
        raise ValueError('Expected one shared optical frame and one calibration; registration required otherwise')
    info = calibration[next(iter(frames))][0]
    for manifest in (rgb, depth):
        if not ((manifest.width == info['width']) & (manifest.height == info['height'])).all():
            raise ValueError('Camera resolutions do not match calibration')
    if any(abs(value) > 1e-9 for value in info['d']):
        raise ValueError('Undistortion required for nonzero distortion')
    k = info['k']
    detector = DepthClusterDetector((k[0], k[4], k[2], k[5]), args.depth_threshold, args.depth_stride, args.depth_min_samples, args.depth_min_points)
    background = depth[depth.phase == 'background']
    if len(background) < 3:
        raise ValueError('Insufficient depth background frames')
    detector.train([read_depth(directory, row) for row in background.itertuples(index=False)])
    rgb_detector = None
    if args.foreground == 'rgb-depth':
        rgb_detector = CameraDetector(args.min_area_fraction, args.variance_threshold, **options)
        train_background(directory, rgb, rgb_detector)
    motion = depth[depth.phase == 'motion']
    rgb_motion = rgb[rgb.phase == 'motion']
    if motion.empty or rgb_motion.empty:
        raise ValueError('Missing motion frames')
    rgb_times = rgb_motion.timestamp.to_numpy()
    rows, clusters, images = [], [], []
    track_rows, tracking_times, frame_counts = [], [], []
    tracker_class = AppearanceDepthTracker if args.appearance else DepthCameraTracker
    appearance_options = {key: getattr(args, key) for key in ('appearance_weight', 'appearance_gate', 'reid_gate', 'reid_margin', 'reid_age', 'reid_speed')} if args.appearance else {}
    tracker = tracker_class(max_age=args.max_age, min_hits=args.depth_min_hits, tentative_age=args.depth_tentative_age, distance_gate=args.depth_distance_gate, mahalanobis_gate=args.depth_mahalanobis_gate, measurement_std=args.depth_measurement_std, acceleration_std=args.depth_acceleration_std, **appearance_options) if args.depth_tracking else None
    start = float(motion.timestamp.iloc[0])
    next_time = start
    skipped = 0
    output = directory / profile
    output.mkdir(parents=True, exist_ok=True)
    for row in motion.itertuples(index=False):
        index = int(np.argmin(np.abs(rgb_times - row.timestamp)))
        rgb_row = rgb_motion.iloc[index]
        gap = abs(float(rgb_row.timestamp) - row.timestamp)
        if gap > args.max_sync_gap:
            skipped += 1
            continue
        image = read_frame(directory, rgb_row)
        values = read_depth(directory, row)
        rgb_mask = rgb_detector.mask_stages(rgb_detector.raw_mask(image))[0] if rgb_detector is not None else None
        mask = detector.foreground(values, rgb_mask)
        points, u, v = detector.back_project(values, mask)
        results = []
        for epsilon in args.depth_epsilons:
            t = time.perf_counter()
            detections, labels = detector.cluster(points, u, v, epsilon)
            rows.append({'timestamp': row.timestamp, 'rgb_frame': int(rgb_row.frame), 'sync_gap_s': gap, 'epsilon_m': epsilon, 'foreground_pixels': int(mask.sum()), 'sampled_points': len(points), 'cluster_count': len(detections), 'retained_points': int((labels >= 0).sum()), 'clustering_ms': (time.perf_counter() - t) * 1000})
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV) if args.appearance else None
            for detection in detections:
                if hsv is not None:
                    selected = labels == detection['label']
                    detection['appearance'] = cluster_histogram(hsv, u[selected], v[selected])
                clusters.append([row.timestamp, epsilon, detection['label'], *detection['xyz'], *detection['bbox'], detection['point_count']])
            results.append((epsilon, detections, labels))
        if tracker is not None:
            t = time.perf_counter()
            tracks = tracker.update(results[0][1], float(row.timestamp))
            tracking_times.append((time.perf_counter() - t) * 1000)
            track_rows.extend({'timestamp': row.timestamp, 'rgb_frame': int(rgb_row.frame), **track} for track in tracks)
            frame_counts.append({'timestamp': row.timestamp, 'confirmed_tracks': len(tracks), 'matched_tracks': sum(track['matched'] for track in tracks)})
        if row.timestamp + 1e-9 >= next_time:
            panel = depth_tracking_panel(image, tracks, (k[0], k[4], k[2], k[5]), row.timestamp - start) if tracker is not None else depth_panel(image, mask, u, v, results, row.timestamp - start, args.depth_stride)
            images.append(Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)))
            next_time += (np.floor((row.timestamp - next_time + 1e-9) * args.fps) + 1) / args.fps
    if not rows or not images:
        raise ValueError('No synchronized motion frames')
    table = pd.DataFrame(rows)
    table.to_csv(output / 'depth_clustering_diagnostics.csv', index=False)
    pd.DataFrame(clusters, columns=['timestamp', 'epsilon_m', 'cluster_id', 'x_m', 'y_m', 'z_m', 'x', 'y', 'width', 'height', 'point_count']).to_csv(output / 'depth_clusters.csv', index=False)
    counts = pd.crosstab(table.cluster_count, table.epsilon_m)
    counts.to_csv(output / 'depth_clustering_counts.csv')
    settings = {**{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, 'profile': profile, 'background_frames': len(background), 'matched_depth_frames': len(motion) - skipped, 'skipped_depth_frames': skipped, 'max_observed_sync_gap_s': float(table.sync_gap_s.max()), 'intrinsics': [k[0], k[4], k[2], k[5]], 'coordinate_frame': next(iter(frames)), 'background_valid_fraction': float(np.isfinite(detector.background).mean())}
    (output / 'depth_clustering_settings.json').write_text(json.dumps(settings, indent=2))
    gif_name = 'depth_tracking.gif' if tracker is not None else 'depth_clustering_comparison.gif'
    images[0].save(output / gif_name, save_all=True, append_images=images[1:], duration=max(20, round(1000 / args.fps)), loop=0, disposal=2, optimize=False)
    if tracker is not None:
        fields = ['timestamp', 'rgb_frame', 'track_id', 'x_m', 'z_m', 'vx_mps', 'vz_mps', 'matched', 'hits', 'position_std_m', 'cluster_id', 'observed_x_m', 'observed_y_m', 'observed_z_m', 'x', 'y', 'width', 'height']
        pd.DataFrame(track_rows, columns=fields).to_csv(output / 'depth_tracks.csv', index=False)
        pd.DataFrame(frame_counts).to_csv(output / 'depth_track_counts.csv', index=False)
        stats = {'coordinate_frame': 'camera_optical_XZ', 'confirmed_track_ids': sorted({track['track_id'] for track in track_rows}), 'confirmed_track_observations': len(track_rows), 'matched_observations': sum(track['matched'] for track in track_rows), 'processed_frames': len(frame_counts), 'mean_tracking_ms': float(np.mean(tracking_times)), 'ground_truth_used': False}
        if args.appearance:
            stats['appearance_reidentifications'] = tracker.reidentifications
            diagnostic_fields = ['timestamp', 'track_id', 'cluster_id', 'gap_s', 'color_distance', 'nearest_other_color_distance', 'displacement_m', 'spatial_limit_m', 'reason']
            diagnostics = pd.DataFrame(tracker.reid_diagnostics, columns=diagnostic_fields)
            diagnostics.to_csv(output / 'appearance_reid_diagnostics.csv', index=False)
            stats['reid_diagnostic_counts'] = diagnostics.reason.value_counts().to_dict()
        (output / 'depth_tracking_stats.json').write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
    print(counts.to_string())
    print(f'Saved depth diagnostics to {output}; skipped {skipped} unmatched depth frames')


def main():
    """Parse parameters and run offline camera tracking."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', nargs='?')
    parser.add_argument('--config', type=Path, help='Load saved experiment parameters')
    parser.add_argument('--publish-results', type=Path, help='Publish final depth tracking artifacts')
    parser.add_argument('--no-publish', action='store_true', help='Keep results in the experiment directory only')
    parser.add_argument('--min-area-fraction', type=float, default=0.0006)
    parser.add_argument('--variance-threshold', type=float, default=16.0)
    parser.add_argument('--max-age', type=float, default=0.8)
    parser.add_argument('--diagnostics', action='store_true', help='Compare RGB segmentation stages without tracking')
    parser.add_argument('--profile', help='Output subdirectory; defaults depend on mode')
    parser.add_argument('--opening-size', type=int, help='Odd opening kernel size in pixels; 1 disables opening')
    parser.add_argument('--closing-size', type=int, help='Odd closing kernel size in pixels; 1 disables closing')
    parser.add_argument('--segmentation', choices=['contours', 'watershed'], default='contours')
    parser.add_argument('--watershed-peak-fraction', type=float, default=0.45)
    parser.add_argument('--watershed-min-distance', type=int, default=8)
    parser.add_argument('--fps', type=float, default=5.0, help='Diagnostic GIF sampling rate')
    parser.add_argument('--depth-diagnostics', action='store_true', help='Compare metric 3D DBSCAN radii without tracking')
    parser.add_argument('--depth-tracking', action='store_true', help='Track metric XZ detections with persistent IDs')
    parser.add_argument('--appearance', action='store_true')
    parser.add_argument('--appearance-weight', type=float, default=0.5)
    parser.add_argument('--appearance-gate', type=float, default=0.65)
    parser.add_argument('--reid-gate', type=float, default=0.35)
    parser.add_argument('--reid-margin', type=float, default=0.12)
    parser.add_argument('--reid-age', type=float, default=5.0)
    parser.add_argument('--reid-speed', type=float, default=1.5)
    parser.add_argument('--depth-min-hits', type=int, default=3)
    parser.add_argument('--depth-tentative-age', type=float, default=0.25)
    parser.add_argument('--depth-distance-gate', type=float, default=0.65)
    parser.add_argument('--depth-mahalanobis-gate', type=float, default=9.21)
    parser.add_argument('--depth-measurement-std', type=float, default=0.15)
    parser.add_argument('--depth-acceleration-std', type=float, default=0.8)
    parser.add_argument('--foreground', choices=['depth', 'rgb-depth'], default='depth')
    parser.add_argument('--depth-threshold', type=float, default=0.15)
    parser.add_argument('--depth-stride', type=int, default=2)
    parser.add_argument('--depth-min-samples', type=int, default=5)
    parser.add_argument('--depth-min-points', type=int, default=50)
    parser.add_argument('--depth-epsilons', nargs='+', type=float, default=None)
    parser.add_argument('--max-sync-gap', type=float, default=0.05)
    config_args, _ = parser.parse_known_args()
    if config_args.config is not None:
        try:
            config = json.loads(config_args.config.read_text())
            if not isinstance(config, dict):
                raise ValueError('Expected a JSON object')
            supported = {action.dest for action in parser._actions} - {'help', 'config'}
            if set(config) - supported:
                raise ValueError(f'Unknown settings: {sorted(set(config) - supported)}')
            parser.set_defaults(**config)
        except (OSError, ValueError) as error:
            parser.error(f'Cannot load configuration: {error}')
    args = parser.parse_args()
    if args.directory is None:
        parser.error('Provide a recording directory or configuration')
    if args.appearance and not args.depth_tracking:
        parser.error('--appearance requires depth tracking')
    if args.no_publish:
        args.publish_results = None
    if args.publish_results and not args.depth_tracking:
        parser.error('Publishing requires depth tracking mode')
    if sum((args.depth_diagnostics, args.diagnostics, args.depth_tracking)) > 1:
        parser.error('Choose one experiment mode')
    if args.depth_epsilons is None:
        args.depth_epsilons = [0.40] if args.depth_tracking else [0.15, 0.20, 0.25, 0.30]
    if args.depth_tracking and len(args.depth_epsilons) != 1:
        parser.error('Depth tracking requires one clustering epsilon')
    if args.depth_min_hits < 1 or any(not np.isfinite(v) or v <= 0 for v in (args.max_age, args.depth_tentative_age, args.depth_distance_gate, args.depth_mahalanobis_gate, args.depth_measurement_std, args.depth_acceleration_std)):
        parser.error('Invalid tracking parameters')
    if any(not np.isfinite(v) or v <= 0 for v in [args.depth_threshold, args.max_sync_gap, *args.depth_epsilons]) or min(args.depth_stride, args.depth_min_samples, args.depth_min_points) < 1:
        parser.error('Invalid depth parameters')
    if args.depth_diagnostics:
        args.depth_epsilons = sorted(set(args.depth_epsilons))
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error('FPS must be positive')
    options = {'opening_size': args.opening_size, 'closing_size': args.closing_size, 'segmentation': args.segmentation, 'watershed_peak_fraction': args.watershed_peak_fraction, 'watershed_min_distance': args.watershed_min_distance}
    profile = args.profile or ('camera_depth_tracking' if args.depth_tracking else 'camera_depth_diagnostics' if args.depth_diagnostics else 'camera_diagnostics' if args.diagnostics else 'camera_tracking_watershed' if args.segmentation == 'watershed' else 'camera_tracking')
    if Path(profile).name != profile or profile in ('.', '..'):
        parser.error('Profile must be a single directory name')
    if args.depth_diagnostics or args.depth_tracking:
        run_depth_diagnostics(args, profile, options)
        if args.publish_results:
            source = Path(args.directory) / profile
            destination = Path(args.publish_results)
            destination.mkdir(parents=True, exist_ok=True)
            for name in ('depth_tracking.gif', 'depth_tracking_stats.json', 'depth_clustering_settings.json', 'depth_clustering_counts.csv', 'depth_track_counts.csv'):
                if (source / name).resolve() != (destination / name).resolve():
                    shutil.copy2(source / name, destination / name)
            print(f'Published final results to {destination}')
    elif args.diagnostics:
        run_diagnostics(args.directory, args.min_area_fraction, args.variance_threshold, profile, args.fps, **options)
    else:
        run_tracking(args.directory, args.min_area_fraction, args.variance_threshold, args.max_age, profile, **options)


if __name__ == '__main__':
    main()
