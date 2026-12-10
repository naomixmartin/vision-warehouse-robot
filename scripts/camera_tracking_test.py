import argparse
import json
import time

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from robotics.camera_detection import CameraDetector
from robotics.camera_tracking import CameraTracker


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


def run_tracking(directory, min_area_fraction, variance_threshold, max_age):
    """Run the complete classical camera detection and tracking pipeline."""
    directory = Path(directory)
    output = directory / 'camera_tracking'
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_rgb_manifest(directory)
    detector = CameraDetector(min_area_fraction, variance_threshold)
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
    stats.update({'min_area_fraction': min_area_fraction, 'variance_threshold': variance_threshold, 'max_track_age_s': max_age})
    (output / 'camera_tracking_stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f'Saved camera detections and tracks to {output}')


def main():
    """Parse parameters and run offline camera tracking."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--min-area-fraction', type=float, default=0.0006)
    parser.add_argument('--variance-threshold', type=float, default=16.0)
    parser.add_argument('--max-age', type=float, default=0.8)
    args = parser.parse_args()
    run_tracking(args.directory, args.min_area_fraction, args.variance_threshold, args.max_age)


if __name__ == '__main__':
    main()
