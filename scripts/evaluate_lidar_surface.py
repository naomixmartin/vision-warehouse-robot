import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_lidar_tracking import load_truth, summarize_counts
from robotics.multi_object_tracking import gated_assignment


def footprint_distances(points, centers, headings, objects):
    """Measure distance outside approximate ground-truth footprints."""
    distances = np.empty((len(points), len(objects)))
    for j, obj in enumerate(objects):
        c, s = np.cos(headings[j]), np.sin(headings[j])
        local = (points - centers[j]) @ np.array([[c, -s], [s, c]])
        half = np.asarray(obj['size'][:2], dtype=float) / 2
        if obj.get('kind') == 'forklift':
            # the model origin is offset from the complete body/forks footprint
            local[:, 1] -= 0.71
        distances[:, j] = np.linalg.norm(np.maximum(np.abs(local) - half, 0), axis=1)
    return distances


def evaluate(directory, profile, gate):
    """Compare tracks to approximate footprints, not exact object centers."""
    output = directory / profile
    with np.load(output / 'observations.npz') as archive:
        timestamps = archive['timestamps']
        motion = archive['valid'] & (archive['phases'] == 'motion')
    _, objects, positions, _, headings, available = load_truth(directory, timestamps)
    valid = motion & available.all(axis=1)
    if not valid.any():
        raise ValueError('No synchronized motion frames')
    results = {}
    for filename in ('detections', 'tracks'):
        table = pd.read_csv(output / f'{filename}.csv')
        groups = dict(tuple(table.groupby('frame')))
        counts = np.zeros(3, dtype=int)
        switches = 0
        fragments = 0
        previous_ids = {}
        previous_matches = set()
        outside_errors = []
        for frame in np.flatnonzero(valid):
            rows = groups.get(frame, table.iloc[:0])
            points = rows[['x', 'y']].to_numpy(dtype=float)
            distances = footprint_distances(points, positions[frame], headings[frame], objects)
            # use center distance only to break ties between overlapping footprints
            center_distance = np.linalg.norm(points[:, None, :] - positions[frame][None, :, :], axis=2)
            matches = gated_assignment(distances + 0.01 * center_distance, distances <= gate)
            counts += [len(matches), len(rows) - len(matches), len(objects) - len(matches)]
            current_matches = set()
            for i, j in matches:
                outside_errors.append(distances[i, j])
                current_matches.add(j)
                if filename == 'tracks':
                    track_id = int(rows.iloc[i].track_id)
                    if j in previous_ids:
                        switches += int(previous_ids[j] != track_id)
                        fragments += int(j not in previous_matches)
                    previous_ids[j] = track_id
            previous_matches = current_matches
        results[filename] = summarize_counts(*counts)
        results[filename]['mean_outside_footprint_m'] = float(np.mean(outside_errors)) if outside_errors else None
        if filename == 'tracks':
            results[filename].update(id_switches=switches, fragmentations=fragments, distinct_track_ids=int(table[table.frame.isin(np.flatnonzero(valid))].track_id.nunique()))
    results.update(evaluated_frames=int(valid.sum()), footprint_gate_m=gate, caveat='Approximate footprint association; all present objects counted, including occluded objects. Not exact visibility or surface ground truth. Zero outside distance does not imply exact localization.')
    (output / 'footprint_metrics.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--profile', choices=['lidar_tracking', 'lidar_tracking_v2'], default='lidar_tracking_v2')
    parser.add_argument('--gate', type=float, default=0.20)
    args = parser.parse_args()
    if args.gate < 0:
        parser.error('gate must be nonnegative')
    evaluate(args.directory, args.profile, args.gate)


if __name__ == '__main__':
    main()
