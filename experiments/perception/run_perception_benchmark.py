"""Run the saved LiDAR and depth tracking baselines on the warehouse benchmark."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = Path('data/processed/perception/object_motion_test')
SCENARIOS = ('pedestrian_crossing', 'pedestrian_crossing_identical', 'pedestrian_proximity', 'forklift_occlusion', 'camera_coverage', 'dense_warehouse')
APPEARANCE_SWEEP = {'A': (0.45, 0.12, 5.0), 'B': (0.55, 0.12, 5.0), 'C': (0.55, 0.05, 5.0), 'D': (0.55, 0.05, 10.0), 'E': (0.70, 0.05, 5.0)}
MODALITIES = {
    'lidar': ('lidar_tracking_test', 'lidar_tracking', 'lidar_tracking_benchmark'),
    'depth': ('camera_tracking_test', 'camera_tracking', 'camera_depth_benchmark'),
}


def available_profile(directory, base):
    """Choose an output profile without overwriting an earlier experiment."""
    profile, index = base, 2
    while (ROOT / directory / profile).exists():
        profile = f'{base}_{index:02d}'
        index += 1
    return profile


def validate_recording(scenario):
    """Check that a named recording exists and was completed."""
    directory = DATA / scenario
    metadata = json.loads((ROOT / directory / 'metadata.json').read_text())
    if not metadata.get('completed') or metadata.get('scenario', {}).get('name') != scenario:
        raise ValueError(f'Incomplete or mismatched recording: {directory}')
    return directory


def run_experiment(directory, modality, settings, temporary, ray_filter=False, track_age=None, appearance=False, appearance_trial=None, track_guided=False):
    """Run the existing experiment with saved parameters and local-only outputs."""
    module, _, base = MODALITIES[modality]
    if modality == 'lidar' and ray_filter:
        base = 'lidar_tracking_ray_filter'
    if modality == 'lidar' and track_guided:
        base = 'lidar_tracking_guided_final'
    if modality == 'depth' and track_age is not None:
        base = f'camera_depth_age_{track_age:.1f}s'
    if appearance:
        base = f'camera_depth_appearance_{appearance_trial or "E"}'
    profile = available_profile(directory, base)
    config = dict(settings)
    config.update(directory=str(directory), profile=profile)
    # never publish benchmark runs over the original baseline results
    config.pop('publish_results', None)
    if modality == 'depth':
        config.update(no_publish=True, depth_tracking=True, diagnostics=False, depth_diagnostics=False, appearance=False, max_age=0.8)
    else:
        config.update(tracking_only=False, no_gif=False, ray_filter=ray_filter or track_guided, track_guided=track_guided, no_publish=True)
    if modality == 'depth' and track_age is not None:
        config['max_age'] = track_age
    if appearance:
        config.update(appearance=True, max_age=1.6)
        if appearance_trial is not None:
            gate, margin, retention = APPEARANCE_SWEEP[appearance_trial]
            config.update(appearance_gate=0.70 if appearance_trial == 'E' else 0.65, reid_gate=gate, reid_margin=margin, reid_age=retention)
    path = temporary / f'{directory.name}_{modality}.json'
    path.write_text(json.dumps(config, indent=2))
    print(f'\n=== {directory.name}: {modality} ===\nOutput: {directory / profile}', flush=True)
    subprocess.run([sys.executable, '-m', f'experiments.perception.{module}', '--config', str(path)], cwd=ROOT, check=True)
    return directory / profile


def main():
    """Run all or selected scenarios sequentially using the finalized configurations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=None)
    parser.add_argument('--modality', choices=('both', 'lidar', 'depth', 'fusion'), default='both')
    parser.add_argument('--ray-filter', action='store_true', help='Enable map ray filtering for LiDAR runs')
    parser.add_argument('--track-guided', action='store_true', help='Enable final LiDAR track-guided clustering and ray filtering')
    parser.add_argument('--track-age-sweep', action='store_true', help='Test depth track ages of 1.2, 1.6 and 2.0 seconds')
    parser.add_argument('--appearance', action='store_true', help='Run appearance-enhanced depth tracking at 1.6s')
    parser.add_argument('--appearance-sweep', action='store_true', help='Run four appearance tuning trials')
    parser.add_argument('--appearance-trial', choices=tuple(APPEARANCE_SWEEP), help='Run one appearance configuration across the selected scenarios')
    args = parser.parse_args()
    if args.appearance_trial and args.appearance_sweep:
        parser.error('--appearance-trial and --appearance-sweep are mutually exclusive')
    if args.appearance_trial:
        args.appearance = True
    if args.appearance_sweep:
        args.appearance = True
    if args.scenarios is None:
        args.scenarios = ['forklift_occlusion', 'camera_coverage'] if args.appearance_sweep else list(SCENARIOS)
    if args.appearance and (args.modality != 'depth' or args.track_age_sweep):
        parser.error('--appearance requires --modality depth without --track-age-sweep')
    if args.track_age_sweep and args.modality != 'depth':
        parser.error('--track-age-sweep requires --modality depth')
    if (args.ray_filter or args.track_guided) and args.modality not in ('both', 'lidar'):
        parser.error('--ray-filter requires LiDAR')
    if args.modality == 'fusion':
        failures = []
        for scenario in args.scenarios:
            try:
                directory = validate_recording(scenario)
                profile = available_profile(directory, 'fusion_tracking_geometry')
                subprocess.run([sys.executable, '-m', 'experiments.perception.fusion_tracking_test', str(directory), '--profile', profile], cwd=ROOT, check=True)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                failures.append(scenario)
                print(f'FAILED: {scenario}: {error}', file=sys.stderr)
        return int(bool(failures))
    modalities = tuple(MODALITIES) if args.modality == 'both' else (args.modality,)
    scenarios = list(dict.fromkeys(args.scenarios))
    try:
        directories = [validate_recording(scenario) for scenario in scenarios]
        settings = {modality: json.loads((ROOT / 'configs' / MODALITIES[modality][1] / 'stationary_robot.json').read_text()) for modality in modalities}
    except (OSError, ValueError) as error:
        parser.error(str(error))

    successes, failures = [], []
    ages = (1.2, 1.6, 2.0) if args.track_age_sweep else (None,)
    trials = ('A', 'B', 'C', 'D') if args.appearance_sweep else (args.appearance_trial,)
    with tempfile.TemporaryDirectory(prefix='warehouse_benchmark_') as temporary:
        for directory in directories:
            for modality in modalities:
                for age in ages:
                    for trial in trials:
                        label = f'{modality} age={age}s' if age is not None else modality
                        try:
                            successes.append(run_experiment(directory, modality, settings[modality], Path(temporary), args.ray_filter, age, args.appearance, trial, args.track_guided))
                        except subprocess.CalledProcessError as error:
                            failures.append((directory.name, label, error.returncode))
                            print(f'Failed: {directory.name} / {label} (exit {error.returncode})', file=sys.stderr, flush=True)
    print(f'\nCompleted {len(successes)} of {len(directories) * len(modalities) * len(ages) * len(trials)} runs.')
    for path in successes:
        print(f'  {path}')
    for scenario, modality, code in failures:
        print(f'  FAILED: {scenario} / {modality} (exit {code})', file=sys.stderr)
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
