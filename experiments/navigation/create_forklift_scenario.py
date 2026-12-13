"""Create a map-validated version of the successful pedestrian demo with a forklift."""
import argparse
from pathlib import Path

import numpy as np

from robotics.static_map import StaticOccupancyMap
from robotics.object_scenario import write_json, validate_objects, validate_scenario_parameters
from experiments.navigation.moving_perception_demo import default_pedestrians, clear_segment


def clear_footprint(static_map, x, y0, y1, size, margin=0.25):
    """Check the nominal axis-aligned swept forklift footprint and its margin."""
    half_x, half_y = np.asarray(size[:2]) / 2 + margin
    low = np.array([x-half_x, min(y0, y1)-half_y])
    high = np.array([x+half_x, max(y0, y1)+half_y])
    step = static_map.resolution / 2
    xs = np.linspace(low[0], high[0], int(np.ceil((high[0]-low[0])/step))+1)
    ys = np.linspace(low[1], high[1], int(np.ceil((high[1]-low[1])/step))+1)
    xx, yy = np.meshgrid(xs, ys)
    rows, cols, valid = static_map.world_to_grid(np.column_stack((xx.ravel(), yy.ravel())))
    return bool(valid.all() and static_map.free[rows, cols].all())


def create_scenario(static_map):
    """Preserve the two pedestrian trajectories and place a lateral forklift beyond the goal."""
    goal = [-5.0, 0.0]
    if not clear_segment(static_map, [-0.32, 0.0], goal):
        raise RuntimeError('The original navigation corridor is not clear on this map')
    objects = default_pedestrians(static_map, goal)
    size = [1.14, 3.16, 2.13]
    # the previous forklift experiment used yaw zero and translation along y
    # keep the entire nominal footprint beyond the goal and pedestrian endpoints
    farthest_x = min(goal[0], *(min(obj['start'][0], obj['end'][0])-obj['size'][0]/2 for obj in objects))
    forklift = None
    for x in (-6.75, -6.5, -7.0, -7.25, -8.0, -8.5, -9.0, -9.5):
        if x + size[0]/2 + 0.25 > farthest_x - 0.35:
            continue
        for y0, y1 in ((-0.6, 0.9), (-0.3, 1.2), (0.0, 1.5), (0.4, 1.9), (-0.4, 0.7), (0.0, 1.1), (0.5, 1.6), (1.0, 2.1)):
            if clear_footprint(static_map, x, y0, y1, size):
                forklift = {'id': 'forklift_1', 'kind': 'forklift', 'size': size, 'color': [0.9, 0.7, 0.2, 1.0], 'start': [x, y0, 0.0], 'end': [x, y1, 0.0], 'speed': 0.35, 'start_delay': 0.0, 'yaw': 0.0}
                break
        if forklift is not None:
            break
    if forklift is None:
        raise RuntimeError('No clear lateral forklift footprint found beyond the goal; no scenario written')
    config = {'duration': 125.0, 'background_duration': 1.0, 'settle_duration': 1.0, 'ground_truth_rate': 20.0, 'objects': objects + [forklift]}
    validate_scenario_parameters(config)
    validate_objects(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', default='maps/warehouse.yaml')
    parser.add_argument('--output', type=Path, default=Path('configs/navigation/autonomy_forklift.json'))
    args = parser.parse_args()
    config = create_scenario(StaticOccupancyMap(args.map))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, config)
    for obj in config['objects']:
        print(f"{obj['id']}: {obj['start']} -> {obj['end']}, {obj['speed']} m/s")
    print(f'Scenario saved to {args.output}')


if __name__ == '__main__':
    main()
