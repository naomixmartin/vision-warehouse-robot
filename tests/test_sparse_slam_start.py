"""Verify that sparse SLAM observations do not inflate unknown cells into the robot."""
import argparse
import numpy as np
from robotics.live_map import LiveOccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit
from robotics.navigation import NavigationCoordinator
from robotics.exploration import ExplorationCoordinator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', nargs='?')
    args = parser.parse_args()
    if args.map:
        with np.load(args.map) as data:
            grid = LiveOccupancyGrid(np.where(data['grid'] == 1, 100, data['grid']), float(data['resolution']), data['origin'])
        pose = (-0.35289287558473775, 0.0, -2.9485354159275143)
    else:
        values = np.full((100, 100), -1, dtype=np.int8)
        values[20:80, 20:80] = 0
        values[50, 46] = -1
        values[25:35, 30:40] = 100
        grid = LiveOccupancyGrid(values, 0.05, (-2.5, -2.5, 0))
        pose = (*grid.grid_to_world(50, 50), 0.0)
    start = grid.world_to_grid(*pose[:2])
    assert PathPlanner(grid, safety_margin=0.08).costmap[start]
    planner = PathPlanner(grid, safety_margin=0.08, inflate_unknown=False)
    assert not planner.costmap[start]
    assert np.all(planner.costmap[grid.grid != 0])
    controller = RegulatedPurePursuit(lookahead_distance=0.35, max_speed=0.15, max_angular_speed=0.6)
    navigation = NavigationCoordinator(grid, planner, controller)
    exploration = ExplorationCoordinator(grid, navigation, coarse_to_fine=True)
    before = grid.grid.copy()
    exploration.step(pose)
    assert exploration.stage == 'coarse' and navigation.status == 'navigating'
    assert np.array_equal(before, grid.grid)
    assert all(not planner.is_collision(*point) for point in controller.path)
    assert not planner.is_path_blocked(controller.path)
    v, w = navigation.compute_command(pose)
    assert abs(v)+abs(w)>0
    print(f'Safe coarse goal: {exploration.goal}; initial command: {v:.3f}, {w:.3f}')


if __name__ == '__main__':
    main()
