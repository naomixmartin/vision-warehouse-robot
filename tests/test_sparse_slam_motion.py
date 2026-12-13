"""Exercise complete exploration motion through a sparse occupancy map."""
import argparse
import math
import numpy as np
from robotics.live_map import LiveOccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.path_following import FrontierPurePursuit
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
    planner = PathPlanner(grid, safety_margin=0.08, inflate_unknown=False)
    controller = FrontierPurePursuit(lookahead_distance=0.35, max_speed=0.15, max_angular_speed=0.6, goal_tolerance=0.08)
    navigation = NavigationCoordinator(grid, planner, controller)
    exploration = ExplorationCoordinator(grid, navigation, coarse_to_fine=True)
    exploration.step(pose)
    goal = exploration.goal
    assert goal is not None
    assert np.all(planner.costmap[grid.grid != 0])
    assert np.array_equal(planner.costmap, planner.inflated_obstacles | (grid.grid != 0))
    progress = (0.0, pose)
    max_speed = 0.0
    for i in range(1500):
        v, w = exploration.step(pose)
        max_speed = max(max_speed, v)
        if exploration.status != 'exploring':
            break
        assert controller.collision_free(pose, v, w, planner.is_collision)
        x, y, a = pose
        dt = 0.1
        if abs(w) < 1e-9:
            x += v*dt*math.cos(a)
            y += v*dt*math.sin(a)
        else:
            x += v/w*(math.sin(a+w*dt)-math.sin(a))
            y -= v/w*(math.cos(a+w*dt)-math.cos(a))
        pose = (x, y, a+w*dt)
        assert not planner.is_collision(x, y)
        t, old = progress
        if math.dist(pose[:2], old[:2]) >= 0.05 or abs(math.atan2(math.sin(pose[2]-old[2]), math.cos(pose[2]-old[2]))) >= 0.15:
            progress = (i*dt, pose)
        else:
            assert i*dt-t < 15, 'Insufficient motion watchdog would trigger'
    assert goal in exploration.visited_goals and math.dist(pose[:2], goal) <= controller.goal_tolerance
    assert exploration.total_recoveries == 0
    print(f'Goal reached in {i*0.1:.1f} s; maximum speed {max_speed:.3f} m/s; no recovery or collision')


if __name__ == '__main__':
    main()
