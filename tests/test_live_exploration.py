"""Exercise frontier selection, live map expansion, recovery and actual RPP motion without ROS."""
import math
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from robotics.live_map import LiveOccupancyGrid, save_map
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit
from robotics.navigation import NavigationCoordinator
from robotics.exploration import ExplorationCoordinator
from robotics.frontier_navigation import select_frontier_path
from robotics.frontier_exploration import find_frontiers


def main():
    # large and small unknown regions are separated by observed free space
    values = np.zeros((100, 140), dtype=np.int8)
    values[0, :] = values[-1, :] = values[:, 0] = values[:, -1] = 100
    values[45:49, 40:44] = -1
    values[20:80, 65:90] = -1
    grid = LiveOccupancyGrid(values, 0.05, (-2.0, -2.0, 0.0))
    planner = PathPlanner(grid)
    start = (50, 20)
    clusters = find_frontiers(grid.grid, start, goal_clearance_cells=0)
    assert len(clusters) == 2
    assert all(abs(f['distance']-math.dist(f['goal'], start)) < 1e-9 for f in clusters)
    result = select_frontier_path(grid, planner, start)
    assert result and result['frontier']['size'] == max(f['size'] for f in clusters)
    assert all(not planner.costmap[cell] for cell in result['path'])
    print('Information-gain preference and safe reachability: PASS')
    controller = RegulatedPurePursuit(lookahead_distance=0.35, max_speed=0.15, max_angular_speed=0.6)
    nav = NavigationCoordinator(grid, planner, controller)
    explorer = ExplorationCoordinator(grid, nav)
    pose = (*grid.grid_to_world(*start), 0.0)
    explorer.step(pose)
    goal = explorer.goal
    assert goal and nav.status == 'navigating'
    path = list(controller.path)
    history_point = grid.grid_to_world(60, 30)
    explorer.visited_goals.add(history_point)

    # prepend rows and columns, reproducing the shifted origin of an expanded SLAM map
    expanded = np.pad(values, ((12, 6), (17, 9)), constant_values=-1)
    grid.replace(expanded, 0.05, (-2.0-17*0.05, -2.0-12*0.05, 0.0))
    assert grid.world_to_grid(*history_point) == (72, 47)
    assert (72, 47) in explorer.excluded_goals()
    assert grid.world_to_grid(*pose[:2]) == (62, 37)
    explorer.step(pose, map_updated=True)
    assert explorer.goal == goal and controller.path == path
    print('Map expansion, shifted origin, active path and goal history: PASS')

    # use actual RPP and A* with a changing map; no motion enters an inflated cell
    for i in range(2500):
        v, w = explorer.step(pose)
        if explorer.status == 'idle':
            break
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
    assert goal in explorer.visited_goals and math.dist(pose[:2], goal) <= controller.goal_tolerance
    print(f'Real A*/RPP exploration goal reached after {i*0.1:.1f} simulated seconds: PASS')

    # validate arbitrary planar origin rotation and map serialization
    rotated = LiveOccupancyGrid(values, 0.05, (1.2, -3.1, 0.37))
    for cell in [(0, 0), (50, 20), (99, 139)]:
        assert rotated.world_to_grid(*rotated.grid_to_world(*cell)) == cell
    with tempfile.TemporaryDirectory() as tmp:
        save_map(rotated, Path(tmp))
        data = np.load(Path(tmp)/'map.npz')
        assert np.array_equal(data['grid'], rotated.grid)
        assert np.allclose(data['origin'], rotated.origin)
        pixels = np.flipud(np.asarray(Image.open(Path(tmp)/'map.pgm')))
        assert np.array_equal(pixels, np.where(rotated.grid == 1, 0, np.where(rotated.grid == 0, 254, 205)))
    print('Rotated map coordinates and map export: PASS')


if __name__ == '__main__':
    main()
