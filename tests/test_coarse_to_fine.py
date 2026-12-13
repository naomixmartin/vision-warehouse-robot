"""Validate coarse-to-fine exploration with a real planner and controller."""
import math
import numpy as np
from robotics.live_map import LiveOccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit
from robotics.navigation import NavigationCoordinator
from robotics.exploration import ExplorationCoordinator


def main():
    values = np.zeros((100, 100), dtype=np.int8)
    values[0, :] = values[-1, :] = values[:, 0] = values[:, -1] = 100
    values[50, 60] = -1
    grid = LiveOccupancyGrid(values, 0.05, (-2.5, -2.5, 0.0))
    planner = PathPlanner(grid)
    controller = RegulatedPurePursuit(lookahead_distance=0.35, max_speed=0.15, max_angular_speed=0.6)
    nav = NavigationCoordinator(grid, planner, controller)
    exp = ExplorationCoordinator(grid, nav, coarse_to_fine=True)
    pose = (*grid.grid_to_world(50, 30), 0.0)
    # coarse ignores the four-cell frontier, but fine must reconsider it
    assert exp.step(pose) == (0.0, 0.0) and exp.stage == 'fine' and exp.status == 'idle'
    # retain coarse history but do not let it suppress refinement
    old_goal = grid.grid_to_world(50, 54)
    exp.visited_goals.add(old_goal)
    exp.failed_goals.add(old_goal)
    assert exp.step(pose) == (0.0, 0.0) and exp.status == 'exploring'
    assert exp.goal == old_goal
    goal = exp.goal
    assert goal is not None and not planner.is_collision(*goal)
    print('Small frontier triggers fine stage and a safe reachable goal: PASS')
    for i in range(3000):
        v, w = exp.step(pose)
        if exp.status == 'idle':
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
    assert exp.pending_visit is not None and exp.stage_goals['fine'] == 1
    assert math.dist(pose[:2], goal) <= controller.goal_tolerance
    exp.assess_visit()
    assert exp.goal_outcomes[-1][3] == 0
    assert grid.world_to_grid(*goal) in exp.excluded_goals()
    print(f'Actual A*/RPP fine goal reached in {i*0.1:.1f} s; no-gain viewpoint excluded: PASS')
    # unchanged map expansion should not release a visited viewpoint
    expanded = np.pad(values, ((10, 10), (10, 10)), constant_values=-1)
    grid.replace(expanded, 0.05, (-3.0, -3.0, 0.0))
    assert grid.world_to_grid(*goal) in exp.excluded_goals()
    # a meaningful local map change re-enables the viewpoint
    r, c = grid.world_to_grid(*goal)
    grid.grid[r+8:r+18, c-5:c+5] = -1
    assert grid.world_to_grid(*goal) not in exp.excluded_goals()
    print('World-coordinate exclusion survives map expansion and unlocks after local change: PASS')
    # measure newly observed space using the same world-coordinate neighborhood
    before = exp.local_observation(goal)
    grid.grid[r+8:r+18, c-5:c+5] = 0
    exp.pending_visit = (goal, before)
    exp.assess_visit()
    assert exp.goal_outcomes[-1][3] >= 5
    print('Positive local information gain measured: PASS')
    # separate completed map: transition then report complete, not stalled
    grid.replace(np.zeros((100, 100), dtype=np.int8), 0.05, (-2.5, -2.5, 0.0))
    exp = ExplorationCoordinator(grid, nav, coarse_to_fine=True)
    exp.step(pose, map_updated=True)
    assert exp.stage == 'fine' and exp.status == 'idle'
    exp.step(pose, map_updated=True)
    assert exp.status == 'complete'
    # unreachable unknown region surrounded by occupied cells remains stalled
    grid.grid[40:60, 40:60] = 1
    grid.grid[45:55, 45:55] = -1
    # free island inside the obstacle ring produces a frontier, but is unreachable
    grid.grid[46:54, 46:54] = 0
    grid.grid[49, 49] = -1
    pose = (*grid.grid_to_world(20, 20), 0.0)
    exp = ExplorationCoordinator(grid, nav, coarse_to_fine=True)
    exp.step(pose, map_updated=True)
    exp.step(pose, map_updated=True)
    assert exp.stage == 'fine' and exp.status == 'stalled'
    print('Complete vs unreachable/stalled termination: PASS')


if __name__ == '__main__':
    main()
