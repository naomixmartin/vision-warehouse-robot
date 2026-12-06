import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from robotics.frontier_exploration import find_frontiers


def select_frontier_path(grid, planner, robot_cell, min_size=5, max_candidates=12, excluded_goals=None):
    """
    Find the nearest / lowest-cost reachable frontier using the existing A* planner.

    Args:
        grid: The project's OccupancyGrid instance.
        planner: The existing PathPlanner instance.
        robot_cell: Current robot position as (row, col).
        min_size: Minimum number of cells in a frontier cluster.
        max_candidates: Maximum candidate goals evaluated per cluster.

    Returns:
        A dictionary containing the frontier, goal, path, and path cost,
        or None if no reachable frontier is found.
    """
    excluded_goals = set() if excluded_goals is None else set(excluded_goals)
    planner.update_costmap()

    if not grid.in_bounds(*robot_cell) or planner.costmap[robot_cell]:
        return None

    frontiers = find_frontiers(grid.grid, robot_cell, min_size=min_size, free_threshold=0, goal_clearance_cells=0)

    if not frontiers:
        return None

    # identify the nearest safe cells along frontier boundaries
    safe = ~planner.costmap
    _, nearest = distance_transform_edt(~safe, return_indices=True)

    best = None
    best_cost = math.inf

    for frontier in frontiers:
        cells = frontier["cells"]
        candidates = set()

        # sample locations along the frontier rather than only its center
        indices = np.linspace(0, len(cells) - 1, min(len(cells), max_candidates), dtype=int)

        for i in indices:
            row, col = cells[i]
            goal = (int(nearest[0, row, col]), int(nearest[1, row, col]))

            if goal != robot_cell and safe[goal] and goal not in excluded_goals:
                candidates.add(goal)

        # evaluate nearby candidates first
        candidates = sorted(candidates, key=lambda p: math.hypot(p[0] - robot_cell[0], p[1] - robot_cell[1]))

        for goal in candidates:
            path = planner.plan(tuple(robot_cell), goal)

            if len(path) < 2:
                continue

            # calculate the actual A* route cost
            path_cost = 0.0

            for a, b in zip(path[:-1], path[1:]):
                step = math.hypot(b[0] - a[0], b[1] - a[1])
                penalty = (planner.obstacle_cost[a] + planner.obstacle_cost[b]) / 2
                path_cost += step * (1 + penalty)

            if path_cost < best_cost:
                best_cost = path_cost
                best = {"frontier": frontier, "goal": goal, "path": path, "path_cost": path_cost, "score": path_cost}

    return best
