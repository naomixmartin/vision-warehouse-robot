import heapq
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from robotics.frontier_exploration import find_frontiers


def select_frontier_path(grid, planner, robot_cell, min_size=5, max_candidates=12, excluded_goals=None):
    """Find the lowest-cost reachable frontier using a single Dijkstra search."""
    excluded_goals = set() if excluded_goals is None else set(excluded_goals)

    # calculate obstacle inflation and movement costs only once
    planner.update_costmap()

    if not grid.in_bounds(*robot_cell) or planner.costmap[robot_cell]:
        return None

    frontiers = find_frontiers(grid.grid, robot_cell, min_size=min_size, free_threshold=0, goal_clearance_cells=0)

    if not frontiers:
        return None

    # identify safe candidate goals for each frontier cluster
    safe = ~planner.costmap
    _, nearest = distance_transform_edt(~safe, return_indices=True)
    goals = {}

    for frontier in frontiers:
        cells = frontier["cells"]
        indices = np.linspace(0, len(cells) - 1, min(len(cells), max_candidates), dtype=int)

        for i in indices:
            row, col = cells[i]
            goal = (int(nearest[0, row, col]), int(nearest[1, row, col]))

            if goal != robot_cell and safe[goal] and goal not in excluded_goals:
                goals.setdefault(goal, frontier)

    if not goals:
        return None

    # search outward from the robot using the existing movement costs
    queue = [(0.0, robot_cell)]
    distances = {robot_cell: 0.0}
    came_from = {}

    while queue:
        cost, current = heapq.heappop(queue)

        if cost > distances[current]:
            continue

        # the first settled frontier goal has the lowest reachable path cost
        if current in goals:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()
            goal = path[-1]

            return {
                "frontier": goals[goal],
                "goal": goal,
                "path": path,
                "path_cost": cost,
                "score": cost
            }

        for neighbor, step_cost in planner.neighbors(current):
            new_cost = cost + step_cost

            if new_cost < distances.get(neighbor, math.inf):
                distances[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(queue, (new_cost, neighbor))

    return None
