import heapq
import math
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from robotics.frontier_exploration import find_frontiers


def select_frontier_path(grid, planner, robot_cell, min_size=5, max_candidates=12, excluded_goals=None, min_goal_distance=0.35):
    """Choose a reachable frontier by weighted travel cost per square root of frontier length."""
    excluded_goals = set() if excluded_goals is None else set(excluded_goals)
    planner.update_costmap()
    if not grid.in_bounds(*robot_cell) or planner.costmap[robot_cell]:
        return None
    frontiers = find_frontiers(grid.grid, robot_cell, min_size=min_size, free_threshold=0, goal_clearance_cells=0)
    if not frontiers:
        return None

    # find safe cells in the robot's connected component; diagonal corner cutting is forbidden
    components, _ = label(~planner.costmap)
    safe = components == components[robot_cell]
    distance, nearest = distance_transform_edt(~safe, return_indices=True)
    goals = {}
    for frontier in frontiers:
        cells = np.asarray(frontier['cells'])
        # sample spatially, not in breadth-first traversal order
        axis = int(np.argmax(np.ptp(cells, axis=0)))
        cells = cells[np.argsort(cells[:, axis], kind='stable')]
        indices = np.linspace(0, len(cells)-1, len(cells) if max_candidates is None else min(len(cells), max_candidates), dtype=int)
        for row, col in cells[indices]:
            if distance[row, col]*grid.resolution > planner.clearance+0.25:
                continue
            goal = (int(nearest[0, row, col]), int(nearest[1, row, col]))
            if goal in excluded_goals or math.dist(goal, robot_cell)*grid.resolution < min_goal_distance:
                continue
            # reject candidates reached by snapping across a wall (or forbidden unknown space)
            n = max(2, int(math.ceil(math.dist(goal, (row, col))*2))+1)
            segment = np.rint(np.linspace((row, col), goal, n)).astype(int)
            segment_values = grid.grid[segment[:, 0], segment[:, 1]]
            if np.any(segment_values > 0 if getattr(planner, "allow_unknown", False) else segment_values != 0):
                continue
            if goal not in goals or frontier['size'] > goals[goal]['size']:
                goals[goal] = frontier
    if not goals:
        return None

    # settle candidates with one Dijkstra search; stop once no unseen candidate can improve the score
    gain = {cell: math.sqrt(f['size']*grid.resolution) for cell, f in goals.items()}
    max_gain = max(gain.values())
    queue = [(0.0, robot_cell)]
    distances = {robot_cell: 0.0}
    came_from = {}
    best = None
    remaining = set(goals)
    while queue:
        cost, current = heapq.heappop(queue)
        if cost > distances[current]:
            continue
        if best is not None and cost*grid.resolution/max_gain > best[0]:
            break
        if current in remaining:
            remaining.remove(current)
            score = cost*grid.resolution/gain[current]
            candidate = (score, -goals[current]['size'], cost, current)
            if best is None or candidate < best:
                best = candidate
            if not remaining:
                break
        for neighbor, step_cost in planner.neighbors(current):
            new_cost = cost+step_cost
            if new_cost < distances.get(neighbor, math.inf):
                distances[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(queue, (new_cost, neighbor))
    if best is None:
        return None
    score, _, cost, goal = best
    path = [goal]
    while path[-1] in came_from:
        path.append(came_from[path[-1]])
    return {'frontier': goals[goal], 'goal': goal, 'path': path[::-1], 'path_cost': cost, 'score': score}
