import heapq
import numpy as np
import math
from scipy.ndimage import distance_transform_edt


class PathPlanner:
    def __init__(self, grid, robot_width=0.339, robot_length=0.342,
                 safety_margin=0.05, obstacle_weight=3.0,
                 cost_decay_distance=0.5, inflate_unknown=True, allow_unknown=False, unknown_weight=2.0):
        """
        Initialize an A* path planner with configurable robot dimensions,
        obstacle clearance, and proximity-based movement costs.
        """
        self.grid = grid
        self.inflate_unknown = inflate_unknown
        self.allow_unknown = allow_unknown
        self.unknown_weight = unknown_weight
        if unknown_weight < 0 or (allow_unknown and inflate_unknown):
            raise ValueError("invalid unknown-space planning parameters")
        self.robot_width = robot_width
        self.robot_length = robot_length
        self.safety_margin = safety_margin
        self.obstacle_weight = obstacle_weight
        self.cost_decay_distance = cost_decay_distance

        if robot_width <= 0 or robot_length <= 0:
            raise ValueError("robot dimensions must be positive")
        if safety_margin < 0 or obstacle_weight < 0 or cost_decay_distance <= 0:
            raise ValueError("invalid obstacle cost parameters")

        # use a circular footprint enclosing the entire robot
        self.robot_radius = np.hypot(robot_width, robot_length) / 2
        self.clearance = self.robot_radius + safety_margin

        # store collision constraints and additional movement costs
        self.costmap = None
        self.obstacle_cost = None

        self.update_costmap()

    def update_costmap(self):
        """
        Inflate obstacles and calculate proximity-based movement costs.
        Penalize paths near obstacles while preserving safe passage.
        """
        # inflate unknown cells only when requested
        obstacles = self.grid.grid != 0 if self.inflate_unknown else self.grid.grid > 0

        # calculate distance to the nearest obstacle in meters
        obstacle_distance = distance_transform_edt(~obstacles) * self.grid.resolution if np.any(obstacles) else np.full(obstacles.shape, np.inf)

        # calculate distance to the nearest map boundary
        rows, cols = np.indices(self.grid.grid.shape)

        boundary_distance = np.minimum.reduce([
            rows + 0.5,
            cols + 0.5,
            self.grid.height - rows - 0.5,
            self.grid.width - cols - 0.5
        ]) * self.grid.resolution

        # consider both mapped obstacles and warehouse map boundaries
        distances = np.minimum(obstacle_distance, boundary_distance)

        # exclude cells too close for the robot to safely occupy
        self.inflated_obstacles = distances <= self.clearance
        self.costmap = self.inflated_obstacles | (self.grid.grid > 0 if self.allow_unknown else self.grid.grid != 0)

        # penalize safe cells according to their obstacle proximity
        extra_distance = np.maximum(distances - self.clearance, 0.0)

        self.obstacle_cost = self.obstacle_weight * np.exp(-extra_distance / self.cost_decay_distance)

        # impassable cells are handled by the collision map
        self.obstacle_cost[self.costmap] = np.inf


    def refresh_clearance(self):
        """Update distance-to-obstacle values after costmap changes."""
        from scipy.ndimage import distance_transform_edt

        # unknown cells do not reduce physical clearance when unknown inflation is disabled
        blocked = self.costmap if self.inflate_unknown else self.inflated_obstacles
        self.clearance_map = distance_transform_edt(~blocked) * self.grid.resolution

    def is_collision(self, x, y):
        """Check whether a world position is unsafe."""
        row, col = self.grid.world_to_grid(x, y)

        if not (0 <= row < self.grid.height
                and 0 <= col < self.grid.width):
            return True

        return bool(self.costmap[row, col])

    def clearance_at(self, x, y):
        """Return clearance from the inflated obstacle map."""
        row, col = self.grid.world_to_grid(x, y)

        if not (0 <= row < self.grid.height
                and 0 <= col < self.grid.width):
            return 0.0

        return float(self.clearance_map[row, col])

    def is_path_blocked(self, path):
        """
        Check whether a world-coordinate path crosses unsafe space.

        Sample each segment at half the occupancy grid resolution.
        """
        if not path:
            return True

        spacing = self.grid.resolution / 2

        if len(path) == 1:
            return self.is_collision(*path[0][:2])

        for i in range(len(path) - 1):
            x0, y0 = path[i][:2]
            x1, y1 = path[i + 1][:2]

            length = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, math.ceil(length / spacing))

            for j in range(steps + 1):
                t = j / steps
                x = x0 + t * (x1 - x0)
                y = y0 + t * (y1 - y0)

                if self.is_collision(x, y):
                    return True

        return False

    def heuristic(self, cell, goal):
        """
        Estimate the remaining distance to the goal.
        """
        return np.hypot(cell[0] - goal[0], cell[1] - goal[1])

    def neighbors(self, cell):
        """
        Find safe neighboring cells and their movement costs.
        Include obstacle proximity penalties and diagonal movements.
        """
        row, col = cell

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue

                nr, nc = row + dr, col + dc

                # reject cells outside the map or inside safety zones
                if not self.grid.in_bounds(nr, nc):
                    continue
                if self.costmap[nr, nc]:
                    continue

                # prevent diagonal movement through obstacle corners
                if dr != 0 and dc != 0:
                    if self.costmap[row + dr, col]:
                        continue
                    if self.costmap[row, col + dc]:
                        continue

                # calculate movement distance in grid cells
                distance = np.hypot(dr, dc)

                # increase cost when traveling close to obstacles
                proximity_penalty = (self.obstacle_cost[row, col] + self.obstacle_cost[nr, nc]) / 2

                unknown_penalty = self.unknown_weight * (int(self.grid.grid[row, col] < 0) + int(self.grid.grid[nr, nc] < 0)) / 2 if self.allow_unknown else 0.0
                cost = distance * (1.0 + proximity_penalty + unknown_penalty)

                yield (nr, nc), cost

    def plan(self, start, goal):
        """
        Find a collision-free path using A* with obstacle proximity costs.
        Return a list of grid cells or an empty list if no path exists.
        """
        # refresh the costmap using the latest occupancy grid
        self.update_costmap()

        # verify the start and goal have sufficient clearance
        for row, col in (start, goal):
            if not self.grid.in_bounds(row, col):
                return []
            if self.costmap[row, col]:
                return []

        # prioritize candidates by total estimated path cost
        frontier = [(self.heuristic(start, goal), 0.0, start)]
        came_from = {}
        g_score = {start: 0.0}

        while frontier:
            _, current_cost, current = heapq.heappop(frontier)

            # skip outdated priority queue entries
            if current_cost > g_score[current]:
                continue

            if current == goal:
                # reconstruct the path from goal to start
                path = [current]

                while current in came_from:
                    current = came_from[current]
                    path.append(current)

                return path[::-1]

            for neighbor, cost in self.neighbors(current):
                new_cost = g_score[current] + cost

                if new_cost < g_score.get(neighbor, np.inf):
                    came_from[neighbor] = current
                    g_score[neighbor] = new_cost

                    priority = new_cost + self.heuristic(neighbor, goal)

                    heapq.heappush(frontier, (priority, new_cost, neighbor))

        return []
