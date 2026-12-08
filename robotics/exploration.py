from robotics.frontier_exploration import find_frontiers
from robotics.frontier_navigation import select_frontier_path
import math


class ExplorationCoordinator:
    """Manage exploration goals, navigation progress, recovery, and completion."""

    def __init__(self, grid, navigation, min_frontier_size=5, max_recovery_attempts=2, max_retry_rounds=2):
        self.grid = grid
        self.navigation = navigation
        self.min_frontier_size = min_frontier_size
        self.max_recovery_attempts = max_recovery_attempts
        self.max_retry_rounds = max_retry_rounds

        self.goal = None
        self.failed_goals = set()
        self.visited_goals = set()
        self.status = "idle"
        self.last_event = None

        self.recovery_attempts = 0
        self.total_recoveries = 0
        self.retry_rounds = 0

        self.failed_goal_radius = 0.5

    def select_goal(self, pose):
        """Select a reachable frontier and begin navigation."""
        robot_cell = self.grid.world_to_grid(pose[0], pose[1])

        if not self.grid.in_bounds(*robot_cell) or self.grid.grid[robot_cell] != 0:
            self.status = "waiting_for_map"
            return False

        excluded = self.excluded_goals()
        result = select_frontier_path(self.grid, self.navigation.planner, robot_cell, min_size=self.min_frontier_size, excluded_goals=excluded)

        if result is None:
            frontiers = find_frontiers(self.grid.grid, robot_cell, min_size=self.min_frontier_size, free_threshold=0, goal_clearance_cells=0)

            # retry previously failed goals before declaring exploration stalled
            if frontiers and self.failed_goals and self.retry_rounds < self.max_retry_rounds:
                self.retry_rounds += 1
                self.failed_goals.clear()
                self.status = "idle"
                self.last_event = f"Retrying failed frontiers: round {self.retry_rounds}/{self.max_retry_rounds}"
                return False

            print(f"No reachable goal found. Remaining frontier clusters: {len(frontiers)}", flush=True)

            self.status = "complete" if not frontiers else "stalled"
            self.goal = None
            return False

        goal_cell = result["goal"]
        goal_world = self.grid.grid_to_world(*goal_cell)
        print(f"Frontier selected: {goal_cell} | Cluster size: {result['frontier']['size']} cells | Path cost: {result['path_cost']:.2f}",
            flush=True)

        if not self.navigation.start(pose, goal_world):
            self.failed_goals.add(goal_cell)
            self.status = "idle"
            self.last_event = f"Unable to plan to frontier: {goal_cell}"
            return False

        self.goal = goal_cell
        self.status = "exploring"
        self.recovery_attempts = 0
        return True

    def abandon_goal(self, reason):
        """Abandon the current goal and prepare to select another."""
        self.last_event = f"Goal abandoned: {self.goal} | Reason: {reason}"

        if self.goal is not None:
            self.failed_goals.add(self.goal)
            print(f"Excluding frontier goals within {self.failed_goal_radius:.2f} m of {self.goal}", flush=True)

        self.goal = None
        self.recovery_attempts = 0
        self.navigation.status = "idle"
        self.status = "idle"

    def recover(self, pose, reason):
        """Attempt replanning before abandoning an obstructed or stalled goal."""
        if self.status != "exploring" or self.goal is None:
            return False

        if self.recovery_attempts >= self.max_recovery_attempts:
            self.abandon_goal(f"recovery_limit: {reason}")
            return False

        self.recovery_attempts += 1
        self.total_recoveries += 1

        # preserve the remaining route before replanning
        controller = self.navigation.controller
        old_path = controller.path[controller.progress_index:]

        self.navigation.update_map()
        self.navigation.replans += 1

        if not self.navigation.plan_route(pose):
            self.abandon_goal(f"replanning_failed: {reason}")
            return False

        new_path = controller.path

        # avoid repeatedly attempting the same obstructed route
        if self.paths_similar(old_path, new_path):
            print("Recovery generated a similar route.", flush=True)

            if self.recovery_attempts >= self.max_recovery_attempts:
                self.abandon_goal(f"repeated_route: {reason}")
                return False

        self.last_event = f"Recovery replan {self.recovery_attempts}/{self.max_recovery_attempts} | Goal: {self.goal} | Reason: {reason}"

        return True

    def step(self, pose, map_updated=False):
        """Advance autonomous exploration by one control iteration."""
        if self.status in ("complete", "stalled"):
            return 0.0, 0.0

        if map_updated and self.status == "exploring":
            self.navigation.update_map()

        if self.status in ("idle", "waiting_for_map"):
            self.select_goal(pose)
            return 0.0, 0.0

        command = self.navigation.compute_command(pose)

        if self.navigation.status == "goal_reached":
            self.last_event = f"Goal reached: {self.goal}"
            self.visited_goals.add(self.goal)
            self.goal = None
            self.recovery_attempts = 0
            self.status = "idle"
            return 0.0, 0.0

        if self.navigation.status in ("blocked", "no_path"):
            reason = self.navigation.last_block_reason if self.navigation.status == "blocked" else "no_path"
            self.abandon_goal(reason)
            return 0.0, 0.0

        return command

    def resume(self, retry_failed=False):
        """Resume exploration, optionally reconsidering previously failed goals."""
        if retry_failed:
            self.failed_goals.clear()
            self.retry_rounds = 0

        self.status = "idle"

    def excluded_goals(self):
        """Exclude visited goals and regions surrounding failed goals."""
        excluded = set(self.visited_goals)
        radius = math.ceil(self.failed_goal_radius / self.grid.resolution)

        for row, col in self.failed_goals:
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if math.hypot(dr, dc) * self.grid.resolution <= self.failed_goal_radius:
                        cell = (row + dr, col + dc)

                        if self.grid.in_bounds(*cell):
                            excluded.add(cell)

        return excluded

    def paths_similar(self, old_path, new_path, tolerance=0.10):
        """Check whether a new route closely follows the previous route."""
        if not old_path or not new_path:
            return False

        # compare the first meter of the remaining routes
        limit = max(2, math.ceil(1.0 / self.grid.resolution))
        old_segment = old_path[:limit]
        new_segment = new_path[:limit]

        for x, y in new_segment:
            distance = min(math.hypot(x - px, y - py) for px, py in old_segment)

            if distance > tolerance:
                return False

        return True