from robotics.frontier_exploration import find_frontiers
from robotics.frontier_navigation import select_frontier_path


class ExplorationCoordinator:
    """
    Manage exploration goals, navigation progress, and completion.

    Frontier selection chooses reachable destinations, while the existing
    NavigationCoordinator handles A* planning, RPP control, and replanning.
    """

    def __init__(self, grid, navigation, min_frontier_size=5):
        self.grid = grid
        self.navigation = navigation
        self.min_frontier_size = min_frontier_size
        self.goal = None
        self.failed_goals = set()
        self.visited_goals = set()
        self.status = "idle"
        self.last_event = None

    def select_goal(self, pose):
        """Select a reachable frontier and begin navigation."""
        robot_cell = self.grid.world_to_grid(pose[0], pose[1])

        if not self.grid.in_bounds(*robot_cell) or self.grid.grid[robot_cell] != 0:
            self.status = "waiting_for_map"
            return False

        excluded = self.failed_goals | self.visited_goals
        result = select_frontier_path(self.grid, self.navigation.planner, robot_cell, min_size=self.min_frontier_size, excluded_goals=excluded)

        if result is None:
            frontiers = find_frontiers(self.grid.grid, robot_cell, min_size=self.min_frontier_size, free_threshold=0, goal_clearance_cells=0)
            self.status = "complete" if not frontiers else "stalled"
            self.goal = None
            return False

        goal_cell = result["goal"]
        goal_world = self.grid.grid_to_world(*goal_cell)

        if not self.navigation.start(pose, goal_world):
            self.failed_goals.add(goal_cell)
            self.status = "idle"
            return False

        self.goal = goal_cell
        self.status = "exploring"
        return True

    def step(self, pose, map_updated=False):
        """
        Advance autonomous exploration by one control iteration.

        Args:
            pose: Current robot pose as (x, y, yaw).
            map_updated: Whether the occupancy map has changed.

        Returns:
            Linear and angular velocity commands.
        """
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
            self.status = "idle"
            return 0.0, 0.0

        if self.navigation.status in ("blocked", "no_path"):
            reason = self.navigation.last_block_reason if self.navigation.status == "blocked" else self.navigation.status
            self.last_event = f"Goal abandoned: {self.goal} | Reason: {reason}"
            self.failed_goals.add(self.goal)
            self.goal = None
            self.status = "idle"
            return 0.0, 0.0

        return command

    def resume(self, retry_failed=False):
        """Resume exploration, optionally reconsidering previously failed goals."""
        if retry_failed:
            self.failed_goals.clear()

        self.status = "idle"
