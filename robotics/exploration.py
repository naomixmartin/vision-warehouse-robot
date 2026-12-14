from robotics.frontier_exploration import find_frontiers
from robotics.frontier_navigation import select_frontier_path
import math
import numpy as np


class ExplorationCoordinator:
    """Manage exploration goals, navigation progress, recovery, and completion."""

    def __init__(self, grid, navigation, min_frontier_size=5, max_recovery_attempts=2, max_retry_rounds=2, coarse_to_fine=False):
        self.coarse_to_fine = coarse_to_fine
        self.stage = "coarse" if coarse_to_fine else "single"
        self.fine_records = {}
        self.goal_outcomes = []
        self.pending_visit = None
        self.goal_observation = None
        self.stage_goals = {"coarse": 0, "fine": 0, "single": 0}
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
        self.visited_goal_radius = 0.35

    def local_observation(self, goal):
        """Sample a fixed world-coordinate neighborhood independently of map expansion."""
        offsets = np.arange(-15, 16)*0.1
        xx, yy = np.meshgrid(offsets, offsets)
        mask = xx**2+yy**2 <= 1.5**2+1e-9
        x, y = goal[0]+xx[mask], goal[1]+yy[mask]
        origin = getattr(self.grid, 'origin', (-self.grid.width*self.grid.resolution/2, -self.grid.height*self.grid.resolution/2, 0.0))
        dx, dy = x-origin[0], y-origin[1]
        c, sn = math.cos(origin[2]), math.sin(origin[2])
        rows = np.floor((-sn*dx+c*dy)/self.grid.resolution).astype(int)
        cols = np.floor((c*dx+sn*dy)/self.grid.resolution).astype(int)
        valid = (rows >= 0) & (rows < self.grid.height) & (cols >= 0) & (cols < self.grid.width)
        values = np.full(len(rows), -1, dtype=np.int8)
        values[valid] = self.grid.grid[rows[valid], cols[valid]]
        return values

    def begin_fine(self):
        """Reconsider coarse exclusions with finer spatial sampling and unchanged safety."""
        self.stage = "fine"
        self.retry_rounds = 0
        self.status = "idle"
        self.last_event = "Transition: coarse -> fine exploration"

    def assess_visit(self):
        """Measure local discovery after the caller supplies a fresh map following arrival."""
        if self.pending_visit is None:
            return
        goal, before = self.pending_visit
        after = self.local_observation(goal)
        gained = int(np.count_nonzero((before == -1) & (after != -1)))
        self.fine_records[goal] = after
        self.goal_outcomes.append((goal[0], goal[1], "reached", gained, gained*0.01))
        self.pending_visit = None

    def record_fine_failure(self, goal):
        if self.stage == "fine":
            self.fine_records[goal] = self.local_observation(goal)
            self.goal_outcomes.append((goal[0], goal[1], "failed", 0, 0.0))

    def select_goal(self, pose):
        """Select a reachable frontier and begin navigation."""
        robot_cell = self.grid.world_to_grid(pose[0], pose[1])

        if not self.grid.in_bounds(*robot_cell) or self.grid.grid[robot_cell] > 0 or (self.grid.grid[robot_cell] < 0 and not getattr(self.navigation.planner, "allow_unknown", False)):
            self.status = "waiting_for_map"
            return False

        self.assess_visit()
        fine = self.stage == "fine"
        min_size = 1 if fine else self.min_frontier_size
        excluded = self.excluded_goals()
        result = select_frontier_path(self.grid, self.navigation.planner, robot_cell, min_size=min_size, excluded_goals=excluded, max_candidates=None if fine else 12, min_goal_distance=0.10 if fine else 0.35)

        if result is None:
            frontiers = find_frontiers(self.grid.grid, robot_cell, min_size=min_size, free_threshold=0, goal_clearance_cells=0)

            # retry previously failed goals before declaring exploration stalled
            if not fine and frontiers and self.failed_goals and self.retry_rounds < self.max_retry_rounds:
                self.retry_rounds += 1
                self.failed_goals.clear()
                self.status = "idle"
                self.last_event = f"Retrying failed frontiers: round {self.retry_rounds}/{self.max_retry_rounds}"
                return False

            if self.stage == "coarse":
                self.begin_fine()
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
            self.failed_goals.add(tuple(goal_world))
            self.record_fine_failure(tuple(goal_world))
            self.status = "idle"
            self.last_event = f"Unable to plan to frontier: {goal_cell}"
            return False

        self.goal = tuple(goal_world)
        if fine:
            self.goal_observation = self.local_observation(self.goal)
        self.status = "exploring"
        self.recovery_attempts = 0
        return True

    def abandon_goal(self, reason):
        """Abandon the current goal and prepare to select another."""
        self.last_event = f"Goal abandoned: {self.goal} | Reason: {reason}"

        if self.goal is not None:
            self.failed_goals.add(self.goal)
            self.record_fine_failure(self.goal)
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

        if map_updated:
            self.navigation.update_map()

        if self.status in ("idle", "waiting_for_map"):
            self.select_goal(pose)
            return 0.0, 0.0

        command = self.navigation.compute_command(pose)

        if self.navigation.status == "goal_reached":
            self.last_event = f"Goal reached: {self.goal}"
            self.visited_goals.add(self.goal)
            self.stage_goals[self.stage] += 1
            if self.stage == "fine":
                self.pending_visit = (self.goal, self.goal_observation)
            self.goal = None
            self.recovery_attempts = 0
            self.status = "idle"
            return 0.0, 0.0

        if self.navigation.status in ("blocked", "no_path"):
            reason = getattr(self.navigation, "last_block_reason", "blocked") if self.navigation.status == "blocked" else "no_path"
            self.recover(pose, reason)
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
        excluded = set()
        if self.stage == "fine":
            # unlock only after a meaningful local change, not merely another map publication
            for goal, previous in list(self.fine_records.items()):
                if np.count_nonzero(self.local_observation(goal) != previous) >= 5:
                    del self.fine_records[goal]
            regions = ((self.fine_records, 0.10),)
        else:
            regions = ((self.visited_goals, self.visited_goal_radius), (self.failed_goals, self.failed_goal_radius))
        for goals, distance in regions:
            radius = math.ceil(distance / self.grid.resolution) + 1
            for goal in goals:
                row, col = self.grid.world_to_grid(*goal)
                for r in range(max(0, row-radius), min(self.grid.height, row+radius+1)):
                    for c in range(max(0, col-radius), min(self.grid.width, col+radius+1)):
                        if math.dist(goal, self.grid.grid_to_world(r, c)) <= distance:
                            excluded.add((r, c))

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