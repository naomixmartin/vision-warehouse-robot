class NavigationCoordinator:
    """
    Coordinate path planning, path following, and replanning.
    """

    def __init__(self, grid, planner, controller):
        self.grid = grid
        self.planner = planner
        self.controller = controller

        self.goal = None
        self.status = "idle"
        self.replans = 0

    def update_map(self):
        """Refresh the planning map after obstacle updates."""
        self.planner.update_costmap()
        self.planner.refresh_clearance()

    def plan_route(self, pose):
        """Generate a new A* route from the robot to the goal."""
        start_cell = self.grid.world_to_grid(pose[0], pose[1])
        goal_cell = self.grid.world_to_grid(*self.goal)

        if self.planner.is_collision(pose[0], pose[1]):
            self.status = "blocked"
            self.last_block_reason = "robot_inside_inflated_obstacle"
            return False

        path_cells = self.planner.plan(start_cell, goal_cell)

        if not path_cells or len(path_cells) < 2:
            self.status = "no_path"
            return False

        path = [self.grid.grid_to_world(row, col) for row, col in path_cells]

        self.controller.set_path(path)
        self.status = "navigating"
        return True

    def start(self, pose, goal):
        """Set a navigation goal and calculate the initial path."""
        self.goal = tuple(goal)
        self.replans = 0
        self.update_map()
        return self.plan_route(pose)

    def route_blocked(self, pose):
        """Check the remaining planned route for obstacles."""
        path = self.controller.path

        if not path:
            return True

        index, t = self.controller.closest_point(pose)

        ax, ay = path[index]
        bx, by = path[index + 1]

        current = (ax + t * (bx - ax), ay + t * (by - ay))

        remaining_path = [current] + path[index + 1:]

        return self.planner.is_path_blocked(remaining_path)

    def compute_command(self, pose):
        """Replan if necessary, then request velocity commands."""
        if self.status != "navigating":
            return 0.0, 0.0

        if self.planner.is_collision(pose[0], pose[1]):
            self.status = "blocked"
            self.last_block_reason = "robot_inside_inflated_obstacle"
            return 0.0, 0.0

        if self.route_blocked(pose):
            self.replans += 1
            print(f"Path blocked. Replanning to {self.goal}...", flush=True)

            if not self.plan_route(pose):
                print(f"Replanning failed: {self.status}", flush=True)
                return 0.0, 0.0

            print("Replanning successful.", flush=True)

        v, omega = self.controller.compute_command(pose, self.planner.is_collision, self.planner.clearance_at)

        if self.controller.status == "goal_reached":
            self.status = "goal_reached"


        elif self.controller.status == "collision_blocked":
            self.status = "blocked"
            self.last_block_reason = "path_following_collision"
            return 0.0, 0.0

        return v, omega
