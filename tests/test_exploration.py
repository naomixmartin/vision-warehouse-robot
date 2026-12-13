from unittest.mock import patch
from robotics.occupancy_grid import OccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.navigation import NavigationCoordinator
from robotics.exploration import ExplorationCoordinator


class FakeController:
    """Simulate RPP movement and goal completion without ROS 2."""

    def __init__(self):
        self.path = []
        self.status = "idle"
        self.reached = False
        self.progress_index = 0

    def set_path(self, path):
        self.path = path
        self.status = "navigating"

    def closest_point(self, pose):
        return 0, 0.0

    def compute_command(self, pose, is_collision, clearance_at):
        if self.reached:
            self.status = "goal_reached"
            return 0.0, 0.0
        return 0.1, 0.0


def main():
    # create a partially explored warehouse
    grid = OccupancyGrid(width=100, height=100, resolution=0.05)
    grid.grid[20:80, 20:80] = 0

    planner = PathPlanner(grid)
    controller = FakeController()
    navigation = NavigationCoordinator(grid, planner, controller)
    exploration = ExplorationCoordinator(grid, navigation, max_recovery_attempts=0, max_retry_rounds=0)

    pose = (*grid.grid_to_world(50, 50), 0.0)
    first_goal = (65, 65)
    second_goal = (35, 65)

    # simulate frontier selection while using real A* navigation
    first = {"goal": first_goal, "frontier": {"size": 20}, "path_cost": 1.0}
    second = {"goal": second_goal, "frontier": {"size": 20}, "path_cost": 1.0}

    with patch("robotics.exploration.select_frontier_path", side_effect=[first, second, None]) as select:

        # select and navigate toward the first frontier
        assert exploration.step(pose) == (0.0, 0.0)
        assert exploration.status == "exploring"
        assert exploration.goal == grid.grid_to_world(*first_goal)
        assert navigation.status == "navigating"
        assert len(controller.path) >= 2
        print("First frontier selection and A* planning: passed")

        # keep the same goal while navigating
        assert exploration.step(pose) == (0.1, 0.0)
        assert exploration.goal == grid.grid_to_world(*first_goal)
        print("Goal persistence: passed")

        # simulate reaching the first goal
        controller.reached = True
        assert exploration.step(pose) == (0.0, 0.0)
        assert exploration.status == "idle"
        assert grid.grid_to_world(*first_goal) in exploration.visited_goals
        print("Goal completion: passed")

        # select another frontier after completing the first
        controller.reached = False
        exploration.step(pose)
        assert exploration.goal == grid.grid_to_world(*second_goal)
        assert navigation.status == "navigating"
        assert first_goal in select.call_args.kwargs["excluded_goals"]
        print("Second frontier selection: passed")

        # simulate a blocked route
        navigation.status = "blocked"
        exploration.step(pose)
        assert grid.grid_to_world(*second_goal) in exploration.failed_goals
        assert exploration.status == "idle"
        print("Blocked goal handling: passed")

        # verify failed and visited goals are excluded
        exploration.step(pose)
        assert exploration.status == "stalled"
        assert {first_goal, second_goal}.issubset(select.call_args.kwargs["excluded_goals"])
        print("Unreachable frontier handling: passed")

    # allow failed goals to be retried
    exploration.resume(retry_failed=True)
    assert not exploration.failed_goals
    assert exploration.status == "idle"
    print("Exploration recovery: passed")

    print("All exploration checks passed")


if __name__ == "__main__":
    main()
