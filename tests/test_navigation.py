import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
from robotics.occupancy_grid import OccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit


DT = 0.1
MAX_STEPS = 6000


def make_warehouse(obstacles):
    """Create a known warehouse and its inflated costmap."""
    grid = OccupancyGrid(width=200, height=200, resolution=0.05)
    grid.grid[:] = 0

    # each obstacle is (row_start, row_end, col_start, col_end)
    for r0, r1, c0, c1 in obstacles:
        grid.grid[r0:r1, c0:c1] = 1

    planner = PathPlanner(grid)
    planner.update_costmap()

    clearance_map = distance_transform_edt(~planner.costmap) * grid.resolution

    def is_collision(x, y):
        """Check collision against the inflated costmap."""
        row, col = grid.world_to_grid(x, y)

        if not (0 <= row < grid.height and 0 <= col < grid.width):
            return True

        return bool(planner.costmap[row, col])

    def clearance_at(x, y):
        """Return clearance from inflated obstacles."""
        row, col = grid.world_to_grid(x, y)

        if not (0 <= row < grid.height and 0 <= col < grid.width):
            return 0.0

        return float(clearance_map[row, col])

    return grid, planner, is_collision, clearance_at


def distance_to_path(point, path):
    """Calculate distance to the nearest path segment."""
    vertices = np.asarray(path)
    starts = vertices[:-1]
    vectors = vertices[1:] - starts
    point = np.asarray(point)

    length_sq = np.sum(vectors**2, axis=1)
    valid = length_sq > 1e-12

    t = np.zeros(len(vectors))
    t[valid] = np.clip(
        np.sum((point - starts[valid]) * vectors[valid], axis=1)
        / length_sq[valid],
        0.0,
        1.0
    )

    closest = starts + t[:, None] * vectors
    return float(np.min(np.linalg.norm(closest - point, axis=1)))


def move_robot(pose, v, omega, dt):
    """Integrate differential-drive motion for one time step."""
    x, y, yaw = pose

    if abs(omega) < 1e-9:
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
    else:
        next_yaw = yaw + omega * dt
        x += (v / omega) * (math.sin(next_yaw) - math.sin(yaw))
        y -= (v / omega) * (math.cos(next_yaw) - math.cos(yaw))

    yaw = math.atan2(math.sin(yaw + omega * dt), math.cos(yaw + omega * dt))

    return x, y, yaw


def run_navigation(name, obstacles, start_cell, goal_cell):
    """Plan a route, simulate RPP, and evaluate navigation."""
    grid, planner, is_collision, clearance_at = make_warehouse(obstacles)

    path_cells = planner.plan(start_cell, goal_cell)
    if not path_cells or len(path_cells) < 2:
        print(f"\n{name}: A* could not find a path.")
        return False

    path = [grid.grid_to_world(r, c) for r, c in path_cells]

    controller = RegulatedPurePursuit()
    controller.set_path(path)

    x0, y0 = path[0]
    x1, y1 = path[1]
    yaw = math.atan2(y1 - y0, x1 - x0)

    pose = (x0, y0, yaw)
    trajectory = [pose]
    tracking_errors = []
    clearances = []
    speeds = []
    rotations = 0
    collisions = 0
    termination = "time_limit"

    for step in range(MAX_STEPS):
        v, omega = controller.compute_command(pose, is_collision, clearance_at)

        if controller.status == "goal_reached":
            termination = "goal_reached"
            break

        if controller.status == "collision_blocked":
            termination = "collision_blocked"
            break

        if controller.status == "rotating":
            rotations += 1

        next_pose = move_robot(pose, v, omega, DT)

        # independently reject a colliding simulated step
        if is_collision(next_pose[0], next_pose[1]):
            collisions += 1
            termination = "collision"
            break

        pose = next_pose
        trajectory.append(pose)

        speeds.append(v)
        tracking_errors.append(distance_to_path(pose[:2], path))
        clearances.append(clearance_at(pose[0], pose[1]))

    goal_distance = math.hypot(pose[0] - path[-1][0], pose[1] - path[-1][1])

    reached_goal = (termination == "goal_reached" and goal_distance <= controller.goal_tolerance)
    success = reached_goal and collisions == 0

    print(f"\n{name}")
    print(f"Status: {termination}")
    print(f"Reached goal: {reached_goal}")
    print(f"Final goal distance: {goal_distance:.3f} m")
    print(f"Simulation time: {len(speeds) * DT:.1f} s")
    print(f"Collisions: {collisions}")
    print(f"Rotation steps: {rotations}")

    if tracking_errors:
        print(f"Mean tracking error: {np.mean(tracking_errors):.3f} m")
        print(f"Max tracking error: {np.max(tracking_errors):.3f} m")
        print(f"Min inflated clearance: {np.min(clearances):.3f} m")

    # plot costmap, planned path, and robot trajectory
    path_array = np.asarray(path)
    trajectory = np.asarray(trajectory)

    x_min, y_min = grid.grid_to_world(0, 0)
    x_max, y_max = grid.grid_to_world(grid.height - 1, grid.width - 1)
    half = grid.resolution / 2

    plt.figure(figsize=(8, 8))
    plt.imshow(
        planner.costmap,
        origin="lower",
        extent=[x_min - half, x_max + half, y_min - half, y_max + half],
        cmap="Greys",
        alpha=0.35,
        interpolation="nearest"
    )
    plt.plot(path_array[:, 0], path_array[:, 1], "b--", linewidth=1.5, label="A* planned path")
    plt.plot(trajectory[:, 0], trajectory[:, 1], "g-", linewidth=2, label="RPP trajectory")

    plt.scatter(*path[0], c="blue", s=65, label="Start", zorder=5)
    plt.scatter(*path[-1], c="red", s=65, label="Goal", zorder=5)

    plt.title(f"{name} — {termination}")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.axis("equal")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return success


def test_blocked_route():
    """Test how RPP responds to an unexpected path obstruction."""
    controller = RegulatedPurePursuit()
    controller.set_path([(0, 0), (1, 0), (2, 0)])

    obstacle_x = 0.6
    obstacle_y = 0.0
    obstacle_radius = 0.23

    def is_collision(x, y):
        """Check collision with a circular inflated obstacle."""
        return math.hypot(x - obstacle_x, y - obstacle_y) <= obstacle_radius

    pose = (0.0, 0.0, 0.0)
    initial_v, _ = controller.compute_command(pose, is_collision)
    trajectory = [pose]
    termination = "time_limit"

    for _ in range(1500):
        v, omega = controller.compute_command(pose, is_collision)

        if controller.status == "collision_blocked":
            termination = "collision_blocked"
            break

        if controller.status == "goal_reached":
            termination = "goal_reached"
            break

        if abs(v) < 0.005 and abs(omega) < 0.005:
            termination = "nearly_stopped"
            break

        next_pose = move_robot(pose, v, omega, DT)

        if is_collision(next_pose[0], next_pose[1]):
            termination = "collision"
            break

        pose = next_pose
        trajectory.append(pose)

    trajectory = np.asarray(trajectory)

    center_distances = np.hypot(trajectory[:, 0] - obstacle_x, trajectory[:, 1] - obstacle_y)
    min_clearance = float(np.min(center_distances) - obstacle_radius)

    print("\nBlocked route")
    print(f"Initial commanded speed: {initial_v:.3f} m/s")
    print(f"Status: {termination}")
    print(f"Minimum obstacle clearance: {min_clearance:.3f} m")
    print(f"Final robot position: ({pose[0]:.3f}, {pose[1]:.3f})")

    plt.figure(figsize=(9, 4))
    plt.plot([0, 2], [0, 0], "b--", label="Planned path")
    plt.plot(trajectory[:, 0], trajectory[:, 1], "g-", linewidth=2, label="RPP trajectory")

    obstacle = plt.Circle((obstacle_x, obstacle_y), obstacle_radius, color="red", alpha=0.4, label="Inflated obstacle")
    plt.gca().add_patch(obstacle)

    plt.scatter(0, 0, c="blue", s=65, label="Start")
    plt.scatter(2, 0, c="orange", s=65, label="Goal")

    plt.title(f"Unexpected obstacle — {termination}")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.xlim(-0.2, 2.3)
    plt.ylim(-0.6, 0.6)
    plt.axis("equal")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.show()

    safe = (termination in ("collision_blocked", "nearly_stopped") and min_clearance > 0)
    print(f"Stopped safely: {safe}")
    return safe


if __name__ == "__main__":
    # scenario 1: narrow passage between long shelves
    narrow_success = run_navigation(
        "Narrow warehouse aisle",
        obstacles=[
            (40, 150, 66, 85),
            (40, 150, 111, 130)
        ],
        start_cell=(20, 98),
        goal_cell=(178, 158)
    )

    # scenario 2: alternating barriers require repeated turns
    turns_success = run_navigation(
        "Multiple warehouse turns",
        obstacles=[
            (45, 65, 15, 150),
            (95, 115, 50, 185),
            (145, 165, 15, 150)
        ],
        start_cell=(20, 25),
        goal_cell=(180, 175)
    )

    # scenario 3: unexpected obstacle blocks the current route
    blocked_success = test_blocked_route()

    print("\nOverall results")
    print(f"Narrow aisle: {'PASS' if narrow_success else 'FAIL'}")
    print(f"Multiple turns: {'PASS' if turns_success else 'FAIL'}")
    print(f"Blocked route: {'PASS' if blocked_success else 'FAIL'}")
