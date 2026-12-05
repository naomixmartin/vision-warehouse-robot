import math
import matplotlib.pyplot as plt
import numpy as np
from robotics.occupancy_grid import OccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit
from robotics.navigation import NavigationCoordinator


DT = 0.1
MAX_STEPS = 3000


def move_robot(pose, v, omega):
    """Integrate differential-drive motion."""
    x, y, yaw = pose

    if abs(omega) < 1e-9:
        x += v * math.cos(yaw) * DT
        y += v * math.sin(yaw) * DT
    else:
        next_yaw = yaw + omega * DT
        x += v / omega * (math.sin(next_yaw) - math.sin(yaw))
        y -= v / omega * (math.cos(next_yaw) - math.cos(yaw))

    yaw = math.atan2(math.sin(yaw + omega * DT), math.cos(yaw + omega * DT))
    return x, y, yaw


def add_obstacle(grid, xmin, xmax, ymin, ymax):
    """Insert an occupied rectangle using world coordinates."""
    r0, c0 = grid.world_to_grid(xmin, ymin)
    r1, c1 = grid.world_to_grid(xmax, ymax)

    rows = sorted((r0, r1))
    cols = sorted((c0, c1))

    grid.grid[rows[0]:rows[1] + 1, cols[0]:cols[1] + 1] = 1


# create a known warehouse
grid = OccupancyGrid(width=200, height=200, resolution=0.05)
grid.grid[:] = 0

# shelves away from the center aisle
add_obstacle(grid, -3.0, -2.0, 1.5, 3.5)
add_obstacle(grid, 2.0, 3.0, -3.5, -1.5)

planner = PathPlanner(grid)
controller = RegulatedPurePursuit()
navigation = NavigationCoordinator(grid, planner, controller)

start = (-3.5, 0.0, 0.0)
goal = (3.5, 0.0)

assert navigation.start(start, goal), "Initial A* planning failed."

initial_path = np.asarray(controller.path)
pose = start
trajectory = [pose]
replanned_path = None
obstacle_added = False
collisions = 0
steps_taken = 0

for step in range(MAX_STEPS):
    # introduce an obstacle after the robot starts moving
    if not obstacle_added and pose[0] > -2.5:
        add_obstacle(grid, -0.4, 0.4, -0.4, 0.4)
        navigation.update_map()
        obstacle_added = True
        print(f"New obstacle detected at t={step * DT:.1f} s")

    previous_replans = navigation.replans

    v, omega = navigation.compute_command(pose)

    if navigation.replans > previous_replans:
        replanned_path = np.asarray(controller.path).copy()
        print(f"A* replanned at t={step * DT:.1f} s")

    if navigation.status == "goal_reached":
        break

    if navigation.status in ("blocked", "no_path"):
        print(f"Navigation stopped: {navigation.status}")
        break

    next_pose = move_robot(pose, v, omega)

    if planner.is_collision(next_pose[0], next_pose[1]):
        collisions += 1
        print("Collision detected!")
        break

    pose = next_pose
    trajectory.append(pose)
    steps_taken += 1

trajectory = np.asarray(trajectory)

goal_distance = math.hypot(pose[0] - goal[0], pose[1] - goal[1])

success = (obstacle_added and navigation.replans >= 1 and navigation.status == "goal_reached" and collisions == 0)

print("\nReplanning results")
print(f"Status: {navigation.status}")
print(f"Goal reached: {navigation.status == 'goal_reached'}")
print(f"Replans: {navigation.replans}")
print(f"Collisions: {collisions}")
print(f"Final goal distance: {goal_distance:.3f} m")
print(f"Simulation time: {steps_taken * DT:.1f} s")
print(f"Test passed: {success}")


# visualize the initial route and the replanned route
x0, y0 = grid.grid_to_world(0, 0)
x1, y1 = grid.grid_to_world(grid.height - 1, grid.width - 1)
half = grid.resolution / 2

plt.figure(figsize=(9, 9))
plt.imshow(
    planner.costmap,
    origin="lower",
    extent=[x0 - half, x1 + half, y0 - half, y1 + half],
    cmap="Greys",
    alpha=0.35,
    interpolation="nearest"
)

plt.plot(initial_path[:, 0], initial_path[:, 1], "b--", label="Original A* path")

if replanned_path is not None:
    plt.plot(replanned_path[:, 0], replanned_path[:, 1], "m--", label="Replanned A* path")

plt.plot(trajectory[:, 0], trajectory[:, 1], "g-", linewidth=2, label="Robot trajectory")

plt.scatter(*start[:2], c="blue", s=70, label="Start")
plt.scatter(*goal, c="red", s=70, label="Goal")

plt.title(f"Obstacle-triggered replanning — {navigation.status}")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.axis("equal")
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()

assert success, "Replanning test failed."
