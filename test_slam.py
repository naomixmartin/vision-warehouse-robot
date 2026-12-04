import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from robotics.slam import SLAM
from robotics.odometry import Odometry

# define stationary walls and shelves as line segments
# each segment contains (x1, y1, x2, y2)
obstacles = [
    (-4.5, -4.5, 4.5, -4.5),
    (4.5, -4.5, 4.5, 4.5),
    (4.5, 4.5, -4.5, 4.5),
    (-4.5, 4.5, -4.5, -4.5),
    (2.0, -1.0, 2.0, 1.0),
    (-1.5, 1.0, -1.5, 3.0),
    (0.5, -2.0, 3.0, -2.0),
]


def simulate_scan(pose, angles, range_min, range_max):
    """
    generate lidar distances by intersecting rays with stationary
    walls and shelves. obstacle locations are used only here.
    """
    x, y, yaw = pose
    directions = yaw + angles
    dx = np.cos(directions)
    dy = np.sin(directions)

    ranges = np.full(len(angles), np.inf)

    with np.errstate(divide="ignore", invalid="ignore"):
        for x1, y1, x2, y2 in obstacles:
            if x1 == x2:
                # intersect rays with a vertical obstacle
                distance = (x1 - x) / dx
                intersection = y + distance * dy
                valid = (
                    (distance >= range_min) &
                    (distance <= range_max) &
                    (intersection >= min(y1, y2)) &
                    (intersection <= max(y1, y2))
                )
            else:
                # intersect rays with a horizontal obstacle
                distance = (y1 - y) / dy
                intersection = x + distance * dx
                valid = (
                    (distance >= range_min) &
                    (distance <= range_max) &
                    (intersection >= min(x1, x2)) &
                    (intersection <= max(x1, x2))
                )

            ranges = np.minimum(ranges, np.where(valid, distance, np.inf))

    return ranges


def position_error(estimate, actual):
    # calculate euclidean position error in meters
    return np.hypot(estimate[0] - actual[0], estimate[1] - actual[1])


# initialize the slam system and simulated ground-truth robot
slam = SLAM(width=200, height=200, resolution=0.05)
true_robot = Odometry()

# configure the simulated lidar
num_beams = 180
angle_min = -np.pi
angle_increment = 2 * np.pi / num_beams
angles = angle_min + np.arange(num_beams) * angle_increment
range_min, range_max = 0.164, 4.0

true_path = []
odom_path = []
slam_path = []
odom_errors = []
slam_errors = []
processing_times = []

# use a fixed seed for reproducible sensor noise
rng = np.random.default_rng(42)

# simulate a complete circular trajectory over 42 movement steps
num_steps = 42
angular_speed = 0.3
dt_movement = 2 * np.pi / (num_steps * angular_speed)

for step in range(num_steps + 1):
    # start with one stationary scan to initialize the map
    dt = 0.0 if step == 0 else dt_movement

    # follow a circular path with radius 0.8 meters
    true_v = 0.24 if step > 0 else 0.0
    true_w = angular_speed if step > 0 else 0.0

    # update the robot's actual position
    true_robot.update(true_v, true_w, dt)
    actual_pose = true_robot.get_pose()

    # generate measurements from fixed obstacles
    ranges = simulate_scan(actual_pose, angles, range_min, range_max)

    # simulate systematic bias and random wheel odometry noise
    measured_v = true_v * 1.08 + rng.normal(0, 0.02)
    measured_w = true_w + 0.015 + rng.normal(0, 0.01)

    # run the complete slam pipeline and measure its runtime
    start = time.perf_counter()

    estimated_pose = slam.update(ranges, angle_min, angle_increment, range_min, range_max, measured_v, measured_w, dt)
    processing_times.append(time.perf_counter() - start)

    # record the actual, raw odometry, and corrected positions
    raw_pose = slam.odom.get_pose()
    true_path.append(actual_pose)
    odom_path.append(raw_pose)
    slam_path.append(estimated_pose)

    odom_errors.append(position_error(raw_pose, actual_pose))
    slam_errors.append(position_error(estimated_pose, actual_pose))

    print(
        f"scan {step}: "
        f"odometry error = {odom_errors[-1]:.3f} m, "
        f"slam error = {slam_errors[-1]:.3f} m, "
        f"time = {processing_times[-1]:.3f} s"
    )

# compare final estimates against the actual starting location
print("\nfinal position errors:")
print(f"raw odometry: {odom_errors[-1]:.3f} m")
print(f"slam: {slam_errors[-1]:.3f} m")

# measure how far the slam trajectory drifted from its starting point
start_pose = true_path[0]
end_pose = slam_path[-1]

loop_error = np.hypot(end_pose[0] - start_pose[0], end_pose[1] - start_pose[1])

print(f"loop return error: {loop_error:.3f} m")

# summarize localization accuracy and processing performance
print(f"\nmean odometry error: {np.mean(odom_errors):.3f} m")
print(f"mean slam error: {np.mean(slam_errors):.3f} m")
print(f"mean processing time: {np.mean(processing_times):.3f} s")

assert np.count_nonzero(slam.grid.grid == 1) > 0

# visualize the estimated map and robot trajectories
cmap = ListedColormap(["lightgray", "white", "black"])
norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

plt.imshow(slam.grid.grid, origin="lower", cmap=cmap, norm=norm, extent=[-5, 5, -5, 5])

# overlay stationary obstacles for visual comparison
for i, (x1, y1, x2, y2) in enumerate(obstacles):
    plt.plot([x1, x2], [y1, y2], color="red", linestyle=":", linewidth=1, label="actual obstacles" if i == 0 else None)

true_path = np.array(true_path)
odom_path = np.array(odom_path)
slam_path = np.array(slam_path)

plt.plot(true_path[:, 0], true_path[:, 1], "g-", label="actual path", linewidth=2)
plt.plot(odom_path[:, 0], odom_path[:, 1], "b--", label="raw odometry")
plt.plot(slam_path[:, 0], slam_path[:, 1], "m-", label="slam estimate")

plt.xlabel("x (meters)")
plt.ylabel("y (meters)")
plt.title("online slam integration test")
plt.axis("equal")
plt.legend()
plt.show()
