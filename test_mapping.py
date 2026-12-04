import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from robotics.occupancy_grid import OccupancyGrid

# create a 10 m x 10 m occupancy grid at 5 cm resolution
grid = OccupancyGrid(width=200, height=200, resolution=0.05)

# simulate a 360-degree lidar scan with 360 beams
ranges = np.full(360, np.inf)
angle_min = -np.pi
angle_increment = 2 * np.pi / 360
angles = angle_min + np.arange(360) * angle_increment

# simulate obstacles at three different directions and distances
ranges[np.abs(angles) < np.deg2rad(5)] = 2.0
ranges[np.abs(angles - np.pi / 2) < np.deg2rad(5)] = 1.5
ranges[np.abs(angles + np.pi / 2) < np.deg2rad(5)] = 2.5

# update the map assuming the robot starts at the origin
grid.update_from_scan(
    ranges=ranges,
    angle_min=angle_min,
    angle_increment=angle_increment,
    range_min=0.164,
    range_max=4.0,
    robot_pose=(0.0, 0.0, 0.0)
)

# visualize unknown, free, and occupied cells
cmap = ListedColormap(["lightgray", "white", "black"])
norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)
plt.imshow(
    grid.grid,
    origin="lower",
    cmap=cmap,
    norm=norm,
    extent=[-5, 5, -5, 5]
)
plt.scatter(0, 0, color="red", marker="x", label="robot")
plt.xlabel("x (meters)")
plt.ylabel("y (meters)")
plt.title("occupancy grid after one lidar scan")
plt.legend()
plt.show()
