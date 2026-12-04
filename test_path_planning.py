import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from robotics.occupancy_grid import OccupancyGrid
from robotics.path_planning import PathPlanner


# create a 10 m x 10 m occupancy grid
grid = OccupancyGrid(width=200, height=200, resolution=0.05)

# mark the test environment as explored free space
grid.grid[:] = 0

# add warehouse shelves with alternating openings
grid.grid[30:140, 45:55] = 1
grid.grid[60:170, 85:95] = 1
grid.grid[30:140, 125:135] = 1
grid.grid[60:170, 165:175] = 1

# add smaller obstacles in the warehouse aisles
grid.grid[25:40, 105:115] = 1
grid.grid[155:170, 110:125] = 1

# initialize the A* planner with configurable robot dimensions
planner = PathPlanner(
    grid,
    robot_width=0.339,
    robot_length=0.342,
    safety_margin=0.05,
    # obstacle_weight=0.0,
    # cost_decay_distance=0.5
)

# select start and goal positions on opposite sides of the shelves
start = grid.world_to_grid(-4.0, -3.5)
goal = grid.world_to_grid(4.0, 3.5)

# compute the shortest collision-free path
path = planner.plan(start, goal)

print(f"path found: {bool(path)}")
print(f"number of cells in path: {len(path)}")

if path:
    # convert grid coordinates to world coordinates
    world_path = np.array([grid.grid_to_world(row, col) for row, col in path])

    # calculate the total path length in meters
    path_length = np.sum(np.linalg.norm(np.diff(world_path, axis=0), axis=1))
    print(f"path length: {path_length:.2f} m")

# prepare a visualization of the inflated costmap
display = np.zeros(grid.grid.shape, dtype=int)
display[planner.costmap] = 1
display[grid.grid == 1] = 2

cmap = ListedColormap(["white", "lightgray", "black"])

plt.figure(figsize=(9, 9))
plt.imshow(display, origin="lower", cmap=cmap, vmin=0, vmax=2, extent=[-5, 5, -5, 5])

# plot the planned route
if path:
    plt.plot(world_path[:, 0], world_path[:, 1], color="blue", linewidth=2, label="a* path")

# mark the start and goal positions
plt.scatter(-4.0, -3.5, color="green", s=70, label="start")
plt.scatter(4.0, 3.5, color="red", s=70, label="goal")

plt.xlabel("x (meters)")
plt.ylabel("y (meters)")
plt.title("a* path planning in a warehouse")
plt.axis("equal")
plt.legend()
plt.tight_layout()
plt.show()
