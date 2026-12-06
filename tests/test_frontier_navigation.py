import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from robotics.occupancy_grid import OccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.frontier_exploration import find_frontiers
from robotics.frontier_navigation import select_frontier_path


def main():
    # create a partially explored warehouse
    grid = OccupancyGrid(width=100, height=100, resolution=0.05)
    grid.grid[20:80, 15:55] = 0
    grid.grid[35:65, 55:85] = 0

    # add warehouse shelves
    grid.grid[30:55, 30:35] = 1
    grid.grid[60:75, 40:45] = 1
    grid.grid[45:55, 65:75] = 1

    robot_cell = (50, 42)
    planner = PathPlanner(grid)

    # find frontiers and select a reachable exploration goal
    frontiers = find_frontiers(grid.grid, robot_cell, free_threshold=0, goal_clearance_cells=0)
    result = select_frontier_path(grid, planner, robot_cell)

    print(f"Detected {len(frontiers)} frontier clusters")

    if result is None:
        print("No reachable frontier found")
        return

    path = np.asarray(result["path"])
    goal = result["goal"]

    # verify the selected path stays in known, collision-free space
    assert all(grid.grid[r, c] == 0 for r, c in path)
    assert all(not planner.costmap[r, c] for r, c in path)

    print(f"Selected goal: {goal}")
    print(f"Path length: {len(path)} cells")
    print(f"Path cost: {result['path_cost']:.2f}")
    print(f"Estimated path distance: {sum(np.hypot(*(b - a)) for a, b in zip(path[:-1], path[1:])) * grid.resolution:.2f} m")

    # visualize the occupancy grid and frontier clusters
    cmap = ListedColormap(["lightgray", "white", "black"])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(grid.grid, cmap=cmap, norm=norm, origin="upper")

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(frontiers), 1)))

    for i, frontier in enumerate(frontiers):
        cells = np.asarray(frontier["cells"])
        ax.scatter(cells[:, 1], cells[:, 0], s=10, color=colors[i % len(colors)], label=f"Frontier {i + 1}")

    # display the selected A* route
    ax.plot(path[:, 1], path[:, 0], "r-", linewidth=2, label="A* path")
    ax.scatter(robot_cell[1], robot_cell[0], s=130, color="blue", edgecolors="black", label="Robot", zorder=5)
    ax.scatter(goal[1], goal[0], s=180, marker="*", color="gold", edgecolors="black", label="Selected goal", zorder=6)

    ax.set_title("Frontier Exploration with A* Path Planning")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
