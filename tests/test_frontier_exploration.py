import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from robotics.frontier_exploration import find_frontiers


def main():
    # create an initially unknown occupancy grid
    grid = np.full((100, 100), -1, dtype=np.int8)

    # simulate areas already observed by the robot
    grid[20:80, 15:55] = 0
    grid[35:65, 55:85] = 0

    # add warehouse shelves and obstacles
    grid[30:55, 30:35] = 100
    grid[60:75, 40:45] = 100
    grid[45:55, 65:75] = 100

    robot_cell = (50, 25)

    # detect frontiers and candidate exploration goals
    frontiers = find_frontiers(grid, robot_cell, min_size=5, goal_clearance_cells=2)

    assert frontiers
    assert all(math.isclose(f["distance"], math.dist(f["goal"], robot_cell)) for f in frontiers)
    assert all(grid[f["goal"]] == 0 for f in frontiers)
    print(f"Detected {len(frontiers)} frontier clusters")
    for i, frontier in enumerate(frontiers):
        print(f"Frontier {i + 1}: size={frontier['size']}, goal={frontier['goal']}, distance={frontier['distance']:.2f} cells")

    # convert occupancy values for visualization
    display = np.zeros_like(grid, dtype=np.uint8)
    display[grid == -1] = 0
    display[grid == 0] = 1
    display[grid == 100] = 2

    cmap = ListedColormap(["lightgray", "white", "black"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(display, cmap=cmap, norm=norm, origin="upper")

    # draw each frontier cluster and its selected goal
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(frontiers), 1)))

    for i, frontier in enumerate(frontiers):
        cells = np.array(frontier["cells"])
        ax.scatter(cells[:, 1], cells[:, 0], s=12, color=colors[i % len(colors)], label=f"Frontier {i + 1}")
        gr, gc = frontier["goal"]
        ax.scatter(gc, gr, s=150, marker="*", color=colors[i % len(colors)], edgecolors="black", zorder=5)

    # draw robot position
    ax.scatter(robot_cell[1], robot_cell[0], s=150, marker="o", color="blue", edgecolors="black", label="Robot", zorder=6)

    ax.set_title("Frontier Detection and Exploration Goals")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.legend(loc="upper right")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
