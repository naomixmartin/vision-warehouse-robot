from collections import deque
import math
import numpy as np


def find_frontiers(grid, robot_cell, min_size=5, free_threshold=0, goal_clearance_cells=2):
    """
    Detect frontier clusters and select representative exploration goals.

    Args:
        grid: 2D occupancy grid with -1 for unknown and 0–100 for occupancy.
        robot_cell: Robot position as (row, col).
        min_size: Minimum number of cells in a frontier cluster.
        free_threshold: Maximum occupancy value considered free.
        goal_clearance_cells: Required clearance around candidate goals.

    Returns:
        A list of frontier dictionaries sorted by exploration priority.
        Each dictionary contains cells, goal, size, and distance.
        Candidate goals must be validated using A* before navigation.
    """
    grid = np.asarray(grid)

    if grid.ndim != 2:
        raise ValueError("grid must be 2D")

    rows, cols = grid.shape
    rr, cc = robot_cell

    if not (0 <= rr < rows and 0 <= cc < cols):
        raise ValueError("robot position outside grid")
    if min_size < 1 or goal_clearance_cells < 0:
        raise ValueError("invalid frontier parameters")

    free = (grid >= 0) & (grid <= free_threshold)
    unknown = grid == -1

    # identify free cells adjacent to unknown space
    adjacent_unknown = np.zeros((rows, cols), dtype=bool)
    adjacent_unknown[1:, :] |= unknown[:-1, :]
    adjacent_unknown[:-1, :] |= unknown[1:, :]
    adjacent_unknown[:, 1:] |= unknown[:, :-1]
    adjacent_unknown[:, :-1] |= unknown[:, 1:]
    frontier_mask = free & adjacent_unknown

    # identify cells with sufficient clearance
    safe = free.copy()
    radius = goal_clearance_cells

    if radius:
        blocked = ~free

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                src_r0, src_r1 = max(0, -dr), min(rows, rows - dr)
                src_c0, src_c1 = max(0, -dc), min(cols, cols - dc)
                dst_r0, dst_r1 = max(0, dr), min(rows, rows + dr)
                dst_c0, dst_c1 = max(0, dc), min(cols, cols + dc)

                if src_r0 < src_r1 and src_c0 < src_c1:
                    safe[dst_r0:dst_r1, dst_c0:dst_c1] &= ~blocked[src_r0:src_r1, src_c0:src_c1]

        safe[:radius, :] = False
        safe[-radius:, :] = False
        safe[:, :radius] = False
        safe[:, -radius:] = False

    # group adjacent frontier cells into connected clusters
    visited = np.zeros((rows, cols), dtype=bool)
    frontiers = []

    for r, c in zip(*np.nonzero(frontier_mask)):
        if visited[r, c]:
            continue

        queue = deque([(int(r), int(c))])
        visited[r, c] = True
        cells = []

        while queue:
            cr, qc = queue.popleft()
            cells.append((cr, qc))

            for nr, nc in ((cr-1, qc-1), (cr-1, qc), (cr-1, qc+1), (cr, qc-1), (cr, qc+1), (cr+1, qc-1), (cr+1, qc), (cr+1, qc+1)):
                if 0 <= nr < rows and 0 <= nc < cols and frontier_mask[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))

        if len(cells) < min_size:
            continue

        # calculate the center of the frontier cluster
        center_r = sum(p[0] for p in cells) / len(cells)
        center_c = sum(p[1] for p in cells) / len(cells)

        # collect safe cells near this frontier
        candidates = set()

        for fr, fc in cells:
            for dr in range(-radius - 1, radius + 2):
                for dc in range(-radius - 1, radius + 2):
                    nr, nc = fr + dr, fc + dc

                    if 0 <= nr < rows and 0 <= nc < cols and safe[nr, nc]:
                        candidates.add((nr, nc))

        if not candidates:
            continue

        # prefer goals near the frontier center instead of nearest to the robot
        goal = min(candidates, key=lambda p: (math.hypot(p[0] - center_r, p[1] - center_c), math.hypot(p[0] - rr, p[1] - cc)))
        distance = math.hypot(goal[0] - rr, goal[1] - cc)

        frontiers.append({"cells": cells, "goal": goal, "size": len(cells), "distance": distance})

    # prioritize nearby, larger frontier clusters
    return sorted(frontiers, key=lambda f: (f["distance"] / math.sqrt(f["size"]), -f["size"]))
