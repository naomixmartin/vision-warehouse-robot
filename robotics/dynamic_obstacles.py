"""Maintain a temporary LiDAR obstacle layer over a fixed occupancy map."""
import numpy as np


class DynamicObstacleLayer:
    def __init__(self, static_map, lifetime=1.0, static_tolerance=0.12):
        self.map = static_map
        self.lifetime = lifetime
        self.static_tolerance = static_tolerance
        self.expiry = {}
        self.active = set()

    def observe(self, points, timestamp):
        """Refresh occupied cells for returns in known free space."""
        rows, cols, inside = self.map.world_to_grid(points)
        r, c = rows[inside], cols[inside]
        valid = self.map.free[r, c] & (self.map.obstacle_distance[r, c] > self.static_tolerance)
        cells = set(zip(r[valid].tolist(), c[valid].tolist()))
        for cell in cells:
            self.expiry[cell] = timestamp + self.lifetime
        return cells

    def refresh(self, grid, now):
        """Apply changed temporary cells without modifying the static map."""
        self.expiry = {cell: expiry for cell, expiry in self.expiry.items() if expiry > now}
        active = set(self.expiry)
        if active == self.active:
            return False
        for r, c in self.active - active:
            grid.grid[r, c] = self.map.grid[r, c]
        for r, c in active - self.active:
            grid.grid[r, c] = 1
        self.active = active
        return True
