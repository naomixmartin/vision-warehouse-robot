from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt


class StaticOccupancyMap:
    """Load a ROS trinary occupancy map without changing the SLAM grid."""

    def __init__(self, path):
        path = Path(path)
        config = yaml.safe_load(path.read_text())
        if config.get('mode', 'trinary') != 'trinary':
            raise ValueError('Only trinary maps are supported')

        self.resolution = float(config['resolution'])
        self.origin = np.asarray(config['origin'], dtype=float)
        if self.resolution <= 0 or self.origin.shape != (3,):
            raise ValueError('Invalid map resolution or origin')

        with Image.open(path.parent / config['image']) as image:
            pixels = np.flipud(np.asarray(image.convert('L'), dtype=float)) / 255.0

        probability = pixels if config.get('negate', 0) else 1.0 - pixels
        self.occupied = probability > config['occupied_thresh']
        self.free = probability < config['free_thresh']
        self.grid = np.full(probability.shape, -1, dtype=np.int8)
        self.grid[self.free] = 0
        self.grid[self.occupied] = 1
        self.height, self.width = self.grid.shape

        if not np.any(self.occupied):
            raise ValueError('Map contains no occupied cells')

        self.obstacle_distance = distance_transform_edt(~self.occupied) * self.resolution

    def world_to_grid(self, points):
        """Convert map-frame points into bottom-up array indices."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        local = points - self.origin[:2]
        c, s = np.cos(self.origin[2]), np.sin(self.origin[2])
        x = c * local[:, 0] + s * local[:, 1]
        y = -s * local[:, 0] + c * local[:, 1]
        cols = np.floor(x / self.resolution).astype(int)
        rows = np.floor(y / self.resolution).astype(int)
        inside = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        return rows, cols, inside

    def grid_to_world(self, rows, cols):
        """Convert grid cell centers into map-frame points."""
        x = (np.asarray(cols) + 0.5) * self.resolution
        y = (np.asarray(rows) + 0.5) * self.resolution
        c, s = np.cos(self.origin[2]), np.sin(self.origin[2])
        return np.column_stack((self.origin[0] + c * x - s * y, self.origin[1] + s * x + c * y))

    def classify(self, points, tolerance):
        """Return masks for foreground, nearby static surfaces, and unknown space."""
        rows, cols, inside = self.world_to_grid(points)
        foreground = np.zeros(len(rows), dtype=bool)
        static = np.zeros(len(rows), dtype=bool)
        indices = np.flatnonzero(inside)
        r, c = rows[indices], cols[indices]
        near = self.obstacle_distance[r, c] <= tolerance
        static[indices] = near
        foreground[indices] = self.free[r, c] & ~near
        unknown = ~(foreground | static)
        return foreground, static, unknown
