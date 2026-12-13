"""Planning-grid adapter for an expanding ROS occupancy map."""
import math
import os
from PIL import Image
import numpy as np


class LiveOccupancyGrid:
    """Store a map snapshot with its actual map-frame origin."""

    def __init__(self, values, resolution, origin):
        self.replace(values, resolution, origin)

    def replace(self, values, resolution, origin):
        """Replace the snapshot in place so planner references remain valid."""
        values = np.asarray(values)
        origin = tuple(float(v) for v in origin)
        if values.ndim != 2 or not values.size or resolution <= 0 or len(origin) != 3 or not np.isfinite(origin).all():
            raise ValueError('Invalid occupancy map')
        self.grid = np.where(values < 0, -1, np.where(values <= 20, 0, 1)).astype(np.int8)
        self.height, self.width = self.grid.shape
        self.resolution = float(resolution)
        self.origin = origin

    def world_to_grid(self, x, y):
        dx, dy = x-self.origin[0], y-self.origin[1]
        c, s = math.cos(self.origin[2]), math.sin(self.origin[2])
        return math.floor((-s*dx+c*dy)/self.resolution), math.floor((c*dx+s*dy)/self.resolution)

    def grid_to_world(self, row, col):
        x, y = (col+0.5)*self.resolution, (row+0.5)*self.resolution
        c, s = math.cos(self.origin[2]), math.sin(self.origin[2])
        return self.origin[0]+c*x-s*y, self.origin[1]+s*x+c*y

    def in_bounds(self, row, col):
        return 0 <= row < self.height and 0 <= col < self.width


def save_map(grid, directory, stem='map'):
    """Save the unmodified SLAM map in ROS-compatible and NumPy formats."""
    values = grid.grid
    pixels = np.where(values == 1, 0, np.where(values == 0, 254, 205)).astype(np.uint8)
    tmp = directory/f'{stem}.tmp.pgm'
    Image.fromarray(np.flipud(pixels)).save(tmp)
    os.replace(tmp, directory/f'{stem}.pgm')
    tmp = directory/f'{stem}.tmp.yaml'
    tmp.write_text(f'image: {stem}.pgm\nmode: trinary\nresolution: {grid.resolution}\norigin: {list(grid.origin)}\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    os.replace(tmp, directory/f'{stem}.yaml')
    tmp = directory/f'{stem}.tmp.npz'
    np.savez_compressed(tmp, grid=values, resolution=grid.resolution, origin=grid.origin)
    os.replace(tmp, directory/f'{stem}.npz')

