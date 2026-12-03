import numpy as np

class OccupancyGrid:
    def __init__(self, width, height, resolution=0.05):
        # map dimensions in cells and size of each cell in meters. center of map is (0,0)
        self.width = width
        self.height = height
        self.resolution = resolution

        # initialize every cell as unknown (-1)
        self.grid = np.full((height, width), -1, dtype=np.int8)

    def world_to_grid(self, x, y):
        # convert positions in meters to integer grid coordinates
        col = int(np.floor(x / self.resolution + self.width / 2))
        row = int(np.floor(y / self.resolution + self.height / 2))
        return row, col

    def grid_to_world(self, row, col):
        # convert grid indices into coordinates measured in meters. add 0.5 to return the center of each cell
        x = (col + 0.5 - self.width / 2) * self.resolution
        y = (row + 0.5 - self.height / 2) * self.resolution
        return x, y

    def in_bounds(self, row, col):
        # check whether a cell is inside the map
        return 0 <= row < self.height and 0 <= col < self.width
