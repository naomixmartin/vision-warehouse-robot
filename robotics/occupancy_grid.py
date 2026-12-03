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

    def trace_rays(self, start_row, start_col, end_row, end_col):
        """
        Trace a lidar ray through an occupancy grid using supercover line tracing.
        Return all intersected cells, including those touched only at corners.
        """
        # find every grid cell intersected by a lidar ray
        cells = []

        dx = end_col - start_col
        dy = end_row - start_row
        nx = abs(dx)
        ny = abs(dy)

        # determine the direction of travel along each axis
        sx = 1 if dx > 0 else -1
        sy = 1 if dy > 0 else -1

        row, col = start_row, start_col
        ix, iy = 0, 0

        if self.in_bounds(row, col):
            cells.append((row, col))

        while ix < nx or iy < ny:
            # compare when the ray next crosses a row or column boundary
            decision = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx

            if decision == 0: # the ray crosses a grid corner
                # include both neighboring cells touched at the corner
                if self.in_bounds(row, col + sx):
                    cells.append((row, col + sx))

                if self.in_bounds(row + sy, col):
                    cells.append((row + sy, col))

                col += sx
                row += sy
                ix += 1
                iy += 1

            elif decision < 0:
                # cross a vertical grid boundary
                col += sx
                ix += 1

            else:
                # cross a horizontal grid boundary
                row += sy
                iy += 1

            if self.in_bounds(row, col):
                cells.append((row, col))

        return cells
