import numpy as np

class OccupancyGrid:
    def __init__(self, width, height, resolution=0.05, p_occupied=0.7, p_free=0.3):
        ### initialize occupancy map
        # map dimensions in cells and size of each cell in meters. center of map is (0,0)
        self.width = width
        self.height = height
        self.resolution = resolution

        # initialize every cell as unknown (-1)
        self.grid = np.full((height, width), -1, dtype=np.int8)

        ## initialize log-odds map
        # initialize log-odds to zero (50% occupancy probability)
        self.log_odds = np.zeros((height, width), dtype=np.float32)

        # convert sensor model probabilities to log-odds increments
        self.occupied_update = np.log(p_occupied / (1 - p_occupied))
        self.free_update = np.log(p_free / (1 - p_free))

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

    def update_from_ray(self, start_row, start_col, end_row, end_col, hit=True):
        """
        Update occupancy probabilities along a lidar ray using log-odds.
        Mark traversed cells as more likely free and the endpoint as
        more likely occupied (obstacle).
        """
        cells = self.trace_rays(start_row, start_col, end_row, end_col)

        endpoint = (end_row, end_col)
        has_hit = hit and self.in_bounds(end_row, end_col)

        for row, col in cells:
            # increase occupancy confidence at the detected obstacle
            if has_hit and (row, col) == endpoint:
                self.log_odds[row, col] += self.occupied_update
            else:
                # decrease occupancy confidence along the beam
                self.log_odds[row, col] += self.free_update

            # limit log-odds to prevent excessive confidence
            self.log_odds[row, col] = max(-5.0, min(5.0, self.log_odds[row, col]))

            # update the categorical grid for visualization
            self.grid[row, col] = (1 if self.log_odds[row, col] > 0 else 0)

    def update_from_scan(self, ranges, angle_min, angle_increment,
                    range_min, range_max, robot_pose):
        """
        Update the occupancy grid using a complete lidar scan.
        Vectorize beam calculations but trace each ray individually.
        """
        robot_x, robot_y, robot_yaw = robot_pose

        # convert measurements into a numpy array
        ranges = np.asarray(ranges, dtype=float)

        # identify valid obstacle detections and maximum-range readings
        hits = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
        valid = hits | np.isposinf(ranges) | (np.isfinite(ranges) & (ranges > range_max))

        # calculate all beam angles simultaneously
        angles = robot_yaw + angle_min + np.arange(len(ranges)) * angle_increment

        # extend beams without obstacle detections to the maximum range
        distances = np.minimum(ranges[valid], range_max)
        beam_angles = angles[valid]
        beam_hits = hits[valid]

        # calculate all beam endpoints simultaneously
        end_x = robot_x + distances * np.cos(beam_angles)
        end_y = robot_y + distances * np.sin(beam_angles)

        # convert world coordinates into grid indices
        end_cols = np.floor(end_x / self.resolution + self.width / 2).astype(int)
        end_rows = np.floor(end_y / self.resolution + self.height / 2).astype(int)

        start_row, start_col = self.world_to_grid(robot_x, robot_y)

        # ray tracing still requires processing each beam individually
        for row, col, hit in zip(end_rows, end_cols, beam_hits):
            self.update_from_ray(start_row, start_col, row, col, hit=bool(hit))
