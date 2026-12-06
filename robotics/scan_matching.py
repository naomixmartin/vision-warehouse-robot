import numpy as np
from scipy.ndimage import distance_transform_edt
from robotics.lidar import scan_to_points
import time

class ScanMatcher:
    def __init__(self, grid, search_distance=0.2, search_angle=np.deg2rad(10),
                 position_step=0.05, angle_step=np.deg2rad(2), sigma=0.15):
        """
        Match lidar scans against an occupancy grid by searching nearby positions and orientations.
        """
        self.grid = grid
        self.search_distance = search_distance
        self.search_angle = search_angle
        self.position_step = position_step
        self.angle_step = angle_step
        self.sigma = sigma
        self.distance_field = None

    def score_pose(self, points, pose):
        """
        Score lidar endpoints based on distance to the nearest mapped obstacle.
        Higher scores indicate better alignment with existing obstacles.
        """
        x, y, yaw = pose

        # rotate lidar points into the world coordinate frame
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)

        world_x = x + points[:, 0] * cos_yaw - points[:, 1] * sin_yaw
        world_y = y + points[:, 0] * sin_yaw + points[:, 1] * cos_yaw

        # convert all endpoints into grid indices
        cols = np.floor(world_x / self.grid.resolution + self.grid.width / 2).astype(int)
        rows = np.floor(world_y / self.grid.resolution + self.grid.height / 2).astype(int)

        # identify points that fall inside the occupancy grid
        valid = ((rows >= 0) & (rows < self.grid.height) & (cols >= 0) & (cols < self.grid.width))

        # assign zero alignment score to endpoints outside the map
        scores = np.zeros(len(points), dtype=float)

        # reward endpoints that are close to occupied cells
        distances = self.distance_field[rows[valid], cols[valid]]
        scores[valid] = np.exp(-0.5 * (distances / self.sigma) ** 2)

        return np.mean(scores)

    def match(self, ranges, angle_min, angle_increment, range_min, range_max, predicted_pose):
        """
        Find the pose that best aligns a lidar scan with the map. Use odometry as the initial pose estimate.
        """
        ranges = np.asarray(ranges, dtype=float)

        # keep valid obstacle detections, excluding no-return beams
        valid = (np.isfinite(ranges) & (ranges >= range_min) & (ranges < range_max))

        # skip matching if there are no detections or mapped obstacles
        occupied = self.grid.grid == 1

        if not np.any(valid) or not np.any(occupied):
            return predicted_pose

        # calculate distance to the nearest mapped obstacle in meters
        t0 = time.perf_counter()
        self.distance_field = distance_transform_edt(~occupied) * self.grid.resolution
        t1 = time.perf_counter()
        print(f"Distance field: {t1 - t0:.3f}s")

        # reuse our lidar conversion method
        filtered_ranges = np.where(valid, ranges, np.nan)
        points = scan_to_points(filtered_ranges, angle_min, angle_increment, range_min, range_max)

        # sample every third lidar point to reduce computation
        points = points[::3]

        x, y, yaw = predicted_pose
        best_pose = predicted_pose
        best_score = self.score_pose(points, best_pose)

        # search nearby positions and orientations
        dx_values = np.arange(-self.search_distance, self.search_distance + self.position_step / 2, self.position_step)
        dy_values = dx_values
        angle_values = np.arange(-self.search_angle, self.search_angle + self.angle_step / 2, self.angle_step)

        t2 = time.perf_counter()

        for dx in dx_values:
            for dy in dy_values:
                for da in angle_values:
                    candidate = (x + dx, y + dy, yaw + da)
                    score = self.score_pose(points, candidate)

                    if score > best_score:
                        best_score = score
                        best_pose = candidate

        print(f"Pose search: {time.perf_counter() - t2:.3f}s")
        return best_pose
