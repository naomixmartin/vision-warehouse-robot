import numpy as np
from robotics.occupancy_grid import OccupancyGrid
from robotics.scan_matching import ScanMatcher


def normalize_angle(angle):
    """Normalize an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


class SLAM:
    def __init__(self, width=200, height=200, resolution=0.05):
        """Initialize 2D LiDAR SLAM."""
        self.grid = OccupancyGrid(width, height, resolution)
        self.matcher = ScanMatcher(self.grid)
        self.pose = (0.0, 0.0, 0.0)
        self.previous_odom = None

    def predict_pose(self, previous_odom, current_odom):
        """Apply relative odometry motion to the latest corrected pose."""
        x0, y0, theta0 = previous_odom
        x1, y1, theta1 = current_odom

        dx, dy = x1 - x0, y1 - y0
        forward = np.cos(theta0) * dx + np.sin(theta0) * dy
        lateral = -np.sin(theta0) * dx + np.cos(theta0) * dy
        dtheta = normalize_angle(theta1 - theta0)

        x, y, yaw = self.pose
        predicted_x = x + np.cos(yaw) * forward - np.sin(yaw) * lateral
        predicted_y = y + np.sin(yaw) * forward + np.cos(yaw) * lateral
        predicted_yaw = normalize_angle(yaw + dtheta)

        return predicted_x, predicted_y, predicted_yaw

    def update(self, ranges, angle_min, angle_increment, range_min, range_max, odom_pose):
        """Predict from measured odometry, correct with LiDAR, and update the map."""
        if self.previous_odom is None:
            predicted_pose = self.pose
        else:
            predicted_pose = self.predict_pose(self.previous_odom, odom_pose)

        corrected_pose = self.matcher.match(ranges, angle_min, angle_increment, range_min, range_max, predicted_pose)

        x, y, yaw = corrected_pose
        self.pose = (x, y, normalize_angle(yaw))
        self.previous_odom = tuple(odom_pose)

        self.grid.update_from_scan(ranges, angle_min, angle_increment, range_min, range_max, self.pose)
        return self.pose

    def update_known_pose(self, ranges, angle_min, angle_increment, range_min, range_max, pose):
        """Update the map using an externally supplied pose without scan matching."""
        self.pose = tuple(pose)
        self.grid.update_from_scan(ranges, angle_min, angle_increment, range_min, range_max, self.pose)
        return self.pose

    def get_pose(self):
        """Return the latest corrected SLAM pose."""
        return self.pose