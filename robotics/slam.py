import numpy as np
from robotics.odometry import Odometry
from robotics.occupancy_grid import OccupancyGrid
from robotics.scan_matching import ScanMatcher
import time


def normalize_angle(angle):
    # normalize an angle to [-pi, pi)
    return (angle + np.pi) % (2 * np.pi) - np.pi

class SLAM:
    def __init__(self, width=200, height=200, resolution=0.05):
        """
        Initialize 2D lidar slam
        """
        self.odom = Odometry()
        self.grid = OccupancyGrid(width, height, resolution)
        self.matcher = ScanMatcher(self.grid)

        # keep the corrected pose independent of raw odometry
        self.pose = (0.0, 0.0, 0.0)

    def predict_pose(self, previous_odom, current_odom):
        """
        Apply relative odometry motion to the latest corrected pose.
        """
        x0, y0, theta0 = previous_odom
        x1, y1, theta1 = current_odom

        # calculate translation in the previous odometry frame
        dx = x1 - x0
        dy = y1 - y0

        forward = np.cos(theta0) * dx + np.sin(theta0) * dy
        lateral = -np.sin(theta0) * dx + np.cos(theta0) * dy
        dtheta = normalize_angle(theta1 - theta0)

        # apply relative motion to the corrected slam pose
        x, y, yaw = self.pose

        predicted_x = x + np.cos(yaw) * forward - np.sin(yaw) * lateral
        predicted_y = y + np.sin(yaw) * forward + np.cos(yaw) * lateral
        predicted_yaw = normalize_angle(yaw + dtheta)

        return predicted_x, predicted_y, predicted_yaw

    def update(self, ranges, angle_min, angle_increment, range_min,
               range_max, linear_velocity, angular_velocity, dt):
        """
        Predict robot motion, correct it using lidar scan matching,
        and update the occupancy grid.
        """
        # preserve raw odometry before applying new motion
        previous_odom = self.odom.get_pose()

        # integrate measured motion without overwriting odometry
        self.odom.update(linear_velocity, angular_velocity, dt)
        current_odom = self.odom.get_pose()

        # predict pose using relative motion since the last update
        predicted_pose = self.predict_pose(previous_odom, current_odom)

        # refine predicted pose using the existing occupancy grid
        corrected_pose = self.matcher.match(ranges, angle_min, angle_increment,
                                            range_min, range_max, predicted_pose)

        # store the corrected pose for the next prediction
        x, y, yaw = corrected_pose
        self.pose = (x, y, normalize_angle(yaw))

        # update the map only after correcting the robot's pose
        t0 = time.perf_counter()
        self.grid.update_from_scan(ranges, angle_min, angle_increment, range_min, range_max, self.pose)
        print(f"Occupancy update: {time.perf_counter() - t0:.3f}s")

        return self.pose

    def get_pose(self):
        """
        return the latest corrected slam pose.
        """
        return self.pose
