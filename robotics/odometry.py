
import numpy as np


class Odometry:
    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        """
        Initialize the robot's estimated 2d position and orientation.
        """
        self.x = x
        self.y = y
        self.yaw = yaw

    def update(self, linear_velocity, angular_velocity, dt):
        """
        Update the robot's pose using linear and angular velocities
        obtained from ROS2 measurements. Assume velocities remain
        constant during the time interval.
        """
        v = linear_velocity
        w = angular_velocity

        # calculate the change in orientation
        dtheta = w * dt

        # integrate motion exactly for constant velocities
        if abs(w) < 1e-6:
            dx = v * np.cos(self.yaw) * dt
            dy = v * np.sin(self.yaw) * dt
        else:
            dx = (v / w) * (np.sin(self.yaw + dtheta) - np.sin(self.yaw))
            dy = -(v / w) * (np.cos(self.yaw + dtheta) - np.cos(self.yaw))

        # update the estimated position
        self.x += dx
        self.y += dy

        # update orientation and normalize to [-pi, pi)
        self.yaw = (self.yaw + dtheta + np.pi) % (2 * np.pi) - np.pi

    def get_pose(self):
        """
        return the estimated robot pose as (x, y, yaw).
        """
        return self.x, self.y, self.yaw
