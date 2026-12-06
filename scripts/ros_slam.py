
"""Run custom 2D LiDAR SLAM using live ROS 2 sensor data."""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid as OccupancyGridMsg
from geometry_msgs.msg import PoseStamped

from robotics.slam import SLAM
import time


class ROSSLAM(Node):
    """Connect live LiDAR and odometry measurements to the custom SLAM system."""

    def __init__(self):
        super().__init__("custom_slam")

        self.slam = SLAM(width=720, height=1120, resolution=0.05) # 36 x 56, 5cm resolution
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0
        self.odom_received = False
        self.last_scan_time = None
        self.scan_count = 0
        self.scan_interval = 0.5

        self.create_subscription(Odometry, "/odom", self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_publisher = self.create_publisher(OccupancyGridMsg, "/custom_map", qos)
        self.pose_publisher = self.create_publisher(PoseStamped, "/custom_pose", 10)

        self.get_logger().info("Custom SLAM started. Waiting for LiDAR and odometry...")

    def odom_callback(self, msg):
        """Store the latest measured robot velocities."""
        self.linear_velocity = msg.twist.twist.linear.x
        self.angular_velocity = msg.twist.twist.angular.z
        self.odom_received = True

    def scan_callback(self, msg):
        """Predict robot motion, match the scan, and update the occupancy map."""
        if not self.odom_received:
            return

        stamp = msg.header.stamp
        current_time = stamp.sec + stamp.nanosec * 1e-9

        if self.last_scan_time is None:
            dt = 0.0
        else:
            dt = current_time - self.last_scan_time
            if dt < self.scan_interval:
                return

        if dt < 0:
            self.last_scan_time = None
            return

        self.last_scan_time = current_time

        # rotate lidar measurements into the base_link coordinate frame
        angle_min = msg.angle_min + math.pi / 2

        pose = self.slam.update(
            msg.ranges, angle_min, msg.angle_increment,
            msg.range_min, msg.range_max,
            self.linear_velocity, self.angular_velocity, dt
        )

        self.scan_count += 1
        t0 = time.perf_counter()
        self.publish_map(msg.header.stamp)
        print(f"Map publishing: {time.perf_counter() - t0:.3f}s")
        pose_msg = PoseStamped()
        pose_msg.header.stamp = msg.header.stamp
        pose_msg.header.frame_id = "custom_map"
        pose_msg.pose.position.x = float(pose[0])
        pose_msg.pose.position.y = float(pose[1])
        pose_msg.pose.orientation.z = math.sin(pose[2] / 2)
        pose_msg.pose.orientation.w = math.cos(pose[2] / 2)
        self.pose_publisher.publish(pose_msg)

        if self.scan_count % 5 == 0:
            grid = self.slam.grid.grid
            free = np.count_nonzero(grid == 0)
            occupied = np.count_nonzero(grid == 1)
            self.get_logger().info(f"Scans: {self.scan_count} | Pose: ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}) | Free: {free} | Occupied: {occupied}")

    def publish_map(self, stamp):
        """Publish the custom occupancy grid as a ROS 2 OccupancyGrid message."""
        grid = self.slam.grid
        msg = OccupancyGridMsg()

        msg.header.stamp = stamp
        msg.header.frame_id = "custom_map"
        msg.info.resolution = grid.resolution
        msg.info.width = grid.width
        msg.info.height = grid.height
        msg.info.origin.position.x = -grid.width * grid.resolution / 2
        msg.info.origin.position.y = -grid.height * grid.resolution / 2
        msg.info.origin.orientation.w = 1.0

        # convert categorical occupancy values to ROS occupancy probabilities
        values = np.where(grid.grid == 1, 100, grid.grid)
        msg.data = values.astype(np.int8).ravel().tolist()

        self.map_publisher.publish(msg)


def main():
    """Start the custom ROS 2 SLAM node."""
    rclpy.init()
    node = ROSSLAM()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
