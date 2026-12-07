
"""Run custom 2D LiDAR SLAM using live ROS 2 sensor data."""

import math
import os
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from PIL import Image
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid as OccupancyGridMsg
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import LaserScan

from robotics.slam import SLAM


class ROSSLAM(Node):
    """Connect live LiDAR and odometry measurements to the custom SLAM system."""

    def __init__(self):
        super().__init__("custom_slam")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        # initialize a 36 x 56 meter map at 5 cm resolution
        self.slam = SLAM(width=720, height=1120, resolution=0.05)
        self.odom_history = deque(maxlen=2000)
        self.last_scan_time = None
        self.scan_count = 0
        self.scan_interval = 0.5
        self.odom_tolerance = 0.1

        # save maps locally in the ubuntu repository
        self.save_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_interval = 30.0
        self.last_save_time = None

        self.create_subscription(Odometry, "/odom", self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_publisher = self.create_publisher(OccupancyGridMsg, "/custom_map", qos)
        self.pose_publisher = self.create_publisher(PoseStamped, "/custom_pose", 10)

        self.get_logger().info("Custom SLAM started. Waiting for LiDAR and odometry...")

    def odom_callback(self, msg):
        """Store timestamped robot odometry poses."""
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nanosec * 1e-9

        if timestamp <= 0:
            return

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pose = (p.x, p.y, yaw)

        # discard old measurements if simulation time resets
        if self.odom_history and timestamp < self.odom_history[-1][0]:
            self.odom_history.clear()

        self.odom_history.append((timestamp, pose))

    def odom_at_time(self, timestamp):
        """Interpolate an odometry pose at a LiDAR scan timestamp."""
        if not self.odom_history:
            return None

        history = list(self.odom_history)

        # interpolate position and heading between surrounding measurements
        for i in range(1, len(history)):
            t0, p0 = history[i - 1]
            t1, p1 = history[i]

            if t0 <= timestamp <= t1 and t1 > t0:
                alpha = (timestamp - t0) / (t1 - t0)
                dtheta = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi

                return (
                    p0[0] + alpha * (p1[0] - p0[0]),
                    p0[1] + alpha * (p1[1] - p0[1]),
                    (p0[2] + alpha * dtheta + math.pi) % (2 * math.pi) - math.pi
                )

        # allow a nearby measurement when interpolation is unavailable
        closest_time, closest_pose = min(history, key=lambda item: abs(item[0] - timestamp))
        return closest_pose if abs(closest_time - timestamp) <= self.odom_tolerance else None

    def scan_callback(self, msg):
        """Predict robot motion, match the scan, and update the occupancy map."""
        if not self.odom_history:
            return

        stamp = msg.header.stamp
        current_time = stamp.sec + stamp.nanosec * 1e-9

        if current_time <= 0:
            return

        if self.last_scan_time is not None:
            dt = current_time - self.last_scan_time

            if dt < 0:
                self.last_scan_time = None
                self.odom_history.clear()
                self.get_logger().warning("Simulation time moved backward. Resetting timestamp history.")
                return

            if dt < self.scan_interval:
                return

        odom_pose = self.odom_at_time(current_time)
        if odom_pose is None:
            self.get_logger().warning("Skipping scan: no sufficiently recent odometry pose.", throttle_duration_sec=5.0)
            return

        # rotate lidar measurements into the base_link coordinate frame
        angle_min = msg.angle_min + math.pi / 2

        pose = self.slam.update(
            msg.ranges, angle_min, msg.angle_increment,
            msg.range_min, msg.range_max, odom_pose
        )

        self.last_scan_time = current_time
        self.scan_count += 1
        self.publish_map(msg.header.stamp)

        pose_msg = PoseStamped()
        pose_msg.header.stamp = msg.header.stamp
        pose_msg.header.frame_id = "custom_map"
        pose_msg.pose.position.x = float(pose[0])
        pose_msg.pose.position.y = float(pose[1])
        pose_msg.pose.orientation.z = math.sin(pose[2] / 2)
        pose_msg.pose.orientation.w = math.cos(pose[2] / 2)
        self.pose_publisher.publish(pose_msg)

        # autosave the first map and then every 30 simulated seconds
        if self.last_save_time is None or current_time - self.last_save_time >= self.save_interval:
            try:
                self.save_map()
                self.last_save_time = current_time
            except Exception as exc:
                self.get_logger().error(f"Map autosave failed: {exc}")

        if self.scan_count % 5 == 0:
            grid = self.slam.grid.grid
            free = np.count_nonzero(grid == 0)
            occupied = np.count_nonzero(grid == 1)
            self.get_logger().info(
                f"Scans: {self.scan_count} | Pose: ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}) | "
                f"Free: {free} | Occupied: {occupied}"
            )

        if self.scan_count % 5 == 0:
            matcher = self.slam.matcher
            self.get_logger().info(
                f"Scan matching | Accepted: {matcher.last_accepted} | "
                f"Correction: {matcher.last_correction_m:.3f} m, "
                f"{matcher.last_correction_deg:.2f} deg | "
                f"Score gain: {matcher.last_score_gain:.4f}"
            )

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

        # convert categorical occupancy values to ros occupancy probabilities
        values = np.where(grid.grid == 1, 100, grid.grid)
        msg.data = values.astype(np.int8).ravel().tolist()

        self.map_publisher.publish(msg)

    def save_map(self):
        """Save the occupancy map, SLAM state, and visualization to disk."""
        grid = self.slam.grid

        npz_path = self.save_dir / "custom_slam_latest.npz"
        png_path = self.save_dir / "custom_slam_latest.png"
        npz_tmp = self.save_dir / "custom_slam_latest.tmp.npz"
        png_tmp = self.save_dir / "custom_slam_latest.tmp.png"

        # preserve numerical mapping data and coordinate metadata
        origin = np.array([
            -grid.width * grid.resolution / 2,
            -grid.height * grid.resolution / 2
        ])

        np.savez_compressed(
            npz_tmp,
            grid=grid.grid,
            log_odds=grid.log_odds,
            resolution=grid.resolution,
            origin=origin,
            pose=np.asarray(self.slam.pose),
            scan_count=self.scan_count
        )
        os.replace(npz_tmp, npz_path)

        # visualize unknown as gray, free as white, occupied as black
        image = np.full(grid.grid.shape, 127, dtype=np.uint8)
        image[grid.grid == 0] = 255
        image[grid.grid == 1] = 0

        Image.fromarray(np.flipud(image)).save(png_tmp)
        os.replace(png_tmp, png_path)

    def main_cleanup(self):
        """Save the latest occupancy map when shutting down."""
        if self.scan_count > 0:
            self.save_map()


def main():
    """Start custom ROS 2 SLAM and preserve the map on shutdown."""
    rclpy.init()
    node = ROSSLAM()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.main_cleanup()
        except Exception as exc:
            node.get_logger().error(f"Final map save failed: {exc}")

        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
