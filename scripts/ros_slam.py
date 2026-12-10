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
    """Connect live LiDAR and pose measurements to the mapping system."""

    def __init__(self):
        super().__init__("custom_slam")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        # select the source of localization
        self.pose_mode = self.declare_parameter("pose_mode", "custom_slam").value

        if self.pose_mode not in ("ground_truth", "odometry", "custom_slam"):
            raise ValueError(f"Invalid pose_mode: {self.pose_mode}")

        # initialize a 36 x 56 meter map at 5 cm resolution
        self.slam = SLAM(width=720, height=1120, resolution=0.05)
        self.odom_history = deque(maxlen=2000)
        self.pending_scans = deque(maxlen=20)
        self.initial_odom = None

        self.last_scan_time = None
        self.scan_count = 0
        self.scan_interval = 0.5
        self.odom_tolerance = 0.1

        # save maps separately for each experiment
        category = "mapping" if self.pose_mode == "custom_slam" else "localization"
        self.save_dir = Path(__file__).resolve().parents[1] / "data" / "processed" / category / self.pose_mode
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_interval = 30.0
        self.last_save_time = None

        # select the appropriate pose topic
        pose_topic = "/sim_ground_truth_pose" if self.pose_mode == "ground_truth" else "/odom"

        self.create_subscription(Odometry, pose_topic, self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_publisher = self.create_publisher(OccupancyGridMsg, "/custom_map", qos)
        self.pose_publisher = self.create_publisher(PoseStamped, "/custom_pose", 10)

        self.get_logger().info(f"Mapping mode: {self.pose_mode}")
        self.get_logger().info(f"Pose topic: {pose_topic}")

    def odom_callback(self, msg):
        """Store timestamped robot poses."""
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nanosec * 1e-9

        if timestamp <= 0:
            return

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pose = (p.x, p.y, yaw)

        # detect simulation resets
        if self.odom_history and timestamp < self.odom_history[-1][0]:
            self.odom_history.clear()
            self.pending_scans.clear()
            self.get_logger().error("Simulation time reset. Restart the mapping node.")
            return

        self.odom_history.append((timestamp, pose))
        self.process_pending_scans()

    def odom_at_time(self, timestamp):
        """Interpolate a robot pose at a LiDAR scan timestamp."""
        if not self.odom_history:
            return None

        history = list(self.odom_history)

        for i in range(1, len(history)):
            t0, p0 = history[i - 1]
            t1, p1 = history[i]

            if t0 <= timestamp <= t1 and t1 > t0:
                if max(timestamp - t0, t1 - timestamp) > self.odom_tolerance:
                    return None

                alpha = (timestamp - t0) / (t1 - t0)
                dtheta = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi

                x = p0[0] + alpha * (p1[0] - p0[0])
                y = p0[1] + alpha * (p1[1] - p0[1])
                yaw = (p0[2] + alpha * dtheta + math.pi) % (2 * math.pi) - math.pi

                return x, y, yaw

        return None

    def scan_callback(self, msg):
        """Queue scans until timestamp-bracketing poses arrive."""
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nanosec * 1e-9

        if timestamp <= 0:
            return

        if self.last_scan_time is not None and timestamp - self.last_scan_time < self.scan_interval:
            return

        if self.pending_scans:
            last = self.pending_scans[-1].header.stamp
            last_timestamp = last.sec + last.nanosec * 1e-9

            if timestamp - last_timestamp < self.scan_interval:
                return

        self.pending_scans.append(msg)
        self.process_pending_scans()

    def process_pending_scans(self):
        """Process scans only when synchronized poses are available."""
        while self.pending_scans and self.odom_history:
            msg = self.pending_scans[0]
            stamp = msg.header.stamp
            timestamp = stamp.sec + stamp.nanosec * 1e-9

            # wait for a pose measurement after the scan timestamp
            if self.odom_history[-1][0] < timestamp:
                return

            self.pending_scans.popleft()
            self.process_scan(msg)

    def process_scan(self, msg):
        """Update the occupancy map using the selected pose source."""
        stamp = msg.header.stamp
        current_time = stamp.sec + stamp.nanosec * 1e-9

        if self.last_scan_time is not None:
            if current_time - self.last_scan_time < self.scan_interval:
                return

        odom_pose = self.odom_at_time(current_time)

        if odom_pose is None:
            self.get_logger().warning("Skipping scan: no sufficiently close bracketing poses.", throttle_duration_sec=5.0)
            return

        # account for the lidar's mounting rotation
        angle_min = msg.angle_min + math.pi / 2

        if self.pose_mode == "custom_slam":
            pose = self.slam.update(msg.ranges, angle_min, msg.angle_increment, msg.range_min, msg.range_max, odom_pose)

        else:
            if self.pose_mode == "odometry":
                # express odometry relative to the initial robot pose
                if self.initial_odom is None:
                    self.initial_odom = odom_pose

                x0, y0, yaw0 = self.initial_odom
                dx, dy = odom_pose[0] - x0, odom_pose[1] - y0

                x = math.cos(yaw0) * dx + math.sin(yaw0) * dy
                y = -math.sin(yaw0) * dx + math.cos(yaw0) * dy
                yaw = math.atan2(math.sin(odom_pose[2] - yaw0), math.cos(odom_pose[2] - yaw0))

                odom_pose = (x, y, yaw)

            # bypass scan matching in ground-truth and odometry modes
            pose = self.slam.update_known_pose(msg.ranges, angle_min, msg.angle_increment, msg.range_min, msg.range_max, odom_pose)

        self.last_scan_time = current_time
        self.scan_count += 1

        self.publish_map(msg.header.stamp)
        self.publish_pose(pose, msg.header.stamp)

        # periodically save the occupancy map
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
                f"Scans: {self.scan_count} | "
                f"Pose: ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}) | "
                f"Free: {free} | Occupied: {occupied}"
            )

            if self.pose_mode == "custom_slam":
                matcher = self.slam.matcher

                self.get_logger().info(
                    f"Scan matching | Accepted: {matcher.last_accepted} | "
                    f"Correction: {matcher.last_correction_m:.3f} m, "
                    f"{matcher.last_correction_deg:.2f} deg | "
                    f"Score gain: {matcher.last_score_gain:.4f}"
                )

    def publish_pose(self, pose, stamp):
        """Publish the current robot pose."""
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = "custom_map"
        msg.pose.position.x = float(pose[0])
        msg.pose.position.y = float(pose[1])
        msg.pose.orientation.z = math.sin(pose[2] / 2)
        msg.pose.orientation.w = math.cos(pose[2] / 2)

        self.pose_publisher.publish(msg)

    def publish_map(self, stamp):
        """Publish the occupancy grid as a ROS 2 message."""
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

        values = np.where(grid.grid == 1, 100, grid.grid)
        msg.data = values.astype(np.int8).ravel().tolist()

        self.map_publisher.publish(msg)

    def save_map(self):
        """Save occupancy data and visualization to disk."""
        grid = self.slam.grid

        stem = "map"
        npz_path = self.save_dir / f"{stem}.npz"
        png_path = self.save_dir / f"{stem}.png"
        npz_tmp = self.save_dir / f"{stem}.tmp.npz"
        png_tmp = self.save_dir / f"{stem}.tmp.png"

        origin = np.array([-grid.width * grid.resolution / 2, -grid.height * grid.resolution / 2])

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