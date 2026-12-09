import csv
import json
import math
import time
import uuid

from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy

from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from robotics.object_scenario import ObjectScenario, LinearTrajectory


class ObjectMotionTest(Node):
    """Record LiDAR measurements during scripted object motion."""

    def __init__(self):
        super().__init__("object_motion_test")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.scenario = ObjectScenario()
        self.object_name = f"tracking_box_{uuid.uuid4().hex[:8]}"
        self.box_size = (0.3, 0.3, 0.5)

        self.trajectory = LinearTrajectory(
            start=(1.5, 0.0, 0.25),
            end=(3.0, 0.0, 0.25),
            speed=0.3
        )

        self.duration = 20.0
        self.update_rate = 10.0
        self.background_duration = 2.0
        self.settle_duration = 1.0

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = Path(__file__).resolve().parents[1]
        self.output_dir = root / "data" / "processed" / "object_motion_test" / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=False)

        self.spawned = False
        self.finished = False
        self.phase = "background"

        self.background_start = None
        self.spawn_time = None
        self.start_time = None
        self.end_time = None

        self.latest_scan = None
        self.latest_scan_time = None
        self.last_log_time = -1.0
        self.command_count = 0

        self.scan_ranges = []
        self.scan_times = []
        self.scan_phases = []
        self.commands = []
        self.robot_poses = []
        self.scan_params = None

        self.scan_sub = self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)
        self.pose_sub = self.create_subscription(Odometry, "/sim_ground_truth_pose", self.pose_callback, qos_profile_sensor_data)
        self.timer = self.create_timer(1.0 / self.update_rate, self.update)

        self.get_logger().info("Waiting for simulation clock and LiDAR...")
        self.get_logger().info(f"Output directory: {self.output_dir}")

    def now(self):
        """Return current simulation time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def stamp_time(stamp):
        """Convert a ROS timestamp into seconds."""
        return stamp.sec + stamp.nanosec * 1e-9

    def scan_callback(self, msg):
        """Record complete timestamped LiDAR scans."""
        self.latest_scan = msg
        self.latest_scan_time = self.stamp_time(msg.header.stamp)

        if self.scan_params is None:
            self.scan_params = {
                "angle_min": msg.angle_min,
                "angle_max": msg.angle_max,
                "angle_increment": msg.angle_increment,
                "range_min": msg.range_min,
                "range_max": msg.range_max,
                "frame_id": msg.header.frame_id
            }

        self.scan_ranges.append(np.asarray(msg.ranges, dtype=np.float32))
        self.scan_times.append(self.latest_scan_time)
        self.scan_phases.append(self.phase)

    def pose_callback(self, msg):
        """Record the robot's simulator ground truth pose."""
        pose = msg.pose.pose
        position = pose.position
        orientation = pose.orientation

        self.robot_poses.append([
            self.stamp_time(msg.header.stamp),
            position.x, position.y, position.z,
            orientation.x, orientation.y, orientation.z, orientation.w
        ])

    def measure_forward_range(self):
        """Measure the closest valid return in the forward direction."""
        if self.latest_scan is None:
            return float("nan")

        scan = self.latest_scan
        ranges = np.asarray(scan.ranges)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment

        # the lidar is rotated 90 degrees relative to the robot
        forward_angle = -math.pi / 2
        angular_window = math.radians(3.0)

        valid = (
            np.isfinite(ranges)
            & (ranges >= scan.range_min)
            & (ranges <= scan.range_max)
            & (np.abs(angles - forward_angle) <= angular_window)
        )

        return float(np.min(ranges[valid])) if np.any(valid) else float("nan")

    def command_position(self, position):
        """Command an object position and record the request timing."""
        request_time = self.now()
        self.scenario.set_pose(self.object_name, position)
        response_time = self.now()

        self.commands.append([request_time, response_time, *position])

    def update(self):
        """Record the background, spawn the object, and execute its trajectory."""
        if self.finished:
            return

        now = self.now()

        if now <= 0 or self.latest_scan is None:
            return

        # record the empty warehouse before spawning the box
        if self.background_start is None:
            self.background_start = now
            self.get_logger().info("Recording static background.")
            return

        if not self.spawned:
            if now - self.background_start < self.background_duration:
                return

            self.phase = "settling"

            self.scenario.spawn_box(
                name=self.object_name,
                position=self.trajectory.start,
                size=self.box_size,
                color=(1.0, 0.0, 0.0, 1.0)
            )

            self.spawned = True
            self.spawn_time = self.now()

            self.commands.append([now, self.spawn_time, *self.trajectory.start])
            self.get_logger().info(f"Spawned {self.object_name}")
            return

        # allow the lidar to observe the newly spawned object
        if self.start_time is None:
            if now - self.spawn_time < self.settle_duration:
                return

            if self.latest_scan_time <= self.spawn_time + self.settle_duration:
                return

            self.start_time = now
            self.phase = "motion"

            self.get_logger().info(f"Initial LiDAR range={self.measure_forward_range():.3f}m")
            self.get_logger().info("Starting continuous object motion.")
            return

        elapsed = now - self.start_time

        if elapsed >= self.duration:
            self.command_position(self.trajectory.start)

            self.end_time = self.now()
            self.finished = True
            self.timer.cancel()

            effective_rate = self.command_count / elapsed

            self.get_logger().info(
                f"Experiment complete | duration={elapsed:.2f}s | "
                f"commands={self.command_count} | update rate={effective_rate:.2f} Hz"
            )
            return

        position = self.trajectory.position(elapsed)
        self.command_position(position)
        self.command_count += 1

        if elapsed - self.last_log_time >= 1.0:
            measured_range = self.measure_forward_range()
            scan_age = self.now() - self.latest_scan_time

            self.get_logger().info(
                f"t={elapsed:.2f}s | commanded x={position[0]:.3f}m | "
                f"LiDAR range={measured_range:.3f}m | scan age={scan_age:.3f}s"
            )

            self.last_log_time = elapsed

    def save_data(self):
        """Save recorded sensor data and experiment configuration."""
        if not self.scan_ranges:
            self.get_logger().warning("No LiDAR scans recorded.")
            return

        np.savez_compressed(
            self.output_dir / "lidar_scans.npz",
            ranges=np.stack(self.scan_ranges),
            timestamps=np.asarray(self.scan_times),
            phases=np.asarray(self.scan_phases),
            angle_min=self.scan_params["angle_min"],
            angle_max=self.scan_params["angle_max"],
            angle_increment=self.scan_params["angle_increment"],
            range_min=self.scan_params["range_min"],
            range_max=self.scan_params["range_max"]
        )

        with open(self.output_dir / "object_commands.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["request_time", "response_time", "x", "y", "z"])
            writer.writerows(self.commands)

        with open(self.output_dir / "robot_pose.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"])
            writer.writerows(self.robot_poses)

        metadata = {
            "object_name": self.object_name,
            "box_size": self.box_size,
            "trajectory_start": self.trajectory.start,
            "trajectory_end": self.trajectory.end,
            "speed": self.trajectory.speed,
            "duration": self.duration,
            "update_rate": self.update_rate,
            "background_start": self.background_start,
            "spawn_time": self.spawn_time,
            "motion_start": self.start_time,
            "motion_end": self.end_time,
            "completed": self.finished,
            "scan_count": len(self.scan_ranges),
            "command_count": self.command_count,
            "scan_params": self.scan_params,
            "lidar_translation": [0.004, 0.0, 0.139],
            "lidar_yaw": math.pi / 2
        }

        with open(self.output_dir / "metadata.json", "w") as file:
            json.dump(metadata, file, indent=4)

        self.get_logger().info(f"Saved {len(self.scan_ranges)} LiDAR scans to {self.output_dir}")

    def cleanup(self):
        """Remove the experimental object from Gazebo."""
        if not self.spawned:
            return

        try:
            self.scenario.remove(self.object_name)
            self.spawned = False
            self.get_logger().info(f"Removed {self.object_name}")

        except Exception as exc:
            self.get_logger().warning(f"Object cleanup failed: {exc}")


def main():
    rclpy.init()
    node = ObjectMotionTest()

    startup_deadline = time.monotonic() + 180.0

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)

            if node.start_time is None and time.monotonic() > startup_deadline:
                raise RuntimeError("Timed out during experiment initialization.")

    except KeyboardInterrupt:
        pass

    finally:
        try:
            node.save_data()
        finally:
            node.cleanup()
            node.destroy_node()

            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()