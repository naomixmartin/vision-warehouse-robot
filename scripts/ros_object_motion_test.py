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
    """Record sensor data during simulator-controlled object motion."""

    def __init__(self):
        super().__init__("object_motion_test")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.scenario = ObjectScenario()
        self.object_name = f"tracking_box_{uuid.uuid4().hex[:8]}"
        self.box_size = (0.3, 0.3, 0.5)

        self.trajectory = LinearTrajectory(start=(1.5, 0.0, 0.25), end=(3.0, 0.0, 0.25), speed=0.3)

        self.duration = 20.0
        self.background_duration = 2.0
        self.settle_duration = 1.0
        self.final_record_duration = 0.5

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = Path(__file__).resolve().parents[1]
        self.output_dir = root / "data" / "processed" / "object_motion_test" / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=False)

        self.spawn_requested = False
        self.spawned = False
        self.finished = False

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
        self.robot_poses = []
        self.odometry = []
        self.scan_params = None

        self.scan_sub = self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)
        self.pose_sub = self.create_subscription(Odometry, "/sim_ground_truth_pose", self.pose_callback, qos_profile_sensor_data)
        self.odom_sub = self.create_subscription(Odometry, "/odom", self.odom_callback, qos_profile_sensor_data)
        self.timer = self.create_timer(0.1, self.update)

        self.get_logger().info("Waiting for simulation clock and LiDAR...")
        self.get_logger().info(f"Output directory: {self.output_dir}")

    def now(self):
        """Return current simulation time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def stamp_time(self, stamp):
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

    def pose_row(self, msg):
        """Convert an odometry message into a timestamped pose."""
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation

        return [self.stamp_time(msg.header.stamp), position.x, position.y, position.z, orientation.x, orientation.y, orientation.z, orientation.w]

    def pose_callback(self, msg):
        """Record simulator ground truth robot poses."""
        self.robot_poses.append(self.pose_row(msg))

    def odom_callback(self, msg):
        """Record estimated robot poses from wheel odometry."""
        self.odometry.append(self.pose_row(msg))

    def measure_forward_range(self):
        """Measure the closest valid return in the forward direction."""
        if self.latest_scan is None:
            return float("nan")

        scan = self.latest_scan
        ranges = np.asarray(scan.ranges)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment

        # the lidar is rotated 90 degrees relative to the robot
        forward = np.abs(angles + math.pi / 2) <= math.radians(3.0)
        valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max) & forward

        return float(np.min(ranges[valid])) if np.any(valid) else float("nan")

    def read_status(self):
        """Read the simulator-side trajectory status."""
        path = self.output_dir / "trajectory_status.json"

        if not path.exists():
            return None

        return json.loads(path.read_text())

    def update(self):
        """Manage background recording, spawning, and experiment completion."""
        if self.finished:
            return

        now = self.now()

        if now <= 0 or self.latest_scan is None:
            return

        if self.background_start is None:
            self.background_start = now
            self.get_logger().info("Recording static background.")
            return

        if not self.spawned:
            if now - self.background_start < self.background_duration:
                return

            self.spawn_requested = True
            self.scenario.spawn_box(name=self.object_name, position=self.trajectory.start, size=self.box_size, trajectory=self.trajectory, duration=self.duration, settle_duration=self.settle_duration, output_dir=self.output_dir)

            self.spawned = True
            self.get_logger().info(f"Spawned {self.object_name} with trajectory plugin")
            return

        status = self.read_status()

        if status is None:
            return

        self.spawn_time = status["spawn_time"]
        self.command_count = status["command_count"]

        if self.start_time is None:
            self.start_time = status["motion_start"]
            self.get_logger().info(f"Plugin initialized | motion start={self.start_time:.3f}s")

        elapsed = now - self.start_time

        if elapsed >= 0 and elapsed - self.last_log_time >= 1.0:
            self.get_logger().info(f"t={elapsed:.2f}s | LiDAR range={self.measure_forward_range():.3f}m")
            self.last_log_time = elapsed

        if status["completed"]:
            self.end_time = status["motion_end"]

            if now >= self.end_time + self.final_record_duration and self.latest_scan_time >= self.end_time:
                self.finished = True
                self.timer.cancel()
                self.get_logger().info(f"Experiment complete | duration={self.end_time - self.start_time:.2f}s | commands recorded={self.command_count}")

    def scan_phases(self):
        """Classify scans using simulator-side experiment timestamps."""
        phases = []

        for timestamp in self.scan_times:
            if self.spawn_time is None or timestamp < self.spawn_time:
                phases.append("background")
            elif self.start_time is None or timestamp < self.start_time:
                phases.append("settling")
            elif self.end_time is None or timestamp <= self.end_time:
                phases.append("motion")
            else:
                phases.append("finished")

        return np.asarray(phases)

    def save_poses(self, filename, rows):
        """Save timestamped robot pose measurements."""
        with open(self.output_dir / filename, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"])
            writer.writerows(rows)

    def save_data(self):
        """Save recorded sensor data and experiment metadata."""
        status = self.read_status()

        if status is not None:
            self.spawn_time = status["spawn_time"]
            self.start_time = status["motion_start"]
            self.end_time = status["motion_end"]
            self.command_count = status["command_count"]

        if not self.scan_ranges:
            self.get_logger().warning("No LiDAR scans recorded.")
            return

        np.savez_compressed(self.output_dir / "lidar_scans.npz", ranges=np.stack(self.scan_ranges), timestamps=np.asarray(self.scan_times), phases=self.scan_phases(), angle_min=self.scan_params["angle_min"], angle_max=self.scan_params["angle_max"], angle_increment=self.scan_params["angle_increment"], range_min=self.scan_params["range_min"], range_max=self.scan_params["range_max"])

        commands_path = self.output_dir / "object_commands.csv"

        if not commands_path.exists():
            with open(commands_path, "w", newline="") as file:
                csv.writer(file).writerow(["request_time", "response_time", "x", "y", "z"])

        self.save_poses("robot_pose.csv", self.robot_poses)
        self.save_poses("odometry.csv", self.odometry)

        metadata = {
            "object_name": self.object_name,
            "box_size": self.box_size,
            "trajectory_start": self.trajectory.start,
            "trajectory_end": self.trajectory.end,
            "speed": self.trajectory.speed,
            "duration": self.duration,
            "motion_controller": "gazebo_python_plugin",
            "command_record_rate": 50.0,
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
        if not self.spawn_requested:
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

    startup_deadline = time.monotonic() + 300.0
    last_sim_time = 0.0
    last_progress = time.monotonic()

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)

            now = node.now()

            if now > last_sim_time:
                last_sim_time = now
                last_progress = time.monotonic()

            if node.start_time is None and time.monotonic() > startup_deadline:
                raise RuntimeError("Timed out waiting for experiment initialization.")

            if time.monotonic() - last_progress > 120.0:
                raise RuntimeError("Simulation clock stopped progressing.")

            if node.start_time is not None and now > node.start_time + node.duration + 10.0 and not node.finished:
                raise RuntimeError("Trajectory plugin or final sensor recording failed to complete.")

    except KeyboardInterrupt:
        pass

    finally:
        node.timer.cancel()

        try:
            node.cleanup()
        finally:
            try:
                node.save_data()
            finally:
                node.destroy_node()

                if rclpy.ok():
                    rclpy.shutdown()


if __name__ == "__main__":
    main()