
"""Evaluate custom SLAM trajectory accuracy against Gazebo ground truth."""

import csv
import math
import threading
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GazeboNode
from rclpy.node import Node
from rclpy.parameter import Parameter


def normalize_angle(angle):
    """Normalize an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q):
    """Extract yaw from a quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def rotate(x, y, angle):
    """Rotate a two-dimensional vector."""
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def relative_motion(start, end):
    """Express movement between two poses in the starting pose's frame."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    x, y = rotate(dx, dy, -start[2])
    return x, y, normalize_angle(end[2] - start[2])


class LocalizationEvaluator(Node):
    """Measure absolute and relative localization errors against Gazebo."""

    def __init__(self):
        super().__init__("localization_evaluator")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.ground_truth = deque(maxlen=1000)
        self.lock = threading.Lock()
        self.initial_slam = None
        self.initial_truth = None
        self.previous_rpe_sample = None
        self.rpe_interval = 2.0
        self.max_time_difference = 0.3
        self.records = []

        self.output_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / "localization_eval.csv"

        self.file = open(self.output_path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            "sim_time", "slam_x", "slam_y", "slam_yaw",
            "truth_x", "truth_y", "truth_yaw",
            "aligned_truth_x", "aligned_truth_y",
            "ate_position_m", "ate_heading_deg",
            "rpe_translation_m", "rpe_rotation_deg",
            "rpe_interval_s", "time_difference_s"
        ])
        self.file.flush()

        self.gz_node = GazeboNode()
        self.topic = "/world/warehouse/dynamic_pose/info"

        if not self.gz_node.subscribe(Pose_V, self.topic, self.gazebo_callback):
            raise RuntimeError(f"Could not subscribe to {self.topic}")

        self.create_subscription(PoseStamped, "/custom_pose", self.slam_callback, 10)
        self.get_logger().info(f"Localization evaluation started. Saving to {self.output_path}")

    def gazebo_callback(self, msg):
        """Collect the TurtleBot's named ground-truth model pose."""
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nsec * 1e-9

        # fall back to the ros simulation clock if gazebo omits its timestamp
        if timestamp <= 0:
            timestamp = self.get_clock().now().nanoseconds * 1e-9

        if timestamp <= 0:
            return

        for pose in msg.pose:
            if pose.name != "turtlebot4":
                continue

            value = (pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation))

            with self.lock:
                self.ground_truth.append((timestamp, value))
            break

    def slam_callback(self, msg):
        """Match poses and calculate absolute and relative errors."""
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nanosec * 1e-9

        if timestamp <= 0:
            return

        p, q = msg.pose.position, msg.pose.orientation
        slam = (p.x, p.y, yaw_from_quaternion(q))

        with self.lock:
            if not self.ground_truth:
                return
            gt_time, truth = min(self.ground_truth, key=lambda item: abs(item[0] - timestamp))

        time_difference = abs(gt_time - timestamp)

        if time_difference > self.max_time_difference:
            return

        if self.initial_slam is None:
            self.initial_slam = slam
            self.initial_truth = truth

        # align the initial ground-truth pose to the initial slam pose
        yaw_offset = normalize_angle(self.initial_slam[2] - self.initial_truth[2])
        dx = truth[0] - self.initial_truth[0]
        dy = truth[1] - self.initial_truth[1]
        aligned_dx, aligned_dy = rotate(dx, dy, yaw_offset)
        aligned_x = self.initial_slam[0] + aligned_dx
        aligned_y = self.initial_slam[1] + aligned_dy

        # absolute trajectory error after initial-pose alignment
        ate_position = math.hypot(slam[0] - aligned_x, slam[1] - aligned_y)
        ate_heading = math.degrees(normalize_angle(slam[2] - truth[2] - yaw_offset))

        # relative pose error over approximately two simulated seconds
        rpe_translation = math.nan
        rpe_rotation = math.nan
        rpe_duration = math.nan

        if self.previous_rpe_sample is None:
            self.previous_rpe_sample = (timestamp, slam, truth)
        else:
            previous_time, previous_slam, previous_truth = self.previous_rpe_sample

            if timestamp - previous_time >= self.rpe_interval:
                slam_delta = relative_motion(previous_slam, slam)
                truth_delta = relative_motion(previous_truth, truth)

                rpe_translation = math.hypot(slam_delta[0] - truth_delta[0], slam_delta[1] - truth_delta[1])
                rpe_rotation = math.degrees(normalize_angle(slam_delta[2] - truth_delta[2]))
                rpe_duration = timestamp - previous_time
                self.previous_rpe_sample = (timestamp, slam, truth)

        record = {
            "sim_time": timestamp,
            "slam_x": slam[0], "slam_y": slam[1], "slam_yaw": slam[2],
            "truth_x": truth[0], "truth_y": truth[1], "truth_yaw": truth[2],
            "aligned_truth_x": aligned_x, "aligned_truth_y": aligned_y,
            "ate_position_m": ate_position, "ate_heading_deg": ate_heading,
            "rpe_translation_m": rpe_translation, "rpe_rotation_deg": rpe_rotation,
            "rpe_interval_s": rpe_duration, "time_difference_s": time_difference
        }

        self.records.append(record)
        self.writer.writerow(record.values())
        self.file.flush()

        if len(self.records) % 5 == 0:
            self.get_logger().info(
                f"Samples: {len(self.records)} | ATE: {ate_position:.3f} m | "
                f"Heading: {ate_heading:.2f} deg | RPE: {rpe_translation:.3f} m"
            )

    def save_results(self):
        """Save accuracy summaries and trajectory visualizations."""
        if not self.records:
            self.get_logger().warning("No matched poses collected.")
            return

        timestamps = np.array([r["sim_time"] for r in self.records])
        times = timestamps - timestamps[0]
        ate = np.array([r["ate_position_m"] for r in self.records])
        rpe = np.array([r["rpe_translation_m"] for r in self.records])
        valid_rpe = rpe[np.isfinite(rpe)]

        ate_rmse = float(np.sqrt(np.mean(ate ** 2)))
        self.get_logger().info(f"ATE RMSE: {ate_rmse:.3f} m")

        if len(valid_rpe):
            rpe_rmse = float(np.sqrt(np.mean(valid_rpe ** 2)))
            self.get_logger().info(f"RPE translation RMSE: {rpe_rmse:.3f} m")

        # compare the estimated and aligned ground-truth trajectories
        plt.figure(figsize=(8, 7))
        plt.plot([r["slam_x"] for r in self.records], [r["slam_y"] for r in self.records], label="Custom SLAM")
        plt.plot([r["aligned_truth_x"] for r in self.records], [r["aligned_truth_y"] for r in self.records], label="Gazebo ground truth")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("SLAM vs. Ground-Truth Trajectory")
        plt.axis("equal")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.output_dir / "localization_trajectory.png", dpi=150)
        plt.close()

        # plot position errors over simulation time
        plt.figure(figsize=(8, 5))
        plt.plot(times, ate, label="ATE position error")
        plt.plot(times, rpe, label="RPE translation error")
        plt.xlabel("Simulation time elapsed (s)")
        plt.ylabel("Error (m)")
        plt.title("Localization Error Over Time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.output_dir / "localization_errors.png", dpi=150)
        plt.close()

        self.get_logger().info(f"Evaluation files saved to {self.output_dir}")

    def close(self):
        """Save visualizations and close the CSV file."""
        try:
            self.save_results()
        finally:
            self.file.close()


def main():
    """Run localization evaluation without modifying SLAM or navigation."""
    rclpy.init()
    node = LocalizationEvaluator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.close()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
