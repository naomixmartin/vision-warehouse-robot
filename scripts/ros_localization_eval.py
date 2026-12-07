
"""Compare custom SLAM and wheel odometry against simulator ground truth."""

import csv
import math
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data


def normalize_angle(angle):
    """Normalize an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q):
    """Extract yaw from a quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def timestamp_of(msg):
    """Return the message timestamp in seconds."""
    stamp = msg.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


def pose_of(pose):
    """Extract planar position and heading."""
    return (pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation))


def rotate(x, y, yaw):
    """Rotate a two-dimensional vector."""
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def relative_motion(start, end):
    """Calculate relative motion in the starting pose's frame."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    x, y = rotate(dx, dy, -start[2])
    return x, y, normalize_angle(end[2] - start[2])


def align_pose(pose, initial, initial_truth):
    """Transform a trajectory into the ground-truth frame."""
    yaw_offset = normalize_angle(initial_truth[2] - initial[2])
    dx, dy = pose[0] - initial[0], pose[1] - initial[1]
    x, y = rotate(dx, dy, yaw_offset)
    return (initial_truth[0] + x, initial_truth[1] + y, normalize_angle(pose[2] + yaw_offset))


class LocalizationEvaluator(Node):
    """Evaluate odometry and SLAM using synchronized simulator poses."""

    def __init__(self):
        super().__init__("localization_evaluator")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.truth_history = deque(maxlen=3000)
        self.odom_history = deque(maxlen=3000)
        self.pending_slam = deque(maxlen=300)
        self.records = []
        self.initial = None
        self.previous_rpe = None
        self.rpe_interval = 2.0
        self.time_tolerance = 0.05
        self.last_rpe = None

        self.output_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "localization_eval.csv"

        self.fields = [
            "sim_time", "truth_x", "truth_y", "truth_yaw",
            "odom_x", "odom_y", "odom_yaw",
            "slam_x", "slam_y", "slam_yaw",
            "aligned_odom_x", "aligned_odom_y",
            "aligned_slam_x", "aligned_slam_y",
            "odom_ate_m", "slam_ate_m",
            "odom_heading_error_deg", "slam_heading_error_deg",
            "odom_rpe_m", "slam_rpe_m",
            "odom_rpe_rotation_deg", "slam_rpe_rotation_deg",
            "rpe_interval_s", "truth_time_difference_s", "odom_time_difference_s"
        ]

        self.file = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()
        self.file.flush()

        self.create_subscription(Odometry, "/sim_ground_truth_pose", self.truth_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/custom_pose", self.slam_callback, 10)

        self.get_logger().info(f"Three-way localization evaluation started: {self.csv_path}")

    def truth_callback(self, msg):
        """Store simulator ground-truth poses."""
        timestamp = timestamp_of(msg)
        if timestamp > 0:
            self.truth_history.append((timestamp, pose_of(msg.pose.pose)))
            self.match_pending()

    def odom_callback(self, msg):
        """Store raw wheel-odometry poses."""
        timestamp = timestamp_of(msg)
        if timestamp > 0:
            self.odom_history.append((timestamp, pose_of(msg.pose.pose)))
            self.match_pending()

    def slam_callback(self, msg):
        """Queue SLAM poses until matching measurements are available."""
        timestamp = timestamp_of(msg)
        if timestamp > 0:
            self.pending_slam.append((timestamp, pose_of(msg.pose)))
            self.match_pending()

    def nearest(self, history, timestamp):
        """Find a pose within the allowed simulation-time tolerance."""
        if not history:
            return None

        sample = min(history, key=lambda item: abs(item[0] - timestamp))
        return sample if abs(sample[0] - timestamp) <= self.time_tolerance else None

    def match_pending(self):
        """Process SLAM samples once ground truth and odometry are available."""
        if not self.truth_history or not self.odom_history:
            return

        remaining = deque(maxlen=300)

        while self.pending_slam:
            timestamp, slam = self.pending_slam.popleft()
            truth_sample = self.nearest(self.truth_history, timestamp)
            odom_sample = self.nearest(self.odom_history, timestamp)

            if truth_sample is not None and odom_sample is not None:
                self.record_sample(timestamp, truth_sample, odom_sample, slam)
            elif timestamp >= min(self.truth_history[-1][0], self.odom_history[-1][0]) - 0.3:
                remaining.append((timestamp, slam))

        self.pending_slam = remaining

    def record_sample(self, timestamp, truth_sample, odom_sample, slam):
        """Calculate errors for a synchronized set of robot poses."""
        truth_time, truth = truth_sample
        odom_time, odom = odom_sample

        if self.initial is None:
            self.initial = {"truth": truth, "odom": odom, "slam": slam}

        aligned_odom = align_pose(odom, self.initial["odom"], self.initial["truth"])
        aligned_slam = align_pose(slam, self.initial["slam"], self.initial["truth"])

        odom_ate = math.hypot(aligned_odom[0] - truth[0], aligned_odom[1] - truth[1])
        slam_ate = math.hypot(aligned_slam[0] - truth[0], aligned_slam[1] - truth[1])

        odom_heading = math.degrees(normalize_angle(aligned_odom[2] - truth[2]))
        slam_heading = math.degrees(normalize_angle(aligned_slam[2] - truth[2]))

        odom_rpe = math.nan
        slam_rpe = math.nan
        odom_rpe_rotation = math.nan
        slam_rpe_rotation = math.nan
        rpe_duration = math.nan

        if self.previous_rpe is None:
            self.previous_rpe = (timestamp, truth, odom, slam)
        else:
            previous_time, previous_truth, previous_odom, previous_slam = self.previous_rpe
            rpe_duration = timestamp - previous_time

            if rpe_duration >= self.rpe_interval:
                truth_delta = relative_motion(previous_truth, truth)
                odom_delta = relative_motion(previous_odom, odom)
                slam_delta = relative_motion(previous_slam, slam)

                odom_rpe = math.hypot(odom_delta[0] - truth_delta[0], odom_delta[1] - truth_delta[1])
                slam_rpe = math.hypot(slam_delta[0] - truth_delta[0], slam_delta[1] - truth_delta[1])
                odom_rpe_rotation = math.degrees(normalize_angle(odom_delta[2] - truth_delta[2]))
                slam_rpe_rotation = math.degrees(normalize_angle(slam_delta[2] - truth_delta[2]))

                self.previous_rpe = (timestamp, truth, odom, slam)
                self.last_rpe = (odom_rpe, slam_rpe)
            else:
                rpe_duration = math.nan

        record = {
            "sim_time": timestamp,
            "truth_x": truth[0], "truth_y": truth[1], "truth_yaw": truth[2],
            "odom_x": odom[0], "odom_y": odom[1], "odom_yaw": odom[2],
            "slam_x": slam[0], "slam_y": slam[1], "slam_yaw": slam[2],
            "aligned_odom_x": aligned_odom[0], "aligned_odom_y": aligned_odom[1],
            "aligned_slam_x": aligned_slam[0], "aligned_slam_y": aligned_slam[1],
            "odom_ate_m": odom_ate, "slam_ate_m": slam_ate,
            "odom_heading_error_deg": odom_heading, "slam_heading_error_deg": slam_heading,
            "odom_rpe_m": odom_rpe, "slam_rpe_m": slam_rpe,
            "odom_rpe_rotation_deg": odom_rpe_rotation, "slam_rpe_rotation_deg": slam_rpe_rotation,
            "rpe_interval_s": rpe_duration,
            "truth_time_difference_s": abs(truth_time - timestamp),
            "odom_time_difference_s": abs(odom_time - timestamp)
        }

        self.records.append(record)
        self.writer.writerow(record)
        self.file.flush()

        if len(self.records) % 5 == 0:
            rpe_text = "Not yet calculated" if self.last_rpe is None else f"Odom {self.last_rpe[0]:.3f} m | SLAM {self.last_rpe[1]:.3f} m"
            self.get_logger().info(
                f"Samples: {len(self.records)} | ATE: Odom {odom_ate:.3f} m, SLAM {slam_ate:.3f} m | RPE: {rpe_text}"
            )

    def save_results(self):
        """Save accuracy summaries and trajectory plots."""
        if not self.records:
            self.get_logger().warning("No synchronized samples collected.")
            return

        times = np.array([r["sim_time"] for r in self.records])
        times -= times[0]

        for metric in ["ate", "rpe"]:
            for source in ["odom", "slam"]:
                values = np.array([r[f"{source}_{metric}_m"] for r in self.records])
                valid = values[np.isfinite(values)]

                if len(valid):
                    rmse = np.sqrt(np.mean(valid ** 2))
                    self.get_logger().info(f"{source.upper()} {metric.upper()} RMSE: {rmse:.3f} m")

        plt.figure(figsize=(8, 7))
        plt.plot([r["truth_x"] for r in self.records], [r["truth_y"] for r in self.records], label="Ground truth")
        plt.plot([r["aligned_odom_x"] for r in self.records], [r["aligned_odom_y"] for r in self.records], label="Wheel odometry")
        plt.plot([r["aligned_slam_x"] for r in self.records], [r["aligned_slam_y"] for r in self.records], label="Custom SLAM")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Robot Trajectory Comparison")
        plt.axis("equal")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.output_dir / "localization_trajectory.png", dpi=150)
        plt.close()

        for metric, title in [("ate", "Absolute Trajectory Error"), ("rpe", "Relative Pose Error")]:
            plt.figure(figsize=(8, 5))
            plt.plot(times, [r[f"odom_{metric}_m"] for r in self.records], label="Wheel odometry")
            plt.plot(times, [r[f"slam_{metric}_m"] for r in self.records], label="Custom SLAM")
            plt.xlabel("Simulation time elapsed (s)")
            plt.ylabel("Translation error (m)")
            plt.title(title)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(self.output_dir / f"localization_{metric}.png", dpi=150)
            plt.close()

        self.get_logger().info(f"Evaluation saved to {self.output_dir}")

    def close(self):
        """Save the results and close the CSV file."""
        try:
            self.save_results()
        finally:
            self.file.close()


def main():
    """Run the three-way localization evaluator."""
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
