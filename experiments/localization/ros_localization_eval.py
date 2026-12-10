"""Compare mapping poses and wheel odometry against simulator ground truth."""

import csv
import json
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
    return pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation)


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
    """Transform a trajectory into a reference coordinate frame."""
    yaw_offset = normalize_angle(initial_truth[2] - initial[2])
    dx, dy = pose[0] - initial[0], pose[1] - initial[1]
    x, y = rotate(dx, dy, yaw_offset)
    return initial_truth[0] + x, initial_truth[1] + y, normalize_angle(pose[2] + yaw_offset)


class LocalizationEvaluator(Node):
    """Evaluate mapping poses and odometry using synchronized simulator poses."""

    def __init__(self):
        super().__init__("localization_evaluator")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.pose_mode = self.declare_parameter("pose_mode", "custom_slam").value

        if self.pose_mode not in ("ground_truth", "odometry", "custom_slam"):
            raise ValueError(f"Invalid pose_mode: {self.pose_mode}")

        self.pose_label = {
            "ground_truth": "Ground truth mapping",
            "odometry": "Odometry mapping",
            "custom_slam": "Custom SLAM"
        }[self.pose_mode]

        self.truth_history = deque(maxlen=3000)
        self.odom_history = deque(maxlen=3000)
        self.pending_slam = deque(maxlen=300)
        self.records = []
        self.initial = None
        self.previous_rpe = None
        self.rpe_interval = 2.0
        self.time_tolerance = 0.05
        self.last_rpe = None

        self.output_dir = Path(__file__).resolve().parents[2] / "data" / "processed" / "localization" / self.pose_mode
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "trajectory.csv"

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

        self.get_logger().info(f"Localization evaluation mode: {self.pose_mode}")
        self.get_logger().info(f"Trajectory output: {self.csv_path}")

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
        """Queue mapping poses until matching measurements are available."""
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
        """Process mapping poses once ground truth and odometry are available."""
        if not self.truth_history or not self.odom_history:
            return

        remaining = deque(maxlen=300)

        while self.pending_slam:
            timestamp, slam = self.pending_slam.popleft()

            # wait until both pose streams have reached the mapping timestamp
            if min(self.truth_history[-1][0], self.odom_history[-1][0]) < timestamp:
                remaining.append((timestamp, slam))
                remaining.extend(self.pending_slam)
                break

            truth_sample = self.nearest(self.truth_history, timestamp)
            odom_sample = self.nearest(self.odom_history, timestamp)

            if truth_sample is not None and odom_sample is not None:
                self.record_sample(timestamp, truth_sample, odom_sample, slam)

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
            rpe_text = "Not yet calculated" if self.last_rpe is None else f"Odom {self.last_rpe[0]:.3f} m | {self.pose_label} {self.last_rpe[1]:.3f} m"

            self.get_logger().info(
                f"Samples: {len(self.records)} | "
                f"ATE: Odom {odom_ate:.3f} m, {self.pose_label} {slam_ate:.3f} m | "
                f"RPE: {rpe_text}"
            )

    def save_results(self):
        """Save accuracy summaries and trajectory plots."""
        if not self.records:
            self.get_logger().warning("No synchronized samples collected.")
            return

        times = np.array([r["sim_time"] for r in self.records])
        times -= times[0]

        # report localization errors
        for metric in ["ate", "rpe"]:
            for source in ["odom", "slam"]:
                values = np.array([r[f"{source}_{metric}_m"] for r in self.records])
                valid = values[np.isfinite(values)]

                if len(valid):
                    rmse = np.sqrt(np.mean(valid ** 2))
                    label = self.pose_label if source == "slam" else "Odometry"
                    self.get_logger().info(f"{label} {metric.upper()} RMSE: {rmse:.3f} m")

        # plot aligned trajectories
        plt.figure(figsize=(8, 7))
        plt.plot([r["truth_x"] for r in self.records], [r["truth_y"] for r in self.records], label="Ground truth")
        plt.plot([r["aligned_odom_x"] for r in self.records], [r["aligned_odom_y"] for r in self.records], "--", label="Wheel odometry")
        plt.plot([r["aligned_slam_x"] for r in self.records], [r["aligned_slam_y"] for r in self.records], ":", label=self.pose_label)
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Robot Trajectory Comparison")
        plt.axis("equal")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.output_dir / "trajectory.png", dpi=150)
        plt.close()

        # plot absolute and relative localization errors
        for metric, title in [("ate", "Absolute Trajectory Error"), ("rpe", "Relative Pose Error")]:
            plt.figure(figsize=(8, 5))
            plt.plot(times, [r[f"odom_{metric}_m"] for r in self.records], label="Wheel odometry")
            plt.plot(times, [r[f"slam_{metric}_m"] for r in self.records], label=self.pose_label)
            plt.xlabel("Simulation time elapsed (s)")
            plt.ylabel("Translation error (m)")
            plt.title(title)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(self.output_dir / f"{metric}.png", dpi=150)
            plt.close()

        self.save_metrics_and_overlay()
        self.get_logger().info(f"Evaluation saved to {self.output_dir}")

    def save_metrics_and_overlay(self):
        """Save numerical metrics and trajectories in the native map frame."""

        def rmse(key):
            values = np.asarray([r[key] for r in self.records], dtype=float)
            values = values[np.isfinite(values)]
            return float(np.sqrt(np.mean(values ** 2))) if values.size else None

        truth = np.array([[r["truth_x"], r["truth_y"]] for r in self.records])

        metrics = {
            "pose_mode": self.pose_mode,
            "matched_samples": len(self.records),
            "sampled_distance_m": float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()),
            "sample_duration_s": self.records[-1]["sim_time"] - self.records[0]["sim_time"]
        }

        for source, label in [("odom", "wheel_odometry"), ("slam", "mapping_pose")]:
            metrics[label] = {
                "position_rmse_m": rmse(f"{source}_ate_m"),
                "heading_rmse_deg": rmse(f"{source}_heading_error_deg"),
                "relative_position_rmse_m": rmse(f"{source}_rpe_m"),
                "relative_heading_rmse_deg": rmse(f"{source}_rpe_rotation_deg")
            }

        map_path = self.output_dir / "map.npz"

        if map_path.exists():
            with np.load(map_path) as data:
                grid = data["grid"]
                resolution = float(data["resolution"])
                x0, y0 = data["origin"]
                metrics["scans_processed"] = int(data["scan_count"])

            metrics["explored_area_m2"] = float(np.count_nonzero(grid != -1) * resolution ** 2)

            # transform reference trajectories into the mapping coordinate frame
            first = self.initial

            truth_native = np.array([
                align_pose((r["truth_x"], r["truth_y"], r["truth_yaw"]), first["truth"], first["slam"])
                for r in self.records
            ])

            odom_native = np.array([
                align_pose((r["odom_x"], r["odom_y"], r["odom_yaw"]), first["odom"], first["slam"])
                for r in self.records
            ])

            mapping = np.array([[r["slam_x"], r["slam_y"]] for r in self.records])

            # unknown is gray, free is white, occupied is black
            image = np.where(grid == -1, 0.5, np.where(grid == 0, 1.0, 0.0))

            fig, ax = plt.subplots(figsize=(9, 8))

            ax.imshow(
                image, origin="lower", cmap="gray", vmin=0, vmax=1,
                extent=(x0, x0 + grid.shape[1] * resolution, y0, y0 + grid.shape[0] * resolution)
            )

            trajectories = [
                (truth_native, "Ground truth", "-"),
                (odom_native, "Wheel odometry", "--"),
                (mapping, self.pose_label, ":")
            ]

            for points, label, style in trajectories:
                ax.plot(points[:, 0], points[:, 1], style, label=label, linewidth=1.8)

            # crop the visualization to the explored map and trajectories
            rows, cols = np.where(grid != -1)

            if rows.size:
                points = np.vstack((truth_native[:, :2], odom_native[:, :2], mapping))

                ax.set_xlim(
                    min(x0 + cols.min() * resolution, points[:, 0].min()) - 0.5,
                    max(x0 + (cols.max() + 1) * resolution, points[:, 0].max()) + 0.5
                )

                ax.set_ylim(
                    min(y0 + rows.min() * resolution, points[:, 1].min()) - 0.5,
                    max(y0 + (rows.max() + 1) * resolution, points[:, 1].max()) + 0.5
                )

            ax.set(xlabel="X (m)", ylabel="Y (m)", title=f"{self.pose_label}: Occupancy Map and Trajectories", aspect="equal")
            ax.legend()
            fig.tight_layout()
            fig.savefig(self.output_dir / "map_trajectory.png", dpi=150)
            plt.close(fig)

        else:
            self.get_logger().warning("Map not found. Stop the mapping node before the evaluator to generate the overlay.")

        with open(self.output_dir / "metrics.json", "w") as file:
            json.dump(metrics, file, indent=2, allow_nan=False)

    def close(self):
        """Save the results and close the CSV file."""
        try:
            self.save_results()
        finally:
            self.file.close()


def main():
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