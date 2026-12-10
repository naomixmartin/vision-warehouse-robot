"""Evaluate individual scan-matching corrections against ground truth."""

import csv
import math
from collections import deque

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

from scripts.ros_slam import ROSSLAM


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def relative_pose(pose, initial):
    """Express a pose relative to its initial coordinate frame."""
    dx, dy = pose[0] - initial[0], pose[1] - initial[1]
    c, s = math.cos(initial[2]), math.sin(initial[2])
    return c * dx + s * dy, -s * dx + c * dy, normalize_angle(pose[2] - initial[2])


def pose_error(pose, truth):
    """Calculate absolute position and heading errors."""
    position_error = math.hypot(pose[0] - truth[0], pose[1] - truth[1])
    heading_error = abs(math.degrees(normalize_angle(pose[2] - truth[2])))
    return position_error, heading_error


class ScanMatchingEvaluator(ROSSLAM):
    def __init__(self):
        super().__init__()

        if self.pose_mode != "custom_slam":
            raise ValueError("Scan matching evaluation requires custom_slam mode.")

        self.truth_history = deque(maxlen=3000)
        self.pending_evaluations = deque()
        self.initial_truth = None
        self.truth_tolerance = 0.1
        self.records = []
        self.skipped = 0

        self.csv_path = self.save_dir / "scan_matching_eval.csv"
        self.file = open(self.csv_path, "w", newline="")

        self.fields = [
            "sim_time", "scan", "status", "accepted", "point_count",
            "baseline_score", "best_score", "score_gain", "motion_penalty",
            "best_objective", "correction_m", "correction_deg",
            "truth_x", "truth_y", "truth_yaw",
            "predicted_x", "predicted_y", "predicted_yaw",
            "candidate_x", "candidate_y", "candidate_yaw",
            "corrected_x", "corrected_y", "corrected_yaw",
            "position_before_m", "position_after_m",
            "heading_before_deg", "heading_after_deg",
            "position_improvement_m", "heading_improvement_deg"
        ]

        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()

        self.create_subscription(Odometry, "/sim_ground_truth_pose", self.truth_callback, qos_profile_sensor_data)

        self.get_logger().info("Scan matching evaluation started.")

    def truth_callback(self, msg):
        """Store timestamped ground-truth poses."""
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if timestamp <= 0:
            return

        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

        self.truth_history.append((timestamp, (p.x, p.y, yaw)))
        self.evaluate_pending()

    def truth_at_time(self, timestamp):
        """Interpolate ground truth at the scan timestamp."""
        history = list(self.truth_history)

        for i in range(1, len(history)):
            t0, p0 = history[i - 1]
            t1, p1 = history[i]

            if t0 <= timestamp <= t1 and t1 > t0:
                if max(timestamp - t0, t1 - timestamp) > self.truth_tolerance:
                    return None

                alpha = (timestamp - t0) / (t1 - t0)

                x = p0[0] + alpha * (p1[0] - p0[0])
                y = p0[1] + alpha * (p1[1] - p0[1])
                yaw = normalize_angle(p0[2] + alpha * normalize_angle(p1[2] - p0[2]))

                return x, y, yaw

        return None

    def process_scan(self, msg):
        """Run existing SLAM and collect scan-matching diagnostics."""
        previous_count = self.scan_count

        super().process_scan(msg)

        # ignore scans skipped by the existing slam node
        if self.scan_count == previous_count:
            return

        matcher = self.slam.matcher

        record = {
            "sim_time": self.last_scan_time,
            "scan": self.scan_count,
            "status": matcher.last_status,
            "accepted": matcher.last_accepted,
            "point_count": matcher.last_point_count,
            "baseline_score": matcher.last_baseline_score,
            "best_score": matcher.last_best_score,
            "score_gain": matcher.last_candidate_score_gain,
            "motion_penalty": matcher.last_motion_penalty,
            "best_objective": matcher.last_best_objective,
            "correction_m": matcher.last_correction_m,
            "correction_deg": matcher.last_correction_deg
        }

        self.pending_evaluations.append((
            record,
            tuple(matcher.last_predicted_pose),
            tuple(matcher.last_candidate_pose),
            tuple(matcher.last_corrected_pose)
        ))

        self.evaluate_pending()

    def evaluate_pending(self):
        """Compare predictions and corrections with synchronized ground truth."""
        while self.pending_evaluations and self.truth_history:
            record, predicted, candidate, corrected = self.pending_evaluations[0]
            timestamp = record["sim_time"]

            # wait until ground truth brackets the scan timestamp
            if self.truth_history[-1][0] < timestamp:
                return

            self.pending_evaluations.popleft()
            truth = self.truth_at_time(timestamp)

            if truth is None:
                self.skipped += 1
                continue

            # slam starts at the origin, so align ground truth to that frame
            if self.initial_truth is None:
                if record["scan"] != 1:
                    self.get_logger().error("First scan lacks synchronized ground truth. Restart the experiment.")
                    self.skipped += 1
                    continue

                self.initial_truth = truth

            truth = relative_pose(truth, self.initial_truth)

            pos_before, heading_before = pose_error(predicted, truth)
            pos_after, heading_after = pose_error(corrected, truth)

            for prefix, pose in [("truth", truth), ("predicted", predicted), ("candidate", candidate), ("corrected", corrected)]:
                record[f"{prefix}_x"] = pose[0]
                record[f"{prefix}_y"] = pose[1]
                record[f"{prefix}_yaw"] = pose[2]

            record.update({
                "position_before_m": pos_before,
                "position_after_m": pos_after,
                "heading_before_deg": heading_before,
                "heading_after_deg": heading_after,
                "position_improvement_m": pos_before - pos_after,
                "heading_improvement_deg": heading_before - heading_after
            })

            self.records.append(record)
            self.writer.writerow(record)
            self.file.flush()

            if record["accepted"]:
                self.get_logger().info(
                    f"Correction {record['scan']} | "
                    f"Score gain: {record['score_gain']:.4f} | "
                    f"Position: {pos_before:.3f} -> {pos_after:.3f} m | "
                    f"Heading: {heading_before:.2f} -> {heading_after:.2f} deg"
                )

    def save_summary(self):
        """Summarize whether accepted corrections improve localization."""
        accepted = [r for r in self.records if r["accepted"]]

        self.get_logger().info(f"Evaluated scans: {len(self.records)}")
        self.get_logger().info(f"Skipped evaluations: {self.skipped + len(self.pending_evaluations)}")
        self.get_logger().info(f"Accepted corrections: {len(accepted)}")

        if not accepted:
            return

        for metric, unit, tolerance in [
            ("position", "m", 0.001),
            ("heading", "deg", 0.1)
        ]:
            improvements = np.array([r[f"{metric}_improvement_{unit}"] for r in accepted])

            improved = np.count_nonzero(improvements > tolerance)
            worsened = np.count_nonzero(improvements < -tolerance)
            unchanged = len(improvements) - improved - worsened

            self.get_logger().info(
                f"{metric.capitalize()} | "
                f"Improved: {improved} ({100 * improved / len(accepted):.1f}%) | "
                f"Worsened: {worsened} ({100 * worsened / len(accepted):.1f}%) | "
                f"Unchanged: {unchanged} | "
                f"Mean improvement: {np.mean(improvements):.4f} {unit}"
            )

        self.get_logger().info(f"Diagnostics saved to {self.csv_path}")


def main():
    rclpy.init()
    node = ScanMatchingEvaluator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.save_summary()
            node.main_cleanup()
        finally:
            node.file.close()
            node.destroy_node()

            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()