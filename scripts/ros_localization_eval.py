
"""Evaluate custom SLAM localization against Gazebo ground truth."""

import csv
import math
import threading
from collections import deque
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GazeboNode
from rclpy.node import Node
from rclpy.parameter import Parameter


def normalize_angle(angle):
    """Normalize an angle to the range [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q):
    """Extract yaw from a quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def relative_pose(pose, origin):
    """Express a pose relative to the initial position and heading."""
    dx, dy = pose[0] - origin[0], pose[1] - origin[1]
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return (c * dx + s * dy, -s * dx + c * dy, normalize_angle(pose[2] - origin[2]))


class LocalizationEvaluator(Node):
    """Compare timestamp-matched SLAM and Gazebo robot trajectories."""

    def __init__(self):
        super().__init__("localization_evaluator")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.ground_truth = deque(maxlen=1000)
        self.lock = threading.Lock()
        self.initial_slam = None
        self.initial_truth = None
        self.samples = 0
        self.max_time_difference = 0.3

        self.output_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.output_dir / "localization_eval.csv"
        self.file = open(self.output_path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["sim_time", "slam_x", "slam_y", "slam_yaw", "truth_x", "truth_y", "truth_yaw", "position_error_m", "heading_error_deg", "time_difference_s"])
        self.file.flush()

        self.gz_node = GazeboNode()
        topic = "/world/warehouse/dynamic_pose/info"

        if not self.gz_node.subscribe(Pose_V, topic, self.gazebo_callback):
            raise RuntimeError(f"Could not subscribe to {topic}")

        self.create_subscription(PoseStamped, "/custom_pose", self.slam_callback, 10)
        self.get_logger().info(f"Localization evaluation started. Saving to {self.output_path}")

    def gazebo_callback(self, msg):
        """Collect the named TurtleBot model pose from Gazebo."""
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nsec * 1e-9

        # use the ros simulation clock if gazebo leaves its message stamp empty
        if timestamp <= 0:
            timestamp = self.get_clock().now().nanoseconds * 1e-9

        for pose in msg.pose:
            if pose.name != "turtlebot4":
                continue

            value = (pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation))

            with self.lock:
                self.ground_truth.append((timestamp, value))
            break

    def slam_callback(self, msg):
        """Match a SLAM pose with nearby ground truth and record its error."""
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nanosec * 1e-9
        p, q = msg.pose.position, msg.pose.orientation
        slam_pose = (p.x, p.y, yaw_from_quaternion(q))

        with self.lock:
            if not self.ground_truth:
                return
            gt_time, gt_pose = min(self.ground_truth, key=lambda item: abs(item[0] - timestamp))

        time_difference = abs(gt_time - timestamp)
        if time_difference > self.max_time_difference:
            return

        if self.initial_slam is None:
            self.initial_slam = slam_pose
            self.initial_truth = gt_pose

        slam_relative = relative_pose(slam_pose, self.initial_slam)
        truth_relative = relative_pose(gt_pose, self.initial_truth)

        error = math.hypot(slam_relative[0] - truth_relative[0], slam_relative[1] - truth_relative[1])
        heading_error = math.degrees(normalize_angle(slam_relative[2] - truth_relative[2]))

        self.writer.writerow([timestamp, *slam_pose, *gt_pose, error, heading_error, time_difference])
        self.file.flush()
        self.samples += 1

        if self.samples % 5 == 0:
            self.get_logger().info(f"Samples: {self.samples} | Position error: {error:.3f} m | Heading error: {heading_error:.2f} deg")

    def close(self):
        """Close the evaluation output file."""
        self.file.close()


def main():
    """Run the localization evaluator."""
    rclpy.init()
    node = LocalizationEvaluator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
