import math
import time
import uuid
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from robotics.object_scenario import ObjectScenario, LinearTrajectory


class ObjectMotionTest(Node):
    """Verify scripted object motion using LiDAR measurements."""

    def __init__(self):
        super().__init__("object_motion_test")

        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.scenario = ObjectScenario()
        self.object_name = f"tracking_box_{uuid.uuid4().hex[:8]}"

        self.trajectory = LinearTrajectory(start=(1.5, 0.0, 0.25), end=(3.0, 0.0, 0.25), speed=0.3)

        self.duration = 20.0
        self.update_rate = 10.0
        self.settle_duration = 1.0

        self.spawned = False
        self.spawn_time = None
        self.start_time = None
        self.latest_scan = None
        self.latest_scan_time = None
        self.last_log_time = -1.0
        self.command_count = 0
        self.finished = False

        self.scan_sub = self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)
        self.timer = self.create_timer(1.0 / self.update_rate, self.update)

        self.get_logger().info("Waiting for simulation clock and LiDAR...")

    def scan_callback(self, msg):
        """Store the latest timestamped LiDAR scan."""
        self.latest_scan = msg
        self.latest_scan_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def measure_forward_range(self):
        """Measure the closest valid return near the robot's forward direction."""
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

        if not np.any(valid):
            return float("nan")

        return float(np.min(ranges[valid]))

    def update(self):
        """Spawn the object and execute its scripted trajectory."""
        if self.finished:
            return

        now = self.get_clock().now().nanoseconds * 1e-9

        if now <= 0 or self.latest_scan is None:
            return

        # spawn the experimental object
        if not self.spawned:
            self.scenario.spawn_box(name=self.object_name, position=self.trajectory.start, size=(0.3, 0.3, 0.5), color=(1.0, 0.0, 0.0, 1.0))

            self.spawned = True
            self.spawn_time = now

            self.get_logger().info(f"Spawned {self.object_name} at {self.trajectory.start}")
            return

        # allow the sensor to observe the initial object position
        if self.start_time is None:
            if now - self.spawn_time < self.settle_duration:
                return

            if self.latest_scan_time <= self.spawn_time + self.settle_duration:
                return

            self.start_time = now
            initial_range = self.measure_forward_range()

            self.get_logger().info(f"Initial LiDAR range={initial_range:.3f}m")
            self.get_logger().info("Starting continuous object motion.")
            return

        elapsed = now - self.start_time

        # terminate after two complete round trips
        if elapsed >= self.duration:
            self.scenario.set_pose(self.object_name, self.trajectory.start)
            self.finished = True
            self.timer.cancel()

            effective_rate = self.command_count / elapsed

            self.get_logger().info(
                f"Experiment complete | duration={elapsed:.2f}s | "
                f"commands={self.command_count} | update rate={effective_rate:.2f} Hz"
            )
            return

        # calculate and command the next object position
        position = self.trajectory.position(elapsed)
        self.scenario.set_pose(self.object_name, position)
        self.command_count += 1

        # log approximately once per simulation second
        if elapsed - self.last_log_time >= 1.0:
            measured_range = self.measure_forward_range()
            scan_age = now - self.latest_scan_time

            self.get_logger().info(
                f"t={elapsed:.2f}s | commanded x={position[0]:.3f}m | "
                f"LiDAR range={measured_range:.3f}m | scan age={scan_age:.3f}s"
            )

            self.last_log_time = elapsed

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

    startup_deadline = time.monotonic() + 60.0

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)

            if node.start_time is None and time.monotonic() > startup_deadline:
                raise RuntimeError("Timed out during experiment initialization.")

    except KeyboardInterrupt:
        pass

    finally:
        node.cleanup()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()