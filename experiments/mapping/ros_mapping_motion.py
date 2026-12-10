"""Execute a repeatable motion sequence for mapping diagnostics."""

import math
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import LaserScan
from robotics.docking import ensure_undocked


class MappingMotion(Node):
    def __init__(self):
        super().__init__("mapping_motion")
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)

        self.start = None
        self.last_scan = None
        self.clearance = None
        self.finished = False
        self.previous_phase = None

    def scan_callback(self, msg):
        """Measure forward obstacle clearance."""
        distances = []

        for i, distance in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment + math.pi / 2
            angle = math.atan2(math.sin(angle), math.cos(angle))

            if abs(angle) < 0.5 and distance >= msg.range_min:
                distances.append(min(distance, msg.range_max))

        self.clearance = min(distances) if distances else None
        self.last_scan = self.get_clock().now()

    def publish(self, v=0.0, omega=0.0):
        """Publish a velocity command."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x = float(v)
        msg.twist.angular.z = float(omega)

        self.publisher.publish(msg)

    def step(self):
        """Execute the next stage of the movement experiment."""
        now = self.get_clock().now()

        if self.finished:
            self.publish()
            return

        # wait for valid lidar measurements
        if self.last_scan is None or self.clearance is None or (now - self.last_scan).nanoseconds > 500_000_000:
            self.publish()

            if self.start is not None:
                self.finished = True
                self.get_logger().warning("Motion aborted: stale or missing LiDAR data.")

            return

        if self.start is None:
            self.start = now

        elapsed = (now - self.start).nanoseconds / 1e9

        # remain stationary to generate an initial occupancy map
        if elapsed < 10:
            phase = "stationary"
            v, omega = 0.0, 0.0

        # drive forward approximately 1.5 meters
        elif elapsed < 25:
            phase = "forward"
            v, omega = 0.10, 0.0

        # rotate approximately 90 degrees
        elif elapsed < 35:
            phase = "rotation"
            v, omega = 0.0, math.pi / 20

        # drive forward approximately 1.5 meters
        elif elapsed < 50:
            phase = "forward_after_rotation"
            v, omega = 0.10, 0.0

        else:
            self.publish()
            self.finished = True
            self.get_logger().info("Mapping motion complete. Robot stopped.")
            return

        if phase != self.previous_phase:
            self.get_logger().info(f"Motion phase: {phase}")
            self.previous_phase = phase

        # prevent forward movement into nearby obstacles
        if v > 0 and self.clearance < 0.65:
            self.publish()
            self.finished = True
            self.get_logger().warning("Motion aborted: obstacle within 0.65 m.")
            return

        self.publish(v, omega)


def main():
    rclpy.init()
    node = MappingMotion()

    try:
        ensure_undocked(node)
        node.create_timer(0.1, node.step)

        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.publish()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()