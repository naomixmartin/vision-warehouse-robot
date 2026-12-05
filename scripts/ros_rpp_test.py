import math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from robotics.path_following import RegulatedPurePursuit


class RPPTestNode(Node):
    """
    Test RPP control using live TurtleBot odometry and LiDAR.
    """

    def __init__(self):
        super().__init__("rpp_test")

        self.controller = RegulatedPurePursuit(
            lookahead_distance=0.25,
            max_speed=0.10,
            goal_tolerance=0.05
        )

        self.pose = None
        self.start_pose = None
        self.start_time = None
        self.last_odom_time = None
        self.last_scan_time = None
        self.front_clearance = None
        self.finished = False
        self.started = False

        self.cmd_pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)

        self.create_subscription(Odometry, "/odom", self.odom_callback, qos_profile_sensor_data)

        self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)

        self.create_timer(0.1, self.control_loop)
        self.get_logger().info("Waiting for odometry and LiDAR...")

    def odom_callback(self, msg):
        """Extract the robot's planar position and orientation."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))

        self.pose = (p.x, p.y, yaw)
        self.last_odom_time = self.get_clock().now()

    def scan_callback(self, msg):
        """Measure obstacle distance in the forward LiDAR sector."""
        angle = msg.angle_min
        distances = []

        for distance in msg.ranges:
            if (abs(angle) < 0.4 and math.isfinite(distance) and msg.range_min <= distance <= msg.range_max):
                distances.append(distance)

            angle += msg.angle_increment

        self.front_clearance = min(distances) if distances else None
        self.last_scan_time = self.get_clock().now()

    def publish_velocity(self, v, omega):
        """Publish stamped differential-drive velocity commands."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x = float(v)
        msg.twist.angular.z = float(omega)
        self.cmd_pub.publish(msg)

    def stop(self, status):
        """Stop the robot and report its final displacement."""
        self.publish_velocity(0.0, 0.0)

        distance = math.hypot(self.pose[0] - self.start_pose[0], self.pose[1] - self.start_pose[1])

        elapsed = (self.get_clock().now() - self.start_time).nanoseconds / 1e9

        self.get_logger().info(f"Status: {status}")
        self.get_logger().info(f"Displacement: {distance:.3f} m")
        self.get_logger().info(f"Simulated elapsed time: {elapsed:.2f} s")
        self.finished = True

    def control_loop(self):
        """Update RPP using simulation time and live sensor data."""
        if self.finished:
            return

        now = self.get_clock().now()

        if (self.pose is None or self.last_scan_time is None or now.nanoseconds == 0):
            self.publish_velocity(0.0, 0.0)
            return

        # stop if sensor readings become stale
        if ((now - self.last_odom_time).nanoseconds > 1e9 or (now - self.last_scan_time).nanoseconds > 1e9):
            self.publish_velocity(0.0, 0.0)
            return

        # do not move without a valid forward lidar measurement
        if self.front_clearance is None:
            self.publish_velocity(0.0, 0.0)
            return

        if not self.started:
            x, y, yaw = self.pose
            goal = (x + 0.25 * math.cos(yaw), y + 0.25 * math.sin(yaw))

            self.controller.set_path([(x, y), goal])
            self.start_pose = self.pose
            self.start_time = now
            self.started = True

            self.get_logger().info(f"Start: ({x:.3f}, {y:.3f}), yaw={yaw:.3f}")
            self.get_logger().info(f"Goal: ({goal[0]:.3f}, {goal[1]:.3f})")

        # independent lidar safety stop
        if self.front_clearance < 0.65:
            self.stop("obstacle_too_close")
            return

        # this initial test uses a short locally verified route
        def no_known_collision(x, y):
            return False

        v, omega = self.controller.compute_command(self.pose, no_known_collision)

        if self.controller.status == "goal_reached":
            self.stop("goal_reached")
            return

        if self.controller.status == "collision_blocked":
            self.stop("collision_blocked")
            return

        self.publish_velocity(v, omega)


def main():
    """Run the ROS 2 RPP test and stop safely on exit."""
    rclpy.init()
    node = RPPTestNode()

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_velocity(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
