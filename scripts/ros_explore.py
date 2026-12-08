import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg
from sensor_msgs.msg import LaserScan

from robotics.occupancy_grid import OccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit
from robotics.navigation import NavigationCoordinator
from robotics.exploration import ExplorationCoordinator
from robotics.docking import ensure_undocked


class ROSExplorer(Node):
    """Manage autonomous frontier exploration using live mapping and navigation."""

    def __init__(self):
        super().__init__("ros_explorer")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])

        self.grid = None
        self.exploration = None
        self.pose = None
        self.last_pose_time = None
        self.last_scan_time = None
        self.front_clearance = None
        self.map_updated = False
        self.finished = False
        self.previous_status = None
        self.previous_goal = None

        # obstacle protection
        self.min_clearance = None
        self.lidar_offset = 0.004
        self.stopping_buffer = 0.03
        self.obstacle_timeout = 5.0
        self.obstacle_paused = False
        self.obstacle_start = None

        # progress monitoring
        self.stuck_timeout = 10.0
        self.min_position_progress = 0.05
        self.min_heading_progress = math.radians(10)
        self.progress_pose = None
        self.progress_time = None
        self.progress_goal = None

        # startup configuration
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.cmd_pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(OccupancyGridMsg, "/custom_map", self.map_callback, qos)
        self.create_subscription(PoseStamped, "/custom_pose", self.pose_callback, 10)
        self.create_subscription(LaserScan, "/scan", self.scan_callback, qos_profile_sensor_data)

        self.get_logger().info("Waiting for custom SLAM map, pose, and LiDAR...")

    def map_callback(self, msg):
        """Update the occupancy grid using the custom SLAM map."""
        if msg.header.frame_id != "custom_map":
            return

        if self.grid is None:
            self.grid = OccupancyGrid(msg.info.width, msg.info.height, msg.info.resolution)
            planner = PathPlanner(self.grid)
            # derive the lidar stopping distance from the inflated robot footprint
            self.min_clearance = planner.clearance + self.lidar_offset + self.stopping_buffer
            print(f"Planner clearance: {planner.clearance:.3f} m | LiDAR stopping distance: {self.min_clearance:.3f} m", flush=True)
            controller = RegulatedPurePursuit(lookahead_distance=0.25, max_speed=0.10, goal_tolerance=0.08)
            navigation = NavigationCoordinator(self.grid, planner, controller)
            self.exploration = ExplorationCoordinator(self.grid, navigation)
            self.get_logger().info("Exploration system initialized.")

        if msg.info.width != self.grid.width or msg.info.height != self.grid.height:
            self.get_logger().error("Map dimensions changed; stopping exploration.")
            self.stop("map_dimensions_changed")
            return

        values = np.asarray(msg.data, dtype=np.int16).reshape(self.grid.height, self.grid.width)

        # convert ros occupancy values into the project's grid format
        self.grid.grid = np.where(values < 0, -1, np.where(values <= 20, 0, 1)).astype(np.int8)
        self.map_updated = True

    def pose_callback(self, msg):
        """Read the corrected robot pose from custom SLAM."""
        if msg.header.frame_id != "custom_map":
            return

        p = msg.pose.position
        q = msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

        self.pose = (p.x, p.y, yaw)
        self.last_pose_time = self.get_clock().now()

    def scan_callback(self, msg):
        """Measure forward obstacle clearance using live LiDAR data."""
        distances = []

        for i, distance in enumerate(msg.ranges):
            # account for the lidar's 90-degree mounting rotation
            angle = msg.angle_min + i * msg.angle_increment + math.pi / 2
            angle = math.atan2(math.sin(angle), math.cos(angle))

            if abs(angle) < 0.4 and distance >= msg.range_min:
                if math.isfinite(distance):
                    distances.append(min(distance, msg.range_max))
                elif math.isinf(distance) and distance > 0:
                    distances.append(msg.range_max)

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

    def reset_progress(self):
        """Reset obstacle and motion progress monitoring."""
        self.progress_pose = None
        self.progress_time = None
        self.progress_goal = None
        self.obstacle_start = None
        self.obstacle_paused = False

    def report_events(self):
        """Report exploration events and state changes."""
        if self.exploration.last_event is not None:
            self.get_logger().info(self.exploration.last_event)
            self.exploration.last_event = None

        if self.exploration.status != self.previous_status or self.exploration.goal != self.previous_goal:
            self.get_logger().info(f"Exploration: {self.exploration.status} | Goal: {self.exploration.goal}")
            self.previous_status = self.exploration.status
            self.previous_goal = self.exploration.goal

    def recover(self, reason):
        """Stop movement and request navigation recovery."""
        self.publish_velocity(0.0, 0.0)
        self.get_logger().warning(f"Recovery triggered: {reason}")

        self.exploration.recover(self.pose, reason)
        self.reset_progress()
        self.report_events()

    def check_progress(self, now):
        """Detect insufficient positional or rotational progress."""
        goal = self.exploration.goal

        if self.progress_pose is None or self.progress_goal != goal:
            self.progress_pose = self.pose
            self.progress_time = now
            self.progress_goal = goal
            return True

        dx = self.pose[0] - self.progress_pose[0]
        dy = self.pose[1] - self.progress_pose[1]
        distance = math.hypot(dx, dy)

        dyaw = self.pose[2] - self.progress_pose[2]
        heading_change = abs(math.atan2(math.sin(dyaw), math.cos(dyaw)))

        # recognize both translation and intentional rotation as progress
        if distance >= self.min_position_progress or heading_change >= self.min_heading_progress:
            self.progress_pose = self.pose
            self.progress_time = now
            return True

        elapsed = (now - self.progress_time).nanoseconds / 1e9

        if elapsed >= self.stuck_timeout:
            print(f"Stuck: moved {distance:.3f} m and rotated {math.degrees(heading_change):.2f} degrees over {elapsed:.1f} s",
                flush=True)
            self.recover("insufficient_motion")
            return False

        return True

    def stop(self, reason):
        """Stop the robot and report the final exploration status."""
        if self.finished:
            return

        self.publish_velocity(0.0, 0.0)
        self.finished = True
        self.get_logger().info(f"Exploration stopped: {reason}")

        if self.exploration is not None:
            self.get_logger().info(f"Goals reached: {len(self.exploration.visited_goals)} | Failed goals remaining: {len(self.exploration.failed_goals)} | Recoveries: {self.exploration.total_recoveries} | Retry rounds: {self.exploration.retry_rounds}")

    def control_loop(self):
        """Update exploration decisions and robot movement."""
        if self.finished:
            return

        now = self.get_clock().now()

        if self.exploration is None or self.pose is None or self.last_scan_time is None or now.nanoseconds == 0:
            self.publish_velocity(0.0, 0.0)
            return

        # stop moving if sensor data becomes stale
        if self.last_pose_time is None or (now - self.last_pose_time).nanoseconds > 2e9 or (now - self.last_scan_time).nanoseconds > 2e9:
            self.publish_velocity(0.0, 0.0)
            self.reset_progress()
            return

        if self.front_clearance is None:
            self.publish_velocity(0.0, 0.0)
            self.reset_progress()
            return

        updated = self.map_updated
        self.map_updated = False

        # select frontier goals and follow them using a* and rpp
        v, omega = self.exploration.step(self.pose, map_updated=updated)
        self.report_events()

        if self.exploration.status in ("complete", "stalled"):
            self.stop(self.exploration.status)
            return

        if self.exploration.status != "exploring":
            self.publish_velocity(0.0, 0.0)
            self.reset_progress()
            return

        # reset monitoring when a new frontier is selected
        if self.progress_goal != self.exploration.goal:
            self.reset_progress()

        # block unsafe forward motion while allowing controller-approved rotation
        if v > 0.0 and self.front_clearance < self.min_clearance:
            if self.obstacle_start is None:
                self.obstacle_start = now
                self.obstacle_paused = True
                self.get_logger().warning(f"Obstacle detected: {self.front_clearance:.3f} m | Blocking forward movement")

            elapsed = (now - self.obstacle_start).nanoseconds / 1e9

            if elapsed >= self.obstacle_timeout:
                self.recover("prolonged_obstacle_blockage")
                return

            v = 0.0

        else:
            if self.obstacle_paused:
                self.get_logger().info("Forward movement no longer blocked.")

            self.obstacle_paused = False
            self.obstacle_start = None

        # recover if the robot fails to translate or rotate
        if not self.check_progress(now):
            return

        self.publish_velocity(v, omega)


def main():
    """Run autonomous exploration and stop the robot safely on exit."""
    rclpy.init()
    node = ROSExplorer()

    try:
        ensure_undocked(node)
        node.create_timer(0.1, node.control_loop)

        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.publish_velocity(0.0, 0.0)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()