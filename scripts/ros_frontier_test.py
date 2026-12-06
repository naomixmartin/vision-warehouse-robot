import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg
from tf2_ros import Buffer, TransformListener, TransformException

from robotics.occupancy_grid import OccupancyGrid
from robotics.path_planning import PathPlanner
from robotics.frontier_navigation import select_frontier_path


class ROSOccupancyGrid(OccupancyGrid):
    """Adapt a ROS occupancy grid to the project's grid coordinate system."""

    def __init__(self, msg):
        super().__init__(msg.info.width, msg.info.height, msg.info.resolution)
        self.origin_x = msg.info.origin.position.x
        self.origin_y = msg.info.origin.position.y

        # convert ROS occupancy probabilities to the project's categorical values
        values = np.asarray(msg.data, dtype=np.int16).reshape(self.height, self.width)
        self.grid = np.where(values == -1, -1, np.where(values <= 20, 0, 1)).astype(np.int8)

    def world_to_grid(self, x, y):
        """Convert map-frame coordinates to occupancy-grid indices."""
        col = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        return row, col

    def grid_to_world(self, row, col):
        """Convert grid indices to map-frame cell-center coordinates."""
        x = self.origin_x + (col + 0.5) * self.resolution
        y = self.origin_y + (row + 0.5) * self.resolution
        return x, y


class ROSFrontierTest(Node):
    """Select reachable exploration goals from a live SLAM occupancy map."""

    def __init__(self):
        super().__init__("ros_frontier_test")
        self.grid = None
        self.map_frame = "map"
        self.map_version = 0
        self.last_checked_version = -1
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGridMsg, "/map", self.map_callback, qos)
        self.create_timer(5.0, self.check_frontiers)
        self.get_logger().info("Waiting for SLAM map and robot pose...")

    def map_callback(self, msg):
        """Receive and convert the latest occupancy map."""
        q = msg.info.origin.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

        if abs(yaw) > 1e-4:
            self.get_logger().error("Rotated map origins are not supported by this adapter.")
            return

        self.grid = ROSOccupancyGrid(msg)
        self.map_frame = msg.header.frame_id
        self.map_version += 1

    def check_frontiers(self):
        """Find a reachable frontier using the latest accumulated map."""
        if self.grid is None or self.map_version == self.last_checked_version:
            return

        self.last_checked_version = self.map_version

        try:
            transform = self.tf_buffer.lookup_transform(self.map_frame, "base_link", Time())
        except TransformException as error:
            self.get_logger().warn(f"Robot pose unavailable: {error}")
            return

        position = transform.transform.translation
        robot_cell = self.grid.world_to_grid(position.x, position.y)

        if not self.grid.in_bounds(*robot_cell):
            self.get_logger().warn("Robot is outside the occupancy map.")
            return

        planner = PathPlanner(self.grid)
        result = select_frontier_path(self.grid, planner, robot_cell)

        if result is None:
            self.get_logger().info("No reachable frontier candidate found.")
            return

        goal = self.grid.grid_to_world(*result["goal"])
        distance = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(result["path"][:-1], result["path"][1:])) * self.grid.resolution

        self.get_logger().info(f"Robot: ({position.x:.2f}, {position.y:.2f})")
        self.get_logger().info(f"Frontier goal: ({goal[0]:.2f}, {goal[1]:.2f})")
        self.get_logger().info(f"A* path distance: {distance:.2f} m")
        self.get_logger().info(f"A* path cost: {result['path_cost']:.2f}")


def main():
    """Run live frontier planning without commanding robot movement."""
    rclpy.init()
    node = ROSFrontierTest()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
