"""Save a visualization of the custom SLAM occupancy map."""

import numpy as np
import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid


class MapSnapshot(Node):
    """Subscribe to the custom occupancy map and save one image."""

    def __init__(self):
        super().__init__("map_snapshot")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/custom_map", self.map_callback, qos)
        self.saved = False
        self.get_logger().info("Waiting for custom occupancy map...")

    def map_callback(self, msg):
        """Save the received occupancy grid as a PNG image."""
        if self.saved:
            return

        self.saved = True
        grid = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)

        # display unknown as gray, free as white, and occupied as black
        image = np.full(grid.shape, 0.5, dtype=float)
        image[grid == 0] = 1.0
        image[grid >= 50] = 0.0

        plt.figure(figsize=(9, 9))
        plt.imshow(image, cmap="gray", origin="lower", vmin=0, vmax=1)
        plt.title("Custom SLAM Occupancy Map")
        plt.xlabel("Grid column")
        plt.ylabel("Grid row")
        plt.tight_layout()
        plt.savefig("custom_map.png", dpi=150)
        plt.close()

        self.get_logger().info("Saved custom_map.png")


def main():
    """Capture one occupancy-grid snapshot."""
    rclpy.init()
    node = MapSnapshot()

    try:
        while rclpy.ok() and not node.saved:
            rclpy.spin_once(node, timeout_sec=1.0)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
