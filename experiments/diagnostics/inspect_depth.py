import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class DepthInspector(Node):
    def __init__(self):
        """
        Capture one depth image and visualize the measured distances.
        """
        super().__init__("depth_inspector")
        self.finished = False

        self.subscription = self.create_subscription(
            Image,
            "/oakd/rgb/preview/depth",
            self.process_image,
            qos_profile_sensor_data
        )

    def process_image(self, msg):
        """
        Convert a 32FC1 ROS depth image into a NumPy array.
        Save a visualization and print distance statistics.
        """
        if self.finished:
            return

        if msg.encoding != "32FC1":
            self.get_logger().error(f"Unexpected depth encoding: {msg.encoding}")
            self.finished = True
            return

        # decode floating-point depth values in meters
        dtype = np.dtype(">f4" if msg.is_bigendian else "<f4")
        depth = np.frombuffer(msg.data, dtype=dtype)
        depth = depth.reshape(msg.height, msg.step // 4)
        depth = depth[:, :msg.width]

        # exclude invalid and nonpositive distances
        valid = np.isfinite(depth) & (depth > 0)
        values = depth[valid]

        if values.size == 0:
            self.get_logger().error("No valid depth measurements found.")
            self.finished = True
            return

        print(f"Image size: {msg.width} x {msg.height}")
        print(f"Valid pixels: {100 * np.mean(valid):.1f}%")
        print(f"Minimum depth: {np.min(values):.3f} m")
        print(f"Median depth: {np.median(values):.3f} m")
        print(f"Maximum depth: {np.max(values):.3f} m")

        # mask invalid pixels and visualize distance in meters
        depth_display = np.ma.masked_where(~valid, depth)

        plt.figure(figsize=(9, 6))
        plt.imshow(depth_display, cmap="turbo", vmin=0, vmax=10)
        plt.colorbar(label="Depth (meters)")
        plt.title("TurtleBot 4 depth camera")
        plt.xlabel("Pixel x")
        plt.ylabel("Pixel y")
        plt.tight_layout()
        plt.savefig("depth_image.png", dpi=150)
        plt.close()

        print("Saved depth_image.png")
        self.finished = True


def main():
    """
    Subscribe to the depth camera until one frame is captured.
    """
    rclpy.init()
    node = DepthInspector()

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=1.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
