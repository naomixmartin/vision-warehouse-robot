import rclpy
from rclpy.node import Node

from robotics.docking import ensure_undocked


def main():
    rclpy.init()
    node = Node("auto_undock")

    try:
        ensure_undocked(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()