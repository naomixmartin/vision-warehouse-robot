import time

import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from action_msgs.msg import GoalStatus
from irobot_create_msgs.action import Undock
from irobot_create_msgs.msg import DockStatus


def ensure_undocked(node, timeout=180.0):
    """Check dock status and undock the robot if necessary."""
    docked = None

    def dock_callback(msg):
        nonlocal docked
        docked = msg.is_docked

    subscription = node.create_subscription(DockStatus, "/dock_status", dock_callback, qos_profile_sensor_data)
    client = ActionClient(node, Undock, "/undock")

    try:
        deadline = time.monotonic() + timeout

        while docked is None and rclpy.ok():
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for dock status")
            rclpy.spin_once(node, timeout_sec=0.1)

        if not rclpy.ok():
            raise RuntimeError("ROS shutdown during dock check")

        if not docked:
            node.get_logger().info("Robot is already undocked.")
            return

        node.get_logger().info("Robot is docked. Undocking...")

        if not client.wait_for_server(timeout_sec=30.0):
            raise RuntimeError("Undock action server unavailable")

        future = client.send_goal_async(Undock.Goal())
        rclpy.spin_until_future_complete(node, future, timeout_sec=30.0)

        if not future.done() or future.result() is None:
            raise RuntimeError("Undock goal request failed")

        goal = future.result()

        if not goal.accepted:
            raise RuntimeError("Undock goal rejected")

        future = goal.get_result_async()
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)

        if not future.done() or future.result() is None:
            goal.cancel_goal_async()
            raise RuntimeError("Undock action timed out")

        if future.result().status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError("Undock action failed")

        deadline = time.monotonic() + 30.0

        while docked is not False and rclpy.ok():
            if time.monotonic() >= deadline:
                raise RuntimeError("Unable to confirm undocked status")
            rclpy.spin_once(node, timeout_sec=0.1)

        if docked is not False:
            raise RuntimeError("Undocking not confirmed")

        node.get_logger().info("Robot successfully undocked.")

    finally:
        node.destroy_subscription(subscription)
        client.destroy()