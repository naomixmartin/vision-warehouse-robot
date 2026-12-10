import argparse
import colorsys
import json
import math
import time
import uuid

from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy

from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from gz.transport13 import Node as GazeboNode
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.msgs10.boolean_pb2 import Boolean

from robotics.static_map import StaticOccupancyMap
from robotics.lidar_detection import LidarDetector, compose_pose
from robotics.multi_object_tracking import MultiObjectTracker


def stamp_seconds(header):
    """Convert a ROS timestamp to simulation seconds."""
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def odometry_pose(message):
    """Extract planar position and heading from odometry."""
    position = message.pose.pose.position
    q = message.pose.pose.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
    return np.array([position.x, position.y, yaw])


def interpolate_pose(first, second, alpha):
    """Interpolate planar poses along the shortest angular displacement."""
    pose = first + alpha * (second - first)
    delta = (second[2] - first[2] + math.pi) % (2 * math.pi) - math.pi
    pose[2] = first[2] + alpha * delta
    return pose


def ring_points(radius, width, segments=48):
    """Create a horizontal annulus from counterclockwise triangles."""
    points = []
    for index in range(segments):
        a = 2 * math.pi * index / segments
        b = 2 * math.pi * (index + 1) / segments
        inner_a = ((radius - width / 2) * math.cos(a), (radius - width / 2) * math.sin(a))
        inner_b = ((radius - width / 2) * math.cos(b), (radius - width / 2) * math.sin(b))
        outer_a = ((radius + width / 2) * math.cos(a), (radius + width / 2) * math.sin(a))
        outer_b = ((radius + width / 2) * math.cos(b), (radius + width / 2) * math.sin(b))
        points.extend([inner_a, outer_a, outer_b, inner_a, outer_b, inner_b])
    return points


class GazeboTrackMarkers:
    """Render estimated tracks in the GUI scene without spawning models."""

    def __init__(self, radius, height):
        self.node = GazeboNode()
        self.namespace = f'lidar_tracks_{uuid.uuid4().hex[:8]}'
        self.height = height
        self.points = ring_points(radius, 0.045)
        self.active = set()

    def make_ring(self, track):
        """Build a colored ring centered on an estimated track position."""
        marker = Marker()
        marker.ns = self.namespace
        marker.id = int(track['track_id'])
        marker.action = Marker.ADD_MODIFY
        marker.type = Marker.TRIANGLE_LIST
        marker.visibility = Marker.GUI
        marker.pose.position.x = float(track['x'])
        marker.pose.position.y = float(track['y'])
        marker.pose.position.z = self.height
        marker.pose.orientation.w = 1.0
        marker.lifetime.sec = 2

        hue = (marker.id * 0.61803398875) % 1.0
        saturation = 0.95 if track['matched'] else 0.35
        red, green, blue = colorsys.hsv_to_rgb(hue, saturation, 1.0)
        marker.material.lighting = False
        for color in (marker.material.ambient, marker.material.diffuse, marker.material.emissive):
            color.r, color.g, color.b, color.a = red, green, blue, 1.0

        for x, y in self.points:
            point = marker.point.add()
            point.x, point.y, point.z = x, y, 0.0

        return marker

    def send(self, batch):
        """Send a batched request to the GUI marker manager."""
        if not batch.marker:
            return True
        result, response = self.node.request('/marker_array', batch, Marker_V, Boolean, 500)
        return bool(result and response.data)

    def update(self, tracks):
        """Move current rings and delete expired tracks."""
        current = {int(track['track_id']) for track in tracks}
        batch = Marker_V()
        for track_id in self.active - current:
            marker = batch.marker.add()
            marker.ns = self.namespace
            marker.id = track_id
            marker.action = Marker.DELETE_MARKER

        for track in tracks:
            batch.marker.add().CopyFrom(self.make_ring(track))

        # retain possible stale ids for cleanup if transport fails
        previous = self.active.copy()
        self.active |= current
        if self.send(batch):
            self.active = current
            return True
        self.active |= previous
        return False

    def clear(self):
        """Remove only markers created by this process."""
        if not self.active:
            return
        batch = Marker_V()
        marker = batch.marker.add()
        marker.ns = self.namespace
        marker.action = Marker.DELETE_ALL
        self.send(batch)
        self.active.clear()


class LiveLidarTracker(Node):
    """Run the existing LiDAR detector and tracker on synchronized ROS data."""

    def __init__(self, args):
        super().__init__('live_lidar_tracker')
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.detector = LidarDetector(StaticOccupancyMap(args.map))
        self.tracker = MultiObjectTracker()
        self.map_from_odom = np.asarray(args.map_from_odom)
        self.lidar_pose = np.array([0.004, 0.0, math.pi / 2])
        self.max_pose_gap = 0.25
        self.odometry = deque(maxlen=500)
        self.scans = deque(maxlen=100)
        self.last_scan = None
        self.processed = 0
        self.skipped = 0
        self.last_log = time.monotonic()

        self.markers = GazeboTrackMarkers(args.radius, args.height)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.marker_future = None
        self.pending_tracks = None
        self.last_marker_time = -math.inf
        self.marker_interval = 1 / args.marker_rate
        self.marker_warning = False

        self.create_subscription(Odometry, '/odom', self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.publisher = self.create_publisher(String, '/lidar_tracks', 10)
        self.get_logger().info('Waiting for synchronized LiDAR and odometry')

    def odom_callback(self, message):
        """Buffer ordered odometry samples for interpolation."""
        timestamp = stamp_seconds(message.header)
        if self.odometry and timestamp <= self.odometry[-1][0]:
            return
        self.odometry.append((timestamp, odometry_pose(message)))

    def scan_callback(self, message):
        """Buffer scans until matching odometry is available."""
        if len(self.scans) == self.scans.maxlen:
            self.skipped += 1
        self.scans.append(message)

    def pose_at(self, timestamp):
        """Find a bracketing pose pair without extrapolation."""
        times = [sample[0] for sample in self.odometry]
        right = bisect_left(times, timestamp)
        if right < len(times) and abs(times[right] - timestamp) < 1e-9:
            return self.odometry[right][1]
        if right == 0 or right == len(times):
            return None
        t0, first = self.odometry[right - 1]
        t1, second = self.odometry[right]
        if t1 - t0 > self.max_pose_gap:
            return None
        return interpolate_pose(first, second, (timestamp - t0) / (t1 - t0))

    def process_scan(self, message, timestamp, odom_pose):
        """Detect and track objects using the unchanged offline algorithms."""
        fields = ('angle_min', 'angle_increment', 'range_min', 'range_max')
        params = {key: getattr(message, key) for key in fields}
        map_pose = compose_pose(self.map_from_odom, odom_pose)
        detections, _, _, _, _ = self.detector.detect(message.ranges, params, map_pose, self.lidar_pose)
        tracks = self.tracker.update(detections, timestamp)
        self.last_scan = timestamp
        self.processed += 1

        # publish estimated states independently of visualization
        payload = {'timestamp': timestamp, 'frame_id': 'map', 'tracks': tracks}
        message = String()
        message.data = json.dumps(payload, default=float)
        self.publisher.publish(message)

        if timestamp - self.last_marker_time >= self.marker_interval:
            self.pending_tracks = tracks
            self.last_marker_time = timestamp

        if self.processed == 1 or time.monotonic() - self.last_log >= 5:
            ids = [track['track_id'] for track in tracks]
            self.get_logger().info(f'Processed={self.processed} | skipped={self.skipped} | detections={len(detections)} | tracks={ids}')
            self.last_log = time.monotonic()

    def process_pending_scans(self):
        """Process scans once odometry covers their timestamps."""
        while self.scans and self.odometry:
            message = self.scans[0]
            timestamp = stamp_seconds(message.header)
            if timestamp > self.odometry[-1][0]:
                break
            self.scans.popleft()
            if self.last_scan is not None and timestamp <= self.last_scan:
                self.skipped += 1
                continue
            pose = self.pose_at(timestamp)
            if pose is None:
                self.skipped += 1
                continue
            self.process_scan(message, timestamp, pose)

    def update_markers(self):
        """Keep marker transport off the ROS processing thread."""
        if self.marker_future is not None:
            if not self.marker_future.done():
                return
            try:
                success = self.marker_future.result()
                if not success and not self.marker_warning:
                    self.get_logger().warning('GUI marker request failed; check /marker_array service')
                self.marker_warning = not success
            except Exception as exc:
                if not self.marker_warning:
                    self.get_logger().warning(f'GUI marker transport failed: {exc}')
                self.marker_warning = True
            self.marker_future = None
        if self.pending_tracks is not None:
            self.marker_future = self.pool.submit(self.markers.update, self.pending_tracks)
            self.pending_tracks = None

    def close(self):
        """Finish marker requests and remove visualization rings."""
        self.pool.shutdown(wait=True)
        try:
            self.markers.clear()
        except Exception as exc:
            self.get_logger().warning(f'Marker cleanup failed: {exc}')


def main():
    """Run live tracking alongside the existing simulation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', default='maps/warehouse.yaml')
    parser.add_argument('--map-from-odom', nargs=3, type=float, default=[0.0, 0.0, 0.0])
    parser.add_argument('--radius', type=float, default=0.32)
    parser.add_argument('--height', type=float, default=0.55)
    parser.add_argument('--marker-rate', type=float, default=15.0)
    args = parser.parse_args()
    if args.radius <= 0.023 or args.height < 0 or args.marker_rate <= 0:
        parser.error('Invalid marker geometry or rate')
    rclpy.init()
    node = None
    try:
        node = LiveLidarTracker(args)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            node.process_pending_scans()
            node.update_markers()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
