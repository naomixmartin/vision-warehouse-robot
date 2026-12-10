import csv

from pathlib import Path

import cv2
import numpy as np

from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage

from robotics.object_scenario import write_json


RGB_ENCODINGS = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}
DEPTH_ENCODINGS = {'32FC1': np.float32, '16UC1': np.uint16, 'mono16': np.uint16}


def stamp_seconds(header):
    """Convert a ROS message timestamp to simulation seconds."""
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def decode_image(msg, dtype, channels=1):
    """Decode a ROS image while respecting row padding and byte order."""
    dtype = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    row_bytes = msg.width * channels * dtype.itemsize
    if msg.step < row_bytes or len(msg.data) < msg.height * msg.step:
        raise ValueError('Invalid image dimensions or row stride')

    rows = np.frombuffer(msg.data, dtype=np.uint8, count=msg.height * msg.step).reshape(msg.height, msg.step)
    values = rows[:, :row_bytes].copy().view(dtype)
    shape = (msg.height, msg.width) if channels == 1 else (msg.height, msg.width, channels)
    return values.reshape(shape).astype(dtype.newbyteorder('='), copy=False)


def decode_rgb(msg):
    """Decode supported ROS RGB formats as OpenCV BGR images."""
    if msg.encoding not in RGB_ENCODINGS:
        raise ValueError(f'Unsupported RGB encoding: {msg.encoding}')

    image = decode_image(msg, np.uint8, RGB_ENCODINGS[msg.encoding])
    conversions = {'rgb8': cv2.COLOR_RGB2BGR, 'rgba8': cv2.COLOR_RGBA2BGR, 'bgra8': cv2.COLOR_BGRA2BGR, 'mono8': cv2.COLOR_GRAY2BGR}
    if msg.encoding in conversions:
        image = cv2.cvtColor(image, conversions[msg.encoding])
    return image


def decode_depth(msg):
    """Preserve depth values and invalid pixels in their native representation."""
    if msg.encoding not in DEPTH_ENCODINGS:
        raise ValueError(f'Unsupported depth encoding: {msg.encoding}')
    return decode_image(msg, DEPTH_ENCODINGS[msg.encoding])


class CameraRecorder:
    """Record timestamped RGB, native depth, calibration, and transforms."""

    def __init__(self, node, directory, config):
        self.node = node
        self.directory = Path(directory)
        self.config = config
        self.rgb_rows = []
        self.depth_rows = []
        self.calibration = {}
        self.calibration_signatures = {}
        self.transforms = []
        self.next_time = {'rgb': None, 'depth': None}
        self.last_time = {'rgb': None, 'depth': None}
        self.error = None

        for name in ('rgb', 'depth'):
            (self.directory / name).mkdir()

        self.rgb_topic = config.get('rgb_topic', '/oakd/rgb/preview/image_raw')
        self.depth_topic = config.get('depth_topic', '/oakd/rgb/preview/depth')
        self.info_topic = config.get('info_topic', '/oakd/rgb/preview/camera_info')
        self.subscriptions = [
            node.create_subscription(Image, self.rgb_topic, self.rgb_callback, qos_profile_sensor_data),
            node.create_subscription(Image, self.depth_topic, self.depth_callback, qos_profile_sensor_data),
            node.create_subscription(CameraInfo, self.info_topic, self.info_callback, qos_profile_sensor_data)
        ]
        depth_info_topic = config.get('depth_info_topic')
        if depth_info_topic and depth_info_topic != self.info_topic:
            self.subscriptions.append(node.create_subscription(CameraInfo, depth_info_topic, self.info_callback, qos_profile_sensor_data))

        static_qos = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.subscriptions.append(node.create_subscription(TFMessage, '/tf_static', self.static_tf_callback, static_qos))
        self.subscriptions.append(node.create_subscription(TFMessage, '/tf', self.tf_callback, qos_profile_sensor_data))

    def ready(self):
        """Check that both streams and camera calibration have arrived."""
        return bool(self.rgb_rows and self.depth_rows and self.calibration)

    def due(self, stream, timestamp):
        """Downsample by simulation time without assuming a fixed sensor rate."""
        last = self.last_time[stream]
        if last is not None and timestamp <= last:
            return False

        next_time = self.next_time[stream]
        if next_time is not None and timestamp + 1e-6 < next_time:
            return False

        interval = 1 / self.config[f'{stream}_rate']
        if next_time is None:
            next_time = timestamp
        steps = max(1, int(np.floor((timestamp - next_time + 1e-6) / interval)) + 1)
        self.next_time[stream] = next_time + steps * interval
        self.last_time[stream] = timestamp
        return True

    def frame_row(self, msg, filename, timestamp):
        """Build a manifest row with the original acquisition metadata."""
        return [timestamp, filename, msg.header.frame_id, msg.encoding, msg.width, msg.height]

    def rgb_callback(self, msg):
        """Save lossless RGB images for offline computer vision."""
        timestamp = stamp_seconds(msg.header)
        if self.error or not self.due('rgb', timestamp):
            return

        try:
            image = decode_rgb(msg)
            filename = f'rgb/{len(self.rgb_rows):06d}.png'
            if not cv2.imwrite(str(self.directory / filename), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError(f'Could not write {filename}')
            self.rgb_rows.append(self.frame_row(msg, filename, timestamp))
        except Exception as exc:
            self.error = f'RGB recording failed: {exc}'

    def depth_callback(self, msg):
        """Save unmodified numeric depth arrays."""
        timestamp = stamp_seconds(msg.header)
        if self.error or not self.due('depth', timestamp):
            return

        try:
            depth = decode_depth(msg)
            filename = f'depth/{len(self.depth_rows):06d}.npy'
            np.save(self.directory / filename, depth, allow_pickle=False)
            self.depth_rows.append(self.frame_row(msg, filename, timestamp))
        except Exception as exc:
            self.error = f'Depth recording failed: {exc}'

    def info_callback(self, msg):
        """Record calibration changes and their timestamps."""
        frame_id = msg.header.frame_id
        calibration = {
            'frame_id': frame_id, 'width': msg.width, 'height': msg.height,
            'distortion_model': msg.distortion_model, 'd': list(msg.d),
            'k': list(msg.k), 'r': list(msg.r), 'p': list(msg.p),
            'binning_x': msg.binning_x, 'binning_y': msg.binning_y,
            'roi': {key: getattr(msg.roi, key) for key in ('x_offset', 'y_offset', 'height', 'width', 'do_rectify')}
        }
        if self.calibration_signatures.get(frame_id) == calibration:
            return

        self.calibration_signatures[frame_id] = calibration
        self.calibration.setdefault(frame_id, []).append({'timestamp': stamp_seconds(msg.header), **calibration})

    def record_tf(self, msg, static):
        """Preserve TF parent-child transformations for future sensor fusion."""
        for transform in msg.transforms:
            position = transform.transform.translation
            rotation = transform.transform.rotation
            row = [stamp_seconds(transform.header), transform.header.frame_id, transform.child_frame_id, static,
                   position.x, position.y, position.z, rotation.x, rotation.y, rotation.z, rotation.w]
            self.transforms.append(row)

    def static_tf_callback(self, msg):
        """Record static sensor extrinsics."""
        self.record_tf(msg, True)

    def tf_callback(self, msg):
        """Record time-dependent coordinate transformations."""
        self.record_tf(msg, False)

    def covers(self, end):
        """Check whether both image streams cover the motion interval."""
        return bool(self.rgb_rows and self.depth_rows and self.rgb_rows[-1][0] >= end and self.depth_rows[-1][0] >= end)

    def save(self, classify_phase):
        """Save frame manifests, calibration, and transform metadata."""
        fields = ['timestamp', 'file', 'frame_id', 'encoding', 'width', 'height', 'phase']
        for name, rows in (('rgb', self.rgb_rows), ('depth', self.depth_rows)):
            with (self.directory / f'{name}_frames.csv').open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(fields)
                writer.writerows([*row, classify_phase(row[0])] for row in rows)

        write_json(self.directory / 'camera_info.json', self.calibration)
        with (self.directory / 'transforms.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['timestamp', 'parent_frame', 'child_frame', 'static', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
            writer.writerows(self.transforms)

        return {'rgb_count': len(self.rgb_rows), 'depth_count': len(self.depth_rows), 'calibration_frames': list(self.calibration),
                'transform_count': len(self.transforms), 'rgb_topic': self.rgb_topic, 'depth_topic': self.depth_topic,
                'camera_info_topic': self.info_topic, 'error': self.error}
