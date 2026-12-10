import argparse
import csv
import json
import math
import time
import uuid

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy

from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from robotics.object_scenario import ObjectScenario, load_scenario, write_json


class ObjectMotionTest(Node):
    """Record a synchronized configurable multi-object experiment."""

    def __init__(self, config):
        super().__init__('object_motion_test')
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        # scenario and output directories
        self.config = config
        self.scenario = ObjectScenario()
        self.run_id = uuid.uuid4().hex[:8]
        self.names = {obj['id']: f'tracking_{self.run_id}_{obj["id"]}' for obj in config['objects']}
        self.object_types = {obj['id']: obj.get('kind', 'box') for obj in config['objects']}
        root = Path(__file__).resolve().parents[2]
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = root / 'data/processed/perception/object_motion_test' / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.objects_dir = self.output_dir / 'objects'
        self.objects_dir.mkdir()

        # experiment timing and asynchronous spawning
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.attempted = []
        self.background_start = None
        self.spawn_request_time = None
        self.motion_start = None
        self.motion_end = None
        self.spawn_times = {}
        self.finished = False

        # sensor recordings
        self.scan_params = None
        self.ranges = []
        self.timestamps = []
        self.poses = []
        self.odometry = []
        self.frames = {}
        self.camera = None
        self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/sim_ground_truth_pose', self.ground_truth_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odometry_callback, qos_profile_sensor_data)

        # import camera dependencies only when requested
        if config.get('camera', {}).get('enabled', False):
            from robotics.camera_recorder import CameraRecorder
            self.camera = CameraRecorder(self, self.output_dir, config['camera'])

        self.get_logger().info(f'Output directory: {self.output_dir}')
        self.get_logger().info('Waiting for required sensor streams and simulation clock')

    def now(self):
        """Return the current simulation time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def stamp(self, header):
        """Convert a ROS header timestamp into seconds."""
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    def scan_callback(self, msg):
        """Record timestamped LiDAR measurements."""
        if self.scan_params is None:
            fields = ('angle_min', 'angle_max', 'angle_increment', 'range_min', 'range_max', 'time_increment', 'scan_time')
            self.scan_params = {key: getattr(msg, key) for key in fields}
            self.scan_params['frame_id'] = msg.header.frame_id

        self.ranges.append(np.asarray(msg.ranges, dtype=np.float32))
        self.timestamps.append(self.stamp(msg.header))

    def pose_callback(self, msg, rows, key):
        """Record a timestamped robot pose and its coordinate frames."""
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        rows.append([self.stamp(msg.header), position.x, position.y, position.z, orientation.x, orientation.y, orientation.z, orientation.w])
        self.frames[key] = {'frame_id': msg.header.frame_id, 'child_frame_id': msg.child_frame_id}

    def ground_truth_callback(self, msg):
        """Record simulator ground truth robot poses."""
        self.pose_callback(msg, self.poses, 'ground_truth')

    def odometry_callback(self, msg):
        """Record estimated robot poses from odometry."""
        self.pose_callback(msg, self.odometry, 'odometry')

    def spawn_all(self):
        """Spawn all configured objects with synchronized trajectory plugins."""
        for obj in self.config['objects']:
            object_id = obj['id']
            directory = self.objects_dir / object_id
            directory.mkdir()
            path = directory / 'config.json'
            plugin_config = {'object': obj, 'duration': self.config['duration'], 'ground_truth_rate': self.config['ground_truth_rate']}
            write_json(path, plugin_config)
            name = self.names[object_id]
            self.attempted.append(object_id)
            self.scenario.spawn_object(name, obj, path)

    def sensors_ready(self, now):
        """Check whether all required sensor streams are available."""
        lidar_ready = now > 0 and bool(self.timestamps) and bool(self.poses) and bool(self.odometry)
        camera_ready = self.camera is None or self.camera.ready()
        return lidar_ready and camera_ready

    def start_background(self, now):
        """Initialize static background recording."""
        self.background_start = now
        self.get_logger().info('Recording background')

    def start_spawning(self, now):
        """Spawn objects asynchronously while sensors continue recording."""
        self.spawn_request_time = now
        self.future = self.pool.submit(self.spawn_all)
        self.get_logger().info('Spawning configured objects')

    def synchronize_objects(self, now):
        """Wait for every object and publish a common motion start."""
        ready_files = {object_id: self.objects_dir / object_id / 'ready.json' for object_id in self.names}
        if not all(path.exists() for path in ready_files.values()):
            return False

        self.spawn_times = {object_id: json.loads(path.read_text())['spawn_time'] for object_id, path in ready_files.items()}
        self.motion_start = now + max(1.0, self.config['settle_duration'])
        write_json(self.objects_dir / 'start.json', {'motion_start': self.motion_start})
        self.get_logger().info(f'All objects ready; motion starts at {self.motion_start:.3f}s')
        return True

    def check_completion(self, now):
        """Wait for all trajectories and final sensor observations."""
        done_files = [self.objects_dir / object_id / 'done.json' for object_id in self.names]
        if all(path.exists() for path in done_files):
            self.motion_end = max(json.loads(path.read_text())['motion_end'] for path in done_files)
            camera_complete = self.camera is None or self.camera.covers(self.motion_end)
            lidar_complete = max(self.timestamps) >= self.motion_end
            if now >= self.motion_end + 0.5 and camera_complete and lidar_complete:
                self.finished = True
                self.get_logger().info('Experiment complete')
                return

        if now > self.motion_start + self.config['duration'] + 10.0:
            raise RuntimeError('Trajectory completion or final sensor coverage failed; inspect plugin and sensor logs')

    def update(self):
        """Coordinate the experiment lifecycle."""
        if self.camera is not None and self.camera.error:
            raise RuntimeError(self.camera.error)

        now = self.now()
        if not self.sensors_ready(now):
            return

        if self.background_start is None:
            self.start_background(now)

        if self.future is None and now >= self.background_start + self.config['background_duration']:
            self.start_spawning(now)

        if self.future is None or not self.future.done():
            return

        self.future.result()
        if self.motion_start is None and not self.synchronize_objects(now):
            return

        self.check_completion(now)

    def save_csv(self, path, fields, rows):
        """Save timestamped measurements to a CSV file."""
        with open(path, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            writer.writerows(rows)

    def consolidate(self, source, destination, fields):
        """Combine separate object recordings into one CSV file."""
        rows = []
        for object_id in self.names:
            path = self.objects_dir / object_id / source
            if not path.exists():
                continue

            with path.open() as file:
                reader = csv.DictReader(file)
                rows.extend(row for row in reader if all(row.get(key) is not None for key in fields))

        rows.sort(key=lambda row: (float(row['timestamp']), row['object_id']))
        ordered_rows = ([row[key] for key in fields] for row in rows)
        self.save_csv(self.output_dir / destination, fields, ordered_rows)

    def classify_scan_phase(self, timestamp):
        """Classify any sensor observation using the shared experiment timeline."""
        # stop background labeling before the first spawn request
        if self.spawn_request_time is None or timestamp < self.spawn_request_time:
            return 'background'
        if self.motion_start is None or timestamp < self.motion_start:
            return 'settling'
        if self.motion_end is not None and timestamp > self.motion_end:
            return 'finished'
        return 'motion'

    def save_lidar(self):
        """Save the original LiDAR dataset format."""
        if not self.ranges:
            return

        phases = [self.classify_scan_phase(timestamp) for timestamp in self.timestamps]
        np.savez_compressed(self.output_dir / 'lidar_scans.npz', ranges=np.stack(self.ranges), timestamps=self.timestamps,
                            phases=phases, **self.scan_params)

    def save_robot_poses(self):
        """Save robot ground truth and estimated odometry separately."""
        fields = ['timestamp', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
        self.save_csv(self.output_dir / 'robot_pose.csv', fields, self.poses)
        self.save_csv(self.output_dir / 'odometry.csv', fields, self.odometry)

    def save_object_poses(self):
        """Consolidate commanded and actual object poses."""
        command_fields = ['timestamp', 'object_id', 'x', 'y', 'z']
        ground_truth_fields = ['timestamp', 'object_id', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
        self.consolidate('commands.csv', 'object_commands.csv', command_fields)
        self.consolidate('ground_truth.csv', 'object_ground_truth.csv', ground_truth_fields)

    def save_metadata(self, camera_metadata):
        """Save experiment configuration, timing, and sensor metadata."""
        metadata = {
            'schema_version': 2, 'scenario': self.config, 'model_names': self.names,
            'spawn_times': self.spawn_times, 'background_start': self.background_start,
            'spawn_request_time': self.spawn_request_time, 'motion_start': self.motion_start,
            'motion_end': self.motion_end, 'completed': self.finished,
            'scan_count': len(self.timestamps), 'scan_params': self.scan_params, 'pose_frames': self.frames,
            'lidar_translation': [0.004, 0.0, 0.139], 'lidar_yaw': math.pi / 2,
            'camera': camera_metadata, 'object_pose_reference': 'model link origin or actor root',
            'actor_pose_timing': 'rendering-system world pose read at post_update; may lag simulation time'
        }
        write_json(self.output_dir / 'metadata.json', metadata)

    def save(self):
        """Save all experiment recordings and metadata."""
        self.save_lidar()
        self.save_robot_poses()
        self.save_object_poses()
        camera_metadata = self.camera.save(self.classify_scan_phase) if self.camera is not None else None
        self.save_metadata(camera_metadata)
        self.get_logger().info(f'Saved {len(self.timestamps)} LiDAR scans to {self.output_dir}')
        if camera_metadata is not None:
            self.get_logger().info(f'RGB frames: {camera_metadata["rgb_count"]} | depth frames: {camera_metadata["depth_count"]}')

    def cleanup(self):
        """Remove models and park actors outside the sensing environment."""
        self.pool.shutdown(wait=True)
        actor_ids = [object_id for object_id in self.attempted if self.object_types[object_id] == 'actor']
        if actor_ids:
            # harmonic's user-commands removal service does not remove actors
            write_json(self.objects_dir / 'cleanup.json', {'requested': True})
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if all((self.objects_dir / object_id / 'parked.json').exists() for object_id in actor_ids):
                    break
                time.sleep(0.1)
            else:
                self.get_logger().warning('Actor parking not confirmed; restart Gazebo before another experiment')

        for object_id in self.attempted:
            if self.object_types[object_id] == 'actor':
                continue
            try:
                self.scenario.remove(self.names[object_id])
            except Exception as exc:
                self.get_logger().warning(f'Cleanup failed for {object_id}: {exc}')

        if actor_ids:
            self.get_logger().info('Restart Gazebo before another realistic scenario to remove old actors')


def run_experiment(node):
    """Monitor simulation progress and the experiment lifecycle."""
    last_time = 0.0
    last_progress = time.monotonic()
    startup = last_progress
    while rclpy.ok() and not node.finished:
        rclpy.spin_once(node, timeout_sec=0.1)
        node.update()
        now = node.now()
        if now > last_time:
            last_time = now
            last_progress = time.monotonic()

        if time.monotonic() - last_progress > 120:
            raise RuntimeError('Simulation clock stalled')
        if node.motion_start is None and time.monotonic() - startup > 300:
            raise RuntimeError('Experiment initialization timed out; inspect camera topics and Gazebo plugin logs')


def main():
    """Load the scenario and execute the experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='configs/object_scenarios/multiple_objects.json')
    args = parser.parse_args()
    config = load_scenario(args.scenario)
    rclpy.init()
    node = ObjectMotionTest(config)
    try:
        run_experiment(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cleanup()
        finally:
            try:
                node.save()
            finally:
                node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()


if __name__ == '__main__':
    main()
