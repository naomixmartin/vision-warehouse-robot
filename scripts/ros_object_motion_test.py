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
        self.config = config
        self.scenario = ObjectScenario()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.run_id = uuid.uuid4().hex[:8]
        self.output_dir = Path(__file__).resolve().parents[1] / 'data/processed/object_motion_test' / datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.objects_dir = self.output_dir / 'objects'
        self.objects_dir.mkdir()
        self.names = {o['id']: f'tracking_{self.run_id}_{o["id"]}' for o in config['objects']}
        self.attempted = []
        self.background_start = None
        self.motion_start = None
        self.motion_end = None
        self.spawn_times = {}
        self.finished = False
        self.scan_params = None
        self.ranges, self.timestamps, self.poses, self.odometry = [], [], [], []
        self.frames = {}
        self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/sim_ground_truth_pose', lambda msg: self.pose_callback(msg, self.poses, 'ground_truth'), qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', lambda msg: self.pose_callback(msg, self.odometry, 'odometry'), qos_profile_sensor_data)
        self.get_logger().info(f'Output directory: {self.output_dir}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def stamp(self, header):
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    def scan_callback(self, msg):
        if self.scan_params is None:
            self.scan_params = {key: getattr(msg, key) for key in ('angle_min', 'angle_max', 'angle_increment', 'range_min', 'range_max', 'time_increment', 'scan_time')}
            self.scan_params['frame_id'] = msg.header.frame_id
        self.ranges.append(np.asarray(msg.ranges, dtype=np.float32))
        self.timestamps.append(self.stamp(msg.header))

    def pose_callback(self, msg, rows, key):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        rows.append([self.stamp(msg.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        self.frames[key] = {'frame_id': msg.header.frame_id, 'child_frame_id': msg.child_frame_id}

    def spawn_all(self):
        for obj in self.config['objects']:
            directory = self.objects_dir / obj['id']
            directory.mkdir()
            path = directory / 'config.json'
            write_json(path, {'object': obj, 'duration': self.config['duration'], 'ground_truth_rate': self.config['ground_truth_rate']})
            name = self.names[obj['id']]
            self.attempted.append(name)
            self.scenario.spawn_box(name, obj['start'], obj['size'], obj['color'], plugin_config=path)

    def update(self):
        now = self.now()
        if now <= 0 or not self.timestamps or not self.poses or not self.odometry:
            return
        if self.background_start is None:
            self.background_start = now
            self.get_logger().info('Recording background')
        if self.future is None and now >= self.background_start + self.config['background_duration']:
            self.future = self.pool.submit(self.spawn_all)
            self.get_logger().info('Spawning configured objects')
        if self.future is None or not self.future.done():
            return
        self.future.result()
        if self.motion_start is None:
            ready = [self.objects_dir / name / 'ready.json' for name in self.names]
            if not all(p.exists() for p in ready):
                return
            self.spawn_times = {name: json.loads(p.read_text())['spawn_time'] for name, p in zip(self.names, ready)}
            # allow plugins to observe the shared start before motion begins
            self.motion_start = now + max(1.0, self.config['settle_duration'])
            write_json(self.objects_dir / 'start.json', {'motion_start': self.motion_start})
            self.get_logger().info(f'All objects ready; motion starts at {self.motion_start:.3f}s')
        done = [self.objects_dir / name / 'done.json' for name in self.names]
        if all(p.exists() for p in done):
            self.motion_end = max(json.loads(p.read_text())['motion_end'] for p in done)
            if now >= self.motion_end + 0.5 and max(self.timestamps) >= self.motion_end:
                self.finished = True
                self.get_logger().info('Experiment complete')
        elif now > self.motion_start + self.config['duration'] + 5:
            raise RuntimeError('One or more trajectory plugins failed to complete')

    def save_csv(self, path, fields, rows):
        with open(path, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            writer.writerows(rows)

    def consolidate(self, source, destination, fields):
        rows = []
        for name in self.names:
            path = self.objects_dir / name / source
            if path.exists():
                with path.open() as file:
                    rows.extend(row for row in csv.DictReader(file) if all(row.get(k) is not None for k in fields))
        rows.sort(key=lambda row: (float(row['timestamp']), row['object_id']))
        self.save_csv(self.output_dir / destination, fields, ([row[k] for k in fields] for row in rows))

    def save(self):
        if self.ranges:
            first_spawn = min(self.spawn_times.values(), default=float('inf'))
            if not self.spawn_times and self.future is not None:
                first_spawn = self.background_start + self.config['background_duration']
            phases = ['background' if t < first_spawn else 'settling' if self.motion_start is None or t < self.motion_start else 'finished' if self.motion_end is not None and t > self.motion_end else 'motion' for t in self.timestamps]
            np.savez_compressed(self.output_dir / 'lidar_scans.npz', ranges=np.stack(self.ranges), timestamps=self.timestamps, phases=phases, **self.scan_params)
        fields = ['timestamp', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
        self.save_csv(self.output_dir / 'robot_pose.csv', fields, self.poses)
        self.save_csv(self.output_dir / 'odometry.csv', fields, self.odometry)
        self.consolidate('commands.csv', 'object_commands.csv', ['timestamp', 'object_id', 'x', 'y', 'z'])
        self.consolidate('ground_truth.csv', 'object_ground_truth.csv', ['timestamp', 'object_id', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
        write_json(self.output_dir / 'metadata.json', {'schema_version': 2, 'scenario': self.config, 'model_names': self.names, 'spawn_times': self.spawn_times, 'background_start': self.background_start, 'motion_start': self.motion_start, 'motion_end': self.motion_end, 'completed': self.finished, 'scan_count': len(self.timestamps), 'scan_params': self.scan_params, 'pose_frames': self.frames, 'lidar_translation': [0.004, 0.0, 0.139], 'lidar_yaw': math.pi / 2})
        self.get_logger().info(f'Saved {len(self.timestamps)} scans to {self.output_dir}')

    def cleanup(self):
        self.pool.shutdown(wait=True)
        for name in self.attempted:
            try:
                self.scenario.remove(name)
            except Exception as exc:
                self.get_logger().warning(f'Cleanup failed for {name}: {exc}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='configs/object_scenarios/multiple_objects.json')
    args = parser.parse_args()
    config = load_scenario(args.scenario)
    rclpy.init()
    node = ObjectMotionTest(config)
    last_time, last_progress = 0.0, time.monotonic()
    startup = last_progress
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
            node.update()
            now = node.now()
            if now > last_time:
                last_time, last_progress = now, time.monotonic()
            if time.monotonic() - last_progress > 120:
                raise RuntimeError('Simulation clock stalled')
            if node.motion_start is None and time.monotonic() - startup > 300:
                raise RuntimeError('Experiment initialization timed out; inspect Gazebo plugin logs')
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cleanup()
        finally:
            node.save()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
