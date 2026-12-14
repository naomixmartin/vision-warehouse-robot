"""Explore an unknown warehouse using SLAM Toolbox, A*, and regulated pure pursuit."""
import argparse
import csv
from collections import deque
import json
import math
import subprocess
import re
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from irobot_create_msgs.msg import HazardDetectionVector
from tf2_ros import Buffer, TransformListener, TransformException

from robotics.exploration_checkpoint import state_of, restore_state, read_checkpoint, commit_checkpoint
from robotics.live_map import LiveOccupancyGrid, save_map
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit
from robotics.navigation import NavigationCoordinator
from robotics.exploration import ExplorationCoordinator
from robotics.docking import ensure_undocked


def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def stamp(msg):
    return msg.header.stamp.sec+msg.header.stamp.nanosec/1e9


def pose_of(transform):
    return transform.translation.x, transform.translation.y, yaw(transform.rotation)


def rotation(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])




class ToolboxExplorer(Node):
    """Navigate using live SLAM map snapshots and timestamped sensor transforms."""

    def __init__(self, args):
        super().__init__('toolbox_explorer', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.args = args
        self.resume_state = args.resume_state
        self.last_graph_checkpoint = -math.inf
        self.initial_pose = None if self.resume_state is None else self.resume_state.get("initial_pose")
        self.raw = self.grid = self.planner = self.nav = self.exploration = None
        self.scans = deque(maxlen=20)
        self.odom = None
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.cmd = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/sim_ground_truth_pose', self.on_truth, qos_profile_sensor_data)
        self.create_subscription(HazardDetectionVector, '/hazard_detection', self.on_hazard, qos_profile_sensor_data)
        self.status = 'waiting'
        self.map_version = 0
        self.map_dirty = False
        self.map_received = None
        self.last_costmap = -math.inf
        self.last_log = self.last_checkpoint = self.last_snapshot = -math.inf
        self.started = None
        self.started_wall = None
        self.finished_wall = None
        self.last_valid_inputs = None
        self.next_goal_map = 0
        self.terminal_count = 0
        self.invalid_cell_updates = 0
        self.progress = None
        self.blocked_since = None
        self.trajectory, self.truth, self.events, self.coverage = [], [], [], []
        self.live_stops = self.total_replans = 0
        self.distance_traveled = 0.0
        self.active_cells = set()
        self.get_logger().info('Waiting for SLAM Toolbox /map, map TF, odometry and LiDAR.')

    def on_map(self, msg):
        if msg.header.frame_id != 'map' or not msg.info.width or not msg.info.height:
            return
        p = msg.info.origin
        origin = (p.position.x, p.position.y, yaw(p.orientation))
        values = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        if self.raw is None:
            self.raw = LiveOccupancyGrid(values, msg.info.resolution, origin)
            self.grid = LiveOccupancyGrid(values, msg.info.resolution, origin)
            self.planner = PathPlanner(self.grid, safety_margin=0.08, inflate_unknown=False, allow_unknown=True, unknown_weight=2.0)
            controller = RegulatedPurePursuit(lookahead_distance=0.35, max_speed=self.args.speed, max_angular_speed=0.6, goal_tolerance=0.08)
            self.nav = NavigationCoordinator(self.grid, self.planner, controller)
            self.exploration = ExplorationCoordinator(self.raw, self.nav, min_frontier_size=self.args.min_frontier_size, coarse_to_fine=True)
            if self.resume_state is not None:
                restore_state(self.exploration, self.resume_state["exploration"])
                self.resume_state = None
        else:
            self.raw.replace(values, msg.info.resolution, origin)
        self.map_version += 1
        self.map_dirty = True
        self.map_received = self.get_clock().now().nanoseconds/1e9
        free = int(np.count_nonzero(self.raw.grid == 0))
        occupied = int(np.count_nonzero(self.raw.grid == 1))
        area = self.raw.resolution**2
        self.coverage.append((self.map_received, self.map_version, free, occupied, free*area, (free+occupied)*area))

    def on_scan(self, msg):
        self.scans.append(msg)

    def on_odom(self, msg):
        self.odom = msg

    def on_truth(self, msg):
        p = msg.pose.pose
        self.truth.append((stamp(msg), p.position.x, p.position.y, yaw(p.orientation)))

    def on_hazard(self, msg):
        if self.status == 'exploring' and any(d.type == 1 for d in msg.detections):
            self.finish('bumper_contact')

    def publish(self, v=0.0, w=0.0):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        self.cmd.publish(msg)

    def event(self, now, message):
        self.events.append((now, message))
        self.get_logger().info(message)

    def finish(self, status):
        self.status = status
        self.publish()
        self.get_logger().info(f'Exploration finished: {status}')

    def sensor_geometry(self, now):
        """Return current pose and scan endpoints at their acquisition time."""
        if not self.scans or self.odom is None or not 0 <= now-stamp(self.odom) <= 0.5:
            return None
        try:
            current = self.tf.lookup_transform('map', 'base_link', Time())
            if not 0 <= now-stamp(current) <= 0.5:
                return None
            odom_base = self.tf.lookup_transform('odom', 'base_link', Time.from_msg(current.header.stamp)).transform
        except TransformException:
            return None
        pose = pose_of(current.transform)
        odom_pose = pose_of(odom_base)
        # permit a recent older scan when the latest scan has not yet acquired a TF
        for scan in reversed(self.scans):
            if not 0 <= now-stamp(scan) <= 0.5:
                continue
            ranges = np.asarray(scan.ranges)
            valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
            if not np.any(valid):
                continue
            try:
                t = Time.from_msg(scan.header.stamp)
                map_laser = self.tf.lookup_transform('map', scan.header.frame_id, t).transform
                odom_laser = self.tf.lookup_transform('odom', scan.header.frame_id, t).transform
            except TransformException:
                continue
            angles = scan.angle_min+np.flatnonzero(valid)*scan.angle_increment
            laser_points = np.column_stack((ranges[valid]*np.cos(angles), ranges[valid]*np.sin(angles)))
            sensor = pose_of(map_laser)
            points = laser_points @ rotation(sensor[2]).T + sensor[:2]
            sensor = pose_of(odom_laser)
            odom_points = laser_points @ rotation(sensor[2]).T + sensor[:2]
            # relative odometry geometry keeps live safety independent of SLAM loop-closure jumps
            local = (odom_points-odom_pose[:2]) @ rotation(odom_pose[2])
            return pose, points, local
        return None

    def refresh_planning_map(self, points, now):
        """Rebuild the temporary obstacle overlay from current scan and map geometry."""
        if not self.map_dirty and now-self.last_costmap < 0.5:
            return False
        changed = self.map_dirty
        if self.map_dirty:
            self.grid.replace(np.where(self.raw.grid == 1, 100, self.raw.grid), self.raw.resolution, self.raw.origin)
            self.obstacle_distance = distance_transform_edt(self.raw.grid != 1)*self.raw.resolution if np.any(self.raw.grid == 1) else np.full(self.raw.grid.shape, np.inf)
            self.active_cells.clear()
        cells = set()
        for x, y in points:
            r, c = self.grid.world_to_grid(x, y)
            if self.grid.in_bounds(r, c) and self.raw.grid[r, c] <= 0 and self.obstacle_distance[r, c] > 0.12:
                cells.add((r, c))
        if cells != self.active_cells:
            for r, c in self.active_cells-cells:
                self.grid.grid[r, c] = self.raw.grid[r, c]
            for r, c in cells-self.active_cells:
                self.grid.grid[r, c] = 1
            self.active_cells = cells
            changed = True
        self.map_dirty = False
        self.last_costmap = now
        return changed

    def safe(self, points, v, w):
        """Check a conservative swept circular footprint against fresh LiDAR."""
        radius = self.planner.robot_radius+0.08
        for dt in np.linspace(0, 0.8, 9):
            x = v*dt if abs(w) < 1e-8 else v/w*math.sin(w*dt)
            y = 0.0 if abs(w) < 1e-8 else v/w*(1-math.cos(w*dt))
            if np.any(np.hypot(points[:, 0]-x, points[:, 1]-y) < radius):
                return False
        return True

    def checkpoint(self, now, snapshot=False, full=True):
        if self.raw is None:
            return
        if full:
            save_map(self.raw, self.args.output)
            np.savetxt(self.args.output/'trajectory.csv', np.asarray(self.trajectory).reshape(-1, 7), delimiter=',', header='time,x,y,yaw,v,w,min_scan_distance', comments='')
            np.savetxt(self.args.output/'coverage.csv', np.asarray(self.coverage).reshape(-1, 6), delimiter=',', header='time,map_version,free_cells,occupied_cells,free_area_m2,known_area_m2', comments='')
        if snapshot:
            directory = self.args.output/'snapshots'
            directory.mkdir(exist_ok=True)
            np.savez_compressed(directory/f'{self.map_version:07d}_{len(self.trajectory):07d}.npz', grid=self.raw.grid, resolution=self.raw.resolution, origin=self.raw.origin, time=now, pose=np.asarray(self.trajectory[-1][1:4]) if self.trajectory else np.full(3, np.nan), path=np.asarray(self.nav.controller.path).reshape(-1, 2), goal=np.asarray(self.exploration.goal if self.exploration.goal is not None else (np.nan, np.nan)))

    def control(self):
        if self.status not in ('waiting', 'exploring'):
            return
        now = self.get_clock().now().nanoseconds/1e9
        if self.args.timeout > 0 and self.started is not None and now-self.started >= self.args.timeout:
            self.finish('timeout')
            return
        if self.last_valid_inputs is not None and now-self.last_valid_inputs > 30:
            self.finish('stale_inputs')
            return
        if self.raw is None or self.map_received is None or not 0 <= now-self.map_received <= 20:
            self.publish()
            self.progress = self.blocked_since = None
            return
        geometry = self.sensor_geometry(now)
        if geometry is None:
            self.publish()
            self.progress = self.blocked_since = None
            return
        self.last_valid_inputs = now
        pose, points, local = geometry
        if self.started is None:
            self.started = now
            self.started_wall = time.monotonic()
            if self.initial_pose is None:
                self.initial_pose = list(pose)
            self.status = 'exploring'
            self.event(now, f'Starting autonomous exploration at {pose}')
        changed = self.refresh_planning_map(points, now)
        exp = self.exploration
        previous_status, previous_goal, previous_replans, previous_stage = exp.status, exp.goal, self.nav.replans, exp.stage
        v = w = 0.0
        if exp.status in ('idle', 'waiting_for_map') and self.map_version < self.next_goal_map:
            if changed:
                self.nav.update_map()
        else:
            if exp.status in ('complete', 'stalled'):
                exp.resume()
            v, w = exp.step(pose, map_updated=changed)
            if exp.status in ('complete', 'stalled'):
                self.terminal_count += 1
                if self.terminal_count >= 3:
                    self.finish(exp.status)
                else:
                    self.next_goal_map = self.map_version+1
                    self.event(now, f'No reachable goal ({exp.status}); waiting for a fresh SLAM map ({self.terminal_count}/3)')
                    exp.resume()
            elif exp.status == 'exploring':
                self.terminal_count = 0
                self.invalid_cell_updates = 0
            elif exp.status == 'waiting_for_map':
                self.invalid_cell_updates += 1
                self.next_goal_map = self.map_version+1
                if self.invalid_cell_updates >= 3:
                    self.finish('robot_in_occupied_or_outside_map')
                else:
                    self.event(now, 'Robot cell is occupied or outside map; waiting for a fresh SLAM map')
            else:
                self.invalid_cell_updates = 0
            if previous_status == 'exploring' and exp.status == 'idle':
                self.next_goal_map = self.map_version+1
        if previous_stage != exp.stage:
            self.terminal_count = 0
            self.next_goal_map = self.map_version+1
        if previous_goal != exp.goal:
            self.progress = self.blocked_since = None
            if exp.goal is not None:
                self.event(now, f'New frontier goal: {exp.goal}')
        self.total_replans += max(0, self.nav.replans-previous_replans) if previous_goal == exp.goal else 0
        if exp.last_event:
            self.event(now, exp.last_event)
            exp.last_event = None
        if exp.status == 'exploring' and self.status == 'exploring':
            if (abs(v) > 1e-8 or abs(w) > 1e-8) and not self.safe(local, v, w):
                v = w = 0.0
                self.live_stops += 1
                self.last_costmap = -math.inf
                if self.blocked_since is None:
                    self.blocked_since = now
                elif now-self.blocked_since >= 5.0:
                    exp.recover(pose, 'live_lidar_blockage')
                    self.blocked_since = self.progress = None
            else:
                self.blocked_since = None
            if self.progress is None:
                self.progress = (now, pose)
            else:
                t, old = self.progress
                if math.dist(pose[:2], old[:2]) >= 0.05 or abs(math.atan2(math.sin(pose[2]-old[2]), math.cos(pose[2]-old[2]))) >= 0.15:
                    self.progress = (now, pose)
                elif now-t >= 15.0:
                    v = w = 0.0
                    exp.recover(pose, 'insufficient_motion')
                    self.progress = None
        else:
            v = w = 0.0
            self.progress = self.blocked_since = None
        if previous_status == "exploring" and exp.status == "idle":
            self.next_goal_map = self.map_version+1
            v = w = 0.0
        if self.trajectory:
            self.distance_traveled += math.dist(pose[:2], self.trajectory[-1][1:3])
        self.trajectory.append((now, *pose, v, w, float(np.min(np.linalg.norm(local, axis=1)))))
        self.publish(v, w)
        if now-self.last_log >= 5:
            self.last_log = now
            self.get_logger().info(f'Pose ({pose[0]:.2f}, {pose[1]:.2f}), stage={exp.stage}, goal={exp.goal}, status={exp.status}, free area={self.coverage[-1][4]:.1f} m², v={v:.3f}, w={w:.3f}')
        if now-self.last_snapshot >= 10:
            self.last_snapshot = now
            self.checkpoint(now, snapshot=True, full=False)
        if now-self.last_checkpoint >= 30:
            self.last_checkpoint = now
            self.checkpoint(now)

    def graph_checkpoint(self):
        """Stop motion and serialize the SLAM graph outside the control callback."""
        self.last_graph_checkpoint = time.monotonic()
        if self.raw is None or not self.trajectory:
            return
        for _ in range(5):
            self.publish()
            time.sleep(0.05)
        state = {'version': 1, 'exploration': state_of(self.exploration), 'pose': list(self.trajectory[-1][1:4]), 'initial_pose': self.initial_pose, 'status': self.status, 'sim_time': self.trajectory[-1][0]}
        def serialize(path):
            result = subprocess.run(['ros2', 'service', 'call', '/slam_toolbox/serialize_map', 'slam_toolbox/srv/SerializePoseGraph', json.dumps({'filename': str(path)})], capture_output=True, text=True, timeout=180, start_new_session=True)
            if result.returncode or not re.search(r'result=0\b', result.stdout):
                raise RuntimeError(result.stdout + result.stderr)
        try:
            directory = commit_checkpoint(self.args.output/'checkpoints', state, serialize, lambda d: save_map(self.raw, d))
            self.get_logger().info(f'SLAM checkpoint saved: {directory}')
        except Exception as exc:
            self.get_logger().error(f'SLAM checkpoint failed; previous checkpoint retained: {exc}')
        self.progress = self.blocked_since = None
        self.last_graph_checkpoint = time.monotonic()

    def save(self):
        now = self.get_clock().now().nanoseconds/1e9
        self.checkpoint(now, snapshot=True)
        np.savetxt(self.args.output/'ground_truth_raw.csv', np.asarray(self.truth).reshape(-1, 4), delimiter=',', header='time,x,y,yaw', comments='')
        with (self.args.output/'events.csv').open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['time', 'event']); writer.writerows(self.events)
        exp = self.exploration
        metrics = {'status': self.status, 'duration_sim_s': self.trajectory[-1][0]-self.started if self.trajectory else 0.0, 'map_updates': self.map_version, 'goals_reached': len(exp.visited_goals) if exp else 0, 'failed_goals_remaining': len(exp.failed_goals) if exp else 0, 'recoveries': exp.total_recoveries if exp else 0, 'replans': self.total_replans, 'live_safety_stops': self.live_stops, 'map_frame_travel_m': self.distance_traveled, 'known_area_m2': self.coverage[-1][-1] if self.coverage else 0.0, 'free_area_m2': self.coverage[-1][-2] if self.coverage else 0.0, 'bumper_contact': self.status == 'bumper_contact'}
        metrics["duration_wall_s"] = max(0.0, (self.finished_wall or time.monotonic())-self.started_wall) if self.started_wall is not None else 0.0
        metrics["real_time_factor"] = metrics["duration_sim_s"]/metrics["duration_wall_s"] if metrics["duration_wall_s"] > 0 else None
        if exp is not None:
            metrics.update({'exploration_stage': exp.stage, 'goals_reached_by_stage': exp.stage_goals, 'fine_goals_assessed': sum(row[2] == 'reached' for row in exp.goal_outcomes), 'fine_failed_attempts': sum(row[2] == 'failed' for row in exp.goal_outcomes), 'fine_excluded_viewpoints': len(exp.fine_records)})
            with (self.args.output/'fine_goal_outcomes.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['x', 'y', 'outcome', 'new_known_samples', 'approx_local_gain_m2'])
                writer.writerows(exp.goal_outcomes)
        (self.args.output/'metrics.json').write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2), flush=True)
        print(f'Results saved to {self.args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed', type=float, default=0.15)
    parser.add_argument('--timeout', type=float, default=0.0, help='Maximum exploration time in simulation seconds (0 disables)')
    parser.add_argument('--min-frontier-size', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Path('results/exploration')/time.strftime('%Y%m%d_%H%M%S'))
    parser.add_argument("--checkpoint-interval", type=float, default=300, help="Pose graph checkpoint interval in wall seconds")
    parser.add_argument("--resume", type=Path, help="Checkpoint directory or checkpoints root; SLAM graph must already be loaded")
    args = parser.parse_args()
    args.resume_state = read_checkpoint(args.resume)[1] if args.resume else None
    if not 0 < args.speed <= 0.3 or args.timeout < 0 or args.min_frontier_size < 1 or args.checkpoint_interval <= 0:
        parser.error('Invalid exploration parameters')
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = ToolboxExplorer(args)
    try:
        ensure_undocked(node)
        node.create_timer(0.1, node.control)
        last_clock, last_progress, waiting = 0, time.monotonic(), time.monotonic()
        while rclpy.ok() and node.status in ('waiting', 'exploring'):
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.status == "exploring" and node.trajectory and time.monotonic()-node.last_graph_checkpoint >= args.checkpoint_interval:
                node.graph_checkpoint()
                last_progress = time.monotonic()
            clock = node.get_clock().now().nanoseconds
            if clock != last_clock:
                last_clock, last_progress = clock, time.monotonic()
            if time.monotonic()-last_progress > 120 or (node.status == 'waiting' and time.monotonic()-waiting > 300):
                node.finish('input_or_clock_timeout')
    except KeyboardInterrupt:
        node.status = 'interrupted'
    except Exception:
        node.status = 'error'
        raise
    finally:
        node.finished_wall = time.monotonic()
        if rclpy.ok():
            for _ in range(5):
                node.publish(); time.sleep(0.05)
        try:
            if rclpy.ok():
                node.graph_checkpoint()
            node.save()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
