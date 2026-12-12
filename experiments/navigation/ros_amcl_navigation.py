"""Navigate a static warehouse map using AMCL, A*, and regulated pure pursuit."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from irobot_create_msgs.msg import HazardDetectionVector
from tf2_ros import Buffer, TransformListener, TransformException

from robotics.static_map import StaticOccupancyMap
from robotics.path_planning import PathPlanner
from robotics.path_following import RegulatedPurePursuit
from robotics.navigation import NavigationCoordinator
from robotics.dynamic_obstacles import DynamicObstacleLayer


class PlanningGrid:
    """Adapt static map coordinates to the existing scalar planner interface."""
    def __init__(self, static_map):
        self.map = static_map
        self.grid = static_map.grid.copy()
        self.width, self.height = static_map.width, static_map.height
        self.resolution = static_map.resolution

    def world_to_grid(self, x, y):
        rows, cols, _ = self.map.world_to_grid([(x, y)])
        return int(rows[0]), int(cols[0])

    def grid_to_world(self, row, col):
        return tuple(self.map.grid_to_world([row], [col])[0])

    def in_bounds(self, row, col):
        return 0 <= row < self.height and 0 <= col < self.width


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9


def angle_error(a):
    return np.arctan2(np.sin(a), np.cos(a))


def interpolate(rows, times, max_gap=0.25):
    """Interpolate timestamped planar poses without extrapolating."""
    result = np.full((len(times), 3), np.nan)
    if len(rows) < 2:
        return result
    data = np.asarray(sorted(rows), dtype=float)
    _, indices = np.unique(data[:, 0], return_index=True)
    data = data[indices]
    if len(data) < 2:
        return result
    t = data[:, 0]
    right = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    valid = (times >= t[0]) & (times <= t[-1]) & (t[right] - t[right - 1] <= max_gap)
    for j in range(3):
        values = np.unwrap(data[:, j + 1]) if j == 2 else data[:, j + 1]
        result[valid, j] = np.interp(times[valid], t, values)
    return result


class NavigationExperiment(Node):
    def __init__(self, args):
        super().__init__('amcl_navigation_experiment', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.args = args
        self.static_map = StaticOccupancyMap(args.map)
        self.grid = PlanningGrid(self.static_map)
        self.planner = PathPlanner(self.grid, safety_margin=0.08)
        self.controller = RegulatedPurePursuit(lookahead_distance=0.35, max_speed=args.speed, max_angular_speed=0.6, goal_tolerance=0.08)
        self.nav = NavigationCoordinator(self.grid, self.planner, self.controller)
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.cmd = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.odom, self.truth, self.samples = [], [], []
        self.scan = None
        self.dynamic = DynamicObstacleLayer(self.static_map)
        self.last_observation = -math.inf
        self.last_costmap = -math.inf
        self.last_retry = -math.inf
        self.obstacle_updates = []
        self.replanned_paths = []
        self.live_stops = 0
        self.hazard = False
        self.start_time = None
        self.status = 'waiting'
        self.initial_path = []
        self.last_log = -math.inf
        self.perception = None
        if args.perception:
            from experiments.navigation.moving_perception_demo import MovingPerception
            self.perception = MovingPerception(self)
        self.create_subscription(Odometry, '/odom', lambda m: self.record(m, self.odom), qos_profile_sensor_data)
        self.create_subscription(Odometry, '/sim_ground_truth_pose', lambda m: self.record(m, self.truth), qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(HazardDetectionVector, '/hazard_detection', self.on_hazard, qos_profile_sensor_data)
        self.create_timer(0.1, self.control)
        self.get_logger().info('Waiting for fresh LiDAR, odometry and AMCL TF. Ground truth is evaluation-only.')

    def record(self, msg, target):
        p = msg.pose.pose
        target.append((stamp(msg), p.position.x, p.position.y, yaw(p.orientation)))

    def on_scan(self, msg):
        self.scan = msg

    def on_hazard(self, msg):
        # stop on physical bumper contact, not the known simulated cliff false positives
        if self.status == 'navigating' and any(d.type == 1 for d in msg.detections):
            self.hazard = True
            self.finish('bumper_contact')

    def publish(self, v=0.0, w=0.0):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        self.cmd.publish(msg)

    def finish(self, status):
        self.status = status
        self.publish()
        self.get_logger().info(f'Navigation finished: {status}')

    def scan_points(self):
        """Transform current laser returns into robot coordinates for a safety stop."""
        scan = self.scan
        tf = self.tf.lookup_transform('base_link', scan.header.frame_id, Time.from_msg(scan.header.stamp)).transform
        ranges = np.asarray(scan.ranges)
        valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        if not np.any(valid):
            return None
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment + yaw(tf.rotation)
        return np.column_stack((tf.translation.x + ranges[valid] * np.cos(angles[valid]), tf.translation.y + ranges[valid] * np.sin(angles[valid])))

    def control(self):
        if self.status not in ('waiting', 'navigating'):
            return
        now = self.get_clock().now().nanoseconds / 1e9
        if self.start_time is not None and now - self.start_time > self.args.timeout:
            self.finish('timeout')
            return
        if not self.odom or self.scan is None or not 0 <= now - self.odom[-1][0] <= 0.5 or not 0 <= now - stamp(self.scan) <= 0.5:
            self.publish()
            return
        try:
            # use the latest common transform timestamp, avoiding extrapolation into the future
            stamped = self.tf.lookup_transform('map', 'base_link', Time())
            t = Time.from_msg(stamped.header.stamp)
            if not 0 <= now - t.nanoseconds / 1e9 <= 0.5:
                self.publish()
                return
            tf = stamped.transform
            points = self.scan_points()
            scan_tf = self.tf.lookup_transform('map', 'base_link', Time.from_msg(self.scan.header.stamp)).transform
        except TransformException:
            self.publish()
            return
        if points is None:
            self.publish()
            return
        pose = (tf.translation.x, tf.translation.y, yaw(tf.rotation))
        # transform returns at acquisition time, not at the latest robot pose
        a = yaw(scan_tf.rotation)
        c, sn = math.cos(a), math.sin(a)
        map_points = points @ np.array([[c, sn], [-sn, c]]) + [scan_tf.translation.x, scan_tf.translation.y]
        scan_time = stamp(self.scan)
        if scan_time > self.last_observation:
            self.dynamic.observe(map_points, scan_time)
            self.last_observation = scan_time
        # throttle expensive full-map inflation while retaining the immediate safety check
        if now - self.last_costmap >= 0.5:
            self.last_costmap = now
            if self.dynamic.refresh(self.grid, now):
                self.nav.update_map()
                self.obstacle_updates.append((now, len(self.dynamic.active)))
        # express the scan in the current robot frame for swept-footprint testing
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        points = (map_points - pose[:2]) @ np.array([[c, -sn], [sn, c]])
        if self.status == 'waiting':
            self.publish()
            if not self.nav.start(pose, self.args.goal):
                self.finish(self.nav.status)
                return
            self.initial_path = list(self.controller.path)
            self.start_time = now
            self.status = 'navigating'
            if self.args.scene_dir:
                from robotics.object_scenario import write_json
                write_json(self.args.scene_dir / 'start.json', {'motion_start': now + 0.2})
            self.get_logger().info(f'Planned {len(self.initial_path)} cells from {pose} to {self.args.goal}')
            if self.args.plan_only:
                self.finish('plan_only')
                return
        if self.perception is not None:
            try:
                lidar_tf = self.tf.lookup_transform('base_link', self.scan.header.frame_id, Time.from_msg(self.scan.header.stamp)).transform
                self.perception.process(self.scan, (scan_tf.translation.x, scan_tf.translation.y, yaw(scan_tf.rotation)), (lidar_tf.translation.x, lidar_tf.translation.y, yaw(lidar_tf.rotation)), pose)
            except TransformException:
                pass
        # retry temporary blockages rather than terminating the navigation run
        previous_replans = self.nav.replans
        if self.nav.status != 'navigating' and self.nav.status != 'goal_reached' and now - self.last_retry >= 1.0:
            self.last_retry = now
            self.publish()
            self.nav.replans += 1
            self.nav.plan_route(pose)
        v, w = self.nav.compute_command(pose)
        if self.nav.replans > previous_replans and self.nav.status == 'navigating':
            self.replanned_paths.append((now, list(self.controller.path)))
            self.get_logger().info(f'Replanned route: {len(self.controller.path)} cells')
        # stop for live obstacles intersecting a conservative swept circular footprint
        radius = self.planner.robot_radius + 0.08
        unsafe = False
        for dt in np.linspace(0, 0.8, 9):
            x = v * dt if abs(w) < 1e-8 else v / w * math.sin(w * dt)
            y = 0.0 if abs(w) < 1e-8 else v / w * (1 - math.cos(w * dt))
            if np.any(np.hypot(points[:, 0] - x, points[:, 1] - y) < radius):
                unsafe = True
                break
        if unsafe and (abs(v) > 1e-8 or abs(w) > 1e-8):
            v, w = 0.0, 0.0
            self.publish()
            self.live_stops += 1
            # force an updated costmap before retrying a blocked route
            self.last_costmap = -math.inf
            self.nav.status = 'blocked'
        if not self.samples or t.nanoseconds / 1e9 > self.samples[-1][0]:
            self.samples.append((t.nanoseconds / 1e9, *pose, v, w, float(np.min(np.linalg.norm(points, axis=1)))))
        if self.nav.status == 'goal_reached' and self.status == 'navigating':
            self.finish(self.nav.status)
        if self.status == 'navigating':
            self.publish(v, w)
        if now - self.last_log >= 2:
            self.last_log = now
            self.get_logger().info(f'Pose ({pose[0]:.2f}, {pose[1]:.2f}), remaining {math.dist(pose[:2], self.args.goal):.2f} m, v={v:.2f}, w={w:.2f}')


def save_results(node, output):
    """Save synchronized trajectories, localization metrics and headless plots."""
    output.mkdir(parents=True, exist_ok=False)
    samples = np.asarray(node.samples, dtype=float).reshape(-1, 7)
    times = samples[:, 0]
    odom = interpolate(node.odom, times)
    truth = interpolate(node.truth, times)
    estimated = samples[:, 1:4]
    metrics = {'status': node.status, 'goal_m': list(node.args.goal), 'replans': node.nav.replans, 'control_samples': len(samples), 'frame_assumption': 'warehouse, initial odom and map axes aligned; no fitted trajectory alignment', 'ground_truth_frame': 'warehouse', 'ground_truth_child': 'turtlebot4', 'localization': {}}
    for name, poses in [('amcl', estimated), ('odometry', odom)]:
        valid = np.isfinite(poses).all(axis=1) & np.isfinite(truth).all(axis=1)
        error = np.linalg.norm(poses[valid, :2] - truth[valid, :2], axis=1)
        heading = np.degrees(angle_error(poses[valid, 2] - truth[valid, 2]))
        metrics['localization'][name] = {'matched_samples': int(valid.sum()), 'ate_rmse_m': float(np.sqrt(np.mean(error**2))) if len(error) else None, 'heading_rmse_deg': float(np.sqrt(np.mean(heading**2))) if len(error) else None}
    if len(samples):
        metrics['duration_sim_s'] = float(times[-1] - times[0])
        metrics['estimated_goal_error_m'] = math.dist(estimated[-1, :2], node.args.goal)
        metrics['ground_truth_goal_error_m'] = math.dist(truth[-1, :2], node.args.goal) if np.isfinite(truth[-1]).all() else None
        metrics['minimum_lidar_return_distance_m'] = float(samples[:, -1].min())
    metrics.update({'dynamic_costmap_updates': len(node.obstacle_updates), 'live_safety_stop_samples': node.live_stops, 'successful_replans': len(node.replanned_paths), 'bumper_contact': node.hazard})
    np.savetxt(output / 'dynamic_obstacles.csv', np.asarray(node.obstacle_updates).reshape(-1, 2), delimiter=',', header='time,occupied_cells', comments='')
    with (output / 'replanned_paths.csv').open('w') as f:
        f.write('time,x,y\n')
        for t, path in node.replanned_paths:
            for x, y in path:
                f.write(f'{t},{x},{y}\n')
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    np.savetxt(output / 'trajectory.csv', np.column_stack((samples, odom, truth)), delimiter=',', header='time,amcl_x,amcl_y,amcl_yaw,v,w,min_scan_distance,odom_x,odom_y,odom_yaw,gt_x,gt_y,gt_yaw', comments='')
    np.savetxt(output / 'planned_path.csv', np.asarray(node.initial_path).reshape(-1, 2), delimiter=',', header='x,y', comments='')
    for name, rows in [('odometry_raw', node.odom), ('ground_truth_raw', node.truth)]:
        np.savetxt(output / f'{name}.csv', np.asarray(rows).reshape(-1, 4), delimiter=',', header='time,x,y,yaw', comments='')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Affine2D
    m = node.static_map
    path = np.asarray(node.initial_path).reshape(-1, 2)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = np.where(m.grid == 1, 0.15, np.where(m.grid == 0, 1.0, 0.65))
    transform = Affine2D().rotate(m.origin[2]).translate(*m.origin[:2]) + ax.transData
    ax.imshow(image, origin='lower', extent=(0, m.width*m.resolution, 0, m.height*m.resolution), cmap='gray', vmin=0, vmax=1, transform=transform)
    ax.plot(path[:, 0], path[:, 1], '--', label='A* path')
    for name, poses in [('AMCL', estimated), ('Odometry', odom), ('Ground truth', truth)]:
        ax.plot(poses[:, 0], poses[:, 1], label=name)
    for i, (_, route) in enumerate(node.replanned_paths):
        route = np.asarray(route)
        ax.plot(route[:, 0], route[:, 1], ':', color='tab:orange', alpha=0.5, label='Replanned routes' if i == 0 else None)
    ax.scatter(*node.args.goal, marker='*', s=100, label='Goal')
    focus = np.vstack((path, estimated[:, :2], np.asarray(node.args.goal).reshape(1, 2)))
    ax.set_xlim(focus[:, 0].min()-1, focus[:, 0].max()+1)
    ax.set_ylim(focus[:, 1].min()-1, focus[:, 1].max()+1)
    ax.set_aspect('equal'); ax.set_xlabel('Map x (m)'); ax.set_ylabel('Map y (m)'); ax.legend(); fig.tight_layout()
    fig.savefig(output / 'trajectory.png', dpi=160)
    if len(samples):
        from matplotlib.animation import FuncAnimation, PillowWriter
        line, = ax.plot([], [], color='tab:blue', linewidth=2)
        robot, = ax.plot([], [], 'o', color='tab:blue')
        # hide full estimated path during animation
        ax.lines[1].set_visible(False); ax.lines[2].set_visible(False); ax.lines[3].set_visible(False)
        frames = np.unique(np.r_[np.arange(0, len(samples), max(1, len(samples)//150)), len(samples)-1])
        def draw(i):
            line.set_data(estimated[:i+1, 0], estimated[:i+1, 1]); robot.set_data([estimated[i, 0]], [estimated[i, 1]])
            ax.set_title(f'Simulation elapsed: {times[i]-times[0]:.1f} s')
            return line, robot
        FuncAnimation(fig, draw, frames=frames, interval=100).save(output / 'navigation.gif', writer=PillowWriter(fps=max(1, min(10, len(frames) / max(times[-1]-times[0], 0.1)))))
    plt.close(fig)
    if len(samples):
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, poses in [('AMCL', estimated), ('Odometry', odom)]:
            ax.plot(times-times[0], np.linalg.norm(poses[:, :2]-truth[:, :2], axis=1), label=name)
        ax.set_xlabel('Simulation time (s)'); ax.set_ylabel('Position error (m)'); ax.legend(); fig.tight_layout(); fig.savefig(output / 'localization_error.png', dpi=160); plt.close(fig)
    if node.perception is not None:
        node.perception.save(output)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f'Results saved to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', default='maps/warehouse.yaml')
    parser.add_argument('--goal', nargs=2, type=float, required=True)
    parser.add_argument('--speed', type=float, default=0.15)
    parser.add_argument('--timeout', type=float, default=120.0, help='Maximum simulated navigation seconds')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--perception', action='store_true')
    parser.add_argument('--scene-dir', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/navigation') / time.strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not 0 < args.speed <= 0.3 or args.timeout <= 0 or not np.isfinite(args.goal).all():
        parser.error('Invalid speed, timeout or goal')
    if args.output.exists():
        parser.error('Output already exists; choose a new path')
    rclpy.init()
    node = NavigationExperiment(args)
    last_clock, last_progress = 0, time.monotonic()
    waiting_since = last_progress
    try:
        while rclpy.ok() and node.status in ('waiting', 'navigating'):
            rclpy.spin_once(node, timeout_sec=0.1)
            clock = node.get_clock().now().nanoseconds
            if clock != last_clock:
                last_clock, last_progress = clock, time.monotonic()
            if time.monotonic() - last_progress > 20 or (node.status == 'waiting' and time.monotonic()-waiting_since > 90):
                node.finish('input_or_clock_timeout')
    except KeyboardInterrupt:
        node.status = 'interrupted'
    finally:
        if rclpy.ok():
            for _ in range(5):
                node.publish(); time.sleep(0.05)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        save_results(node, args.output)


if __name__ == '__main__':
    main()
