"""Record moving-robot perception alongside the navigation experiment."""
import csv
import json
import math
from collections import deque
from pathlib import Path
import time
import uuid
import tempfile
import zipfile

import numpy as np
from robotics.lidar_detection import LidarDetector
from robotics.moving_perception import AppearanceLidarTracker, MotionVerifier, attach_appearance, decode_image, UncertaintyMap
from robotics.object_scenario import ObjectScenario, load_scenario, write_json


def clear_segment(static_map, start, end, clearance=0.35):
    """Check a straight segment against known free cells and static clearance."""
    points = np.linspace(start[:2], end[:2], max(2, int(np.linalg.norm(np.asarray(end[:2])-start[:2]) / (static_map.resolution/2))+1))
    rows, cols, valid = static_map.world_to_grid(points)
    return bool(valid.all() and static_map.free[rows, cols].all() and (static_map.obstacle_distance[rows, cols] >= clearance).all())


def default_pedestrians(static_map, goal):
    """Choose two staggered approaching pedestrians on free parallel lanes."""
    if abs(goal[1]) > 0.1 or goal[0] > -1.8:
        raise ValueError('Default pedestrian scene requires a negative-X goal; provide --scenario for other routes')
    objects = []
    for i, side in enumerate((1, -1)):
        # stagger arrival times and keep the robot corridor clear
        starts = (goal[0]+0.35+0.55*i, goal[0]-0.15+0.35*i, goal[0]-0.5) if goal[0] <= -3 else (goal[0]-0.5,)
        ends = (-0.75, -0.9)
        found = False
        for offset in (0.85, 1.05, 1.25, 0.70):
            for start_x in starts:
                for end_x in ends:
                    start, end = [start_x, side*offset, 1.0], [end_x, side*offset, 1.0]
                    if end_x-start_x < 0.8 or not clear_segment(static_map, start, end):
                        continue
                    color = ([0.8, 0.15, 0.15, 1.0], [0.15, 0.35, 0.8, 1.0])[i]
                    objects.append({'id': f'pedestrian_{i+1}', 'kind': 'actor', 'start': start, 'end': end, 'size': [0.6, 0.6, 1.8], 'color': color, 'sweater_color': color, 'speed': 0.38 + 0.10*i, 'start_delay': 0.0, 'animation_speed': 0.65, 'yaw_offset': 0.0, 'scale': 1.0})
                    found = True
                    break
                if found:
                    break
            if found:
                break
    if len(objects) != 2:
        raise RuntimeError('Could not find two clear pedestrian routes beside the navigation corridor; supply --scenario')
    return objects


def select_goal(static_map):
    """Prefer a longer straight corridor with two valid pedestrian lanes."""
    for x in (-5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0):
        goal = [x, 0.0]
        if not clear_segment(static_map, [-0.32, 0.0], goal):
            continue
        try:
            default_pedestrians(static_map, goal)
        except RuntimeError:
            continue
        return goal
    raise RuntimeError('No validated straight demo corridor found on the static map')


class DemoScene:
    """Reuse the trajectory plugin and its shared simulation-time start signal."""
    def __init__(self, directory, static_map, goal, duration, scenario=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self.scenario = ObjectScenario()
        self.objects = load_scenario(scenario)['objects'] if scenario else default_pedestrians(static_map, goal)
        self.duration = duration
        self.names = {}
        self.start_time = None

    def spawn(self, timeout):
        for obj in self.objects:
            folder = self.directory / obj['id']
            folder.mkdir()
            config = folder / 'config.json'
            write_json(config, {'object': obj, 'duration': self.duration, 'ground_truth_rate': 20.0})
            name = f'nav_{uuid.uuid4().hex[:8]}_{obj["id"]}'
            self.names[name] = obj.get('kind', 'box')
            self.scenario.spawn_object(name, obj, config)
        deadline = time.monotonic() + timeout
        while not all((self.directory / obj['id'] / 'ready.json').exists() for obj in self.objects):
            if time.monotonic() > deadline:
                raise RuntimeError('Pedestrian plugin readiness timed out; check Gazebo PYTHONPATH and plugin logs')
            time.sleep(0.5)
        print('Pedestrians ready; awaiting navigation start.', flush=True)

    def close(self):
        for name, kind in self.names.items():
            try:
                if kind == 'actor':
                    self.scenario._request('remove', 'gz.msgs.Entity', f'name: {json.dumps(name)}, type: ACTOR')
                else:
                    self.scenario.remove(name)
            except Exception as exc:
                print(f'Actor cleanup warning: {exc}; restart Gazebo before next run', flush=True)


class MovingPerception:
    """Process fresh scans with optional aligned image cues and store lightweight previews."""
    def __init__(self, node):
        from sensor_msgs.msg import Image, CameraInfo
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from rclpy.qos import qos_profile_sensor_data
        self.node = node
        self.uncertainty_map = UncertaintyMap(node.static_map)
        self.detector = LidarDetector(self.uncertainty_map, tolerance=0.12, clustering='dbscan', epsilon=0.6, max_extent=None, ray_filter=True, track_guided=True, include_geometry=True)
        self.tracker = AppearanceLidarTracker(measurement_std=0.25, acceleration_std=0.8, max_age=1.2, min_hits=3, distance_gate=0.65, mahalanobis_gate=9.21)
        self.motion = MotionVerifier()
        self.rgb, self.depth = deque(maxlen=12), deque(maxlen=12)
        self.info = None
        self.covariances = deque(maxlen=100)
        self.public_ids = {}
        self.raw_scans, self.raw_poses, self.raw_covariances, self.raw_stats = [], [], [], []
        self.scan_parameters = []
        # spool synchronized images to disk rather than holding every depth frame in memory
        self.camera_recording = tempfile.TemporaryDirectory(prefix='warehouse_rgbd_')
        self.camera_records = []
        self.recording_error = None
        node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self.on_covariance, qos_profile_sensor_data)
        self.last = -math.inf
        self.previews, self.rows, self.detections = [], [], []
        self.processed = self.camera_frames = self.color_detections = self.camera_skipped = 0
        self.last_preview = -math.inf
        node.create_subscription(Image, '/oakd/rgb/preview/image_raw', lambda msg: self.rgb.append(msg), qos_profile_sensor_data)
        node.create_subscription(Image, '/oakd/rgb/preview/depth', lambda msg: self.depth.append(msg), qos_profile_sensor_data)
        node.create_subscription(CameraInfo, '/oakd/rgb/preview/camera_info', self.on_info, qos_profile_sensor_data)

    def on_covariance(self, msg):
        if msg.header.frame_id != "map":
            return
        cov = np.asarray(msg.pose.covariance).reshape(6, 6)[np.ix_([0, 1, 5], [0, 1, 5])]
        if np.isfinite(cov).all() and np.linalg.eigvalsh((cov + cov.T) / 2).min() >= -1e-9:
            self.covariances.append((self.stamp(msg), (cov + cov.T) / 2))

    def on_info(self, msg):
        self.info = msg

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec/1e9

    def nearest(self, queue, t, gap=0.08):
        msg = min(queue, key=lambda m: abs(self.stamp(m)-t), default=None)
        return msg if msg is not None and abs(self.stamp(msg)-t) <= gap else None

    def image_data(self, timestamp):
        from rclpy.time import Time
        from tf2_ros import TransformException
        rgb_msg = self.nearest(self.rgb, timestamp)
        if rgb_msg is None or self.info is None or self.info.header.frame_id != rgb_msg.header.frame_id or any(abs(x) > 1e-6 for x in self.info.d):
            return None, None, None, float('nan'), float('nan')
        if (self.info.width, self.info.height) != (rgb_msg.width, rgb_msg.height):
            return None, None, None, float('nan'), float('nan')
        try:
            tf = self.node.tf.lookup_transform(rgb_msg.header.frame_id, 'map', Time.from_msg(rgb_msg.header.stamp)).transform
            rgb = decode_image(rgb_msg)
            depth_msg = self.nearest(self.depth, self.stamp(rgb_msg), 0.05)
            depth = decode_image(depth_msg) if depth_msg is not None and depth_msg.header.frame_id == rgb_msg.header.frame_id else None
            return rgb, depth, tf, self.stamp(rgb_msg), self.stamp(depth_msg) if depth is not None else float('nan')
        except (TransformException, ValueError):
            return None, None, None, float('nan'), float('nan')

    def record_camera(self, timestamp, rgb, depth, transform, rgb_stamp, depth_stamp, lidar_height):
        """Save lossless synchronized images and calibration for offline replay."""
        if self.recording_error is not None:
            return
        q, t = transform.rotation, transform.translation
        name = f'{self.processed:06d}.npz'
        path = Path(self.camera_recording.name) / name
        try:
            np.savez(path, scan_timestamp=timestamp, rgb_timestamp=rgb_stamp, depth_timestamp=depth_stamp, rgb=rgb, depth=depth if depth is not None else np.empty((0, 0), dtype=np.float32), k=np.asarray(self.info.k).reshape(3, 3), map_to_optical_translation=np.array([t.x, t.y, t.z]), map_to_optical_quaternion_xyzw=np.array([q.x, q.y, q.z, q.w]), lidar_height=np.nan if lidar_height is None else lidar_height)
            self.camera_records.append(path)
        except OSError as exc:
            self.recording_error = str(exc)
            self.node.get_logger().warning(f'RGB-D recording disabled after disk error: {exc}')

    def process(self, scan, scan_pose, lidar_pose, robot_pose):
        t = self.stamp(scan)
        if t <= self.last or t-self.last < 0.09:
            return
        self.last = t
        params = {key: getattr(scan, key) for key in ('angle_min', 'angle_increment', 'range_min', 'range_max')}
        # use the most recent covariance at or before scan acquisition; stale estimates fall back to fixed tolerance
        candidates = [(stamp, cov) for stamp, cov in self.covariances if 0 <= t-stamp <= 2.0]
        cov_stamp, cov = max(candidates, key=lambda pair: pair[0]) if candidates else (float('nan'), None)
        self.uncertainty_map.origin = np.asarray(scan_pose[:2])
        self.uncertainty_map.covariance = cov
        predictions = self.tracker.predicted_tracks(t)
        detections, points, fg, _, _ = self.detector.detect(scan.ranges, params, scan_pose, lidar_pose, predictions)
        self.raw_scans.append(np.asarray(scan.ranges, dtype=np.float32))
        self.raw_poses.append((t, *scan_pose, *lidar_pose, cov_stamp))
        self.raw_covariances.append(cov.copy() if cov is not None else np.full((3, 3), np.nan))
        self.scan_parameters.append([params[key] for key in ('angle_min', 'angle_increment', 'range_min', 'range_max')] + [scan.time_increment, scan.scan_time])
        tolerances = self.uncertainty_map.last_tolerance
        self.raw_stats.append((t, len(points), int(fg.sum()), float(tolerances.min()) if len(tolerances) else float('nan'), float(tolerances.mean()) if len(tolerances) else float('nan'), float(tolerances.max()) if len(tolerances) else float('nan'), cov is not None))
        rgb, depth, tf, rgb_stamp, depth_stamp = self.image_data(t)
        if rgb is not None:
            self.camera_frames += 1
            from rclpy.time import Time
            from tf2_ros import TransformException
            try:
                lidar_height = self.node.tf.lookup_transform('map', scan.header.frame_id, Time.from_msg(scan.header.stamp)).transform.translation.z
            except TransformException:
                lidar_height = None
            attach_appearance(detections, rgb, depth, tf, self.info.k, lidar_height)
            self.record_camera(t, rgb, depth, tf, rgb_stamp, depth_stamp, lidar_height)
        else:
            self.camera_skipped += 1
        self.color_detections += sum(d.get('appearance') is not None for d in detections)
        self.tracker.update(detections, t)
        # collect motion evidence before confirmation, but publish only confirmed tracks
        all_states = self.motion.update([track.snapshot() for track in self.tracker.tracks], t, scan_pose[:2])
        confirmed = {track.id for track in self.tracker.tracks if track.confirmed}
        states = [state for state in all_states if state['track_id'] in confirmed]
        for state in states:
            key = state['track_id']
            if state['motion_verified'] and key not in self.public_ids:
                self.public_ids[key] = len(self.public_ids) + 1
            state['public_id'] = self.public_ids.get(key, 0)
        self.processed += 1
        for state in states:
            self.rows.append({'timestamp': t, **state})
        moving = {s['track_id'] for s in states if s['motion_verified']}
        overlays = []
        for j, detection in enumerate(detections):
            track_id = self.tracker.assignments[j]
            self.detections.append({'timestamp': t, 'track_id': track_id, 'public_id': self.public_ids.get(track_id, 0), 'x': detection['position'][0], 'y': detection['position'][1], 'appearance': detection.get('appearance') is not None, 'camera_box': 'bbox' in detection, 'motion_verified': track_id in moving, 'overlay_displayed': 'bbox' in detection and track_id in moving, 'extent_x': detection['extent'][0], 'extent_y': detection['extent'][1], 'visible_height': detection.get('visible_height', ''), 'extent_assisted': any(e['detection_index'] == j for e in self.tracker.extent_events[-len(detections):] if e['timestamp'] == t)})
            if 'bbox' in detection and track_id in moving:
                overlays.append((self.public_ids[track_id], detection['bbox'], detection.get('appearance') is not None))
        if t-self.last_preview >= 0.16:
            self.last_preview = t
            self.previews.append((t, tuple(robot_pose), points.copy(), fg.copy(), states, rgb, overlays, list(self.node.controller.path)))

    @staticmethod
    def csv(path, rows, fields):
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)

    def save(self, output):
        self.csv(output/'moving_tracks.csv', self.rows, ['timestamp','track_id','public_id','x','y','vx','vy','matched','hits','position_std','motion_verified'])
        self.csv(output/'moving_detections.csv', self.detections, ['timestamp','track_id','public_id','x','y','appearance','camera_box','motion_verified','overlay_displayed','extent_x','extent_y','visible_height','extent_assisted'])
        # padded ranges preserve variable scan lengths without pickled arrays
        lengths = np.asarray([len(scan) for scan in self.raw_scans], dtype=int)
        ranges = np.full((len(lengths), max(lengths, default=0)), np.nan, dtype=np.float32)
        for i, scan in enumerate(self.raw_scans):
            ranges[i, :lengths[i]] = scan
        np.savez_compressed(output/'raw_lidar.npz', ranges=ranges, lengths=lengths, poses=np.asarray(self.raw_poses).reshape(-1, 8), covariance=np.asarray(self.raw_covariances).reshape(-1, 3, 3), scan_parameters=np.asarray(self.scan_parameters).reshape(-1, 6))
        (output/'raw_lidar_schema.json').write_text(json.dumps({'poses': ['timestamp','map_x','map_y','map_yaw','lidar_x','lidar_y','lidar_yaw','covariance_timestamp'], 'scan_parameters': ['angle_min','angle_increment','range_min','range_max','time_increment','scan_time'], 'covariance_order': ['x','y','yaw'], 'base_tolerance_m': self.uncertainty_map.base, 'multiplier': self.uncertainty_map.multiplier, 'maximum_tolerance_m': 0.35, 'fallback_tolerance_m': 0.12}, indent=2))
        np.savetxt(output/'foreground_diagnostics.csv', np.asarray(self.raw_stats).reshape(-1, 7), delimiter=',', header='timestamp,valid_points,foreground_points,min_tolerance,mean_tolerance,max_tolerance,covariance_used', comments='')
        metrics = {'processed_scans' : self.processed, 'synchronized_rgb_frames': self.camera_frames, 'skipped_rgb_frames': self.camera_skipped, 'depth_supported_color_detections': self.color_detections, 'appearance_supported_matches': self.tracker.appearance_matches, 'confirmed_track_ids': len({r['track_id'] for r in self.rows}), 'motion_verified_track_ids': len({r['track_id'] for r in self.rows if r['motion_verified']}), 'motion_verified_ids': sorted({r['track_id'] for r in self.rows if r['motion_verified']}), 'displayed_camera_boxes': sum(r['overlay_displayed'] for r in self.detections), 'note': 'Association counts are diagnostics, not accuracy; object ground truth evaluation is not yet integrated.'}
        metrics.update({'public_id_mapping': self.public_ids, 'adaptive_scans': sum(bool(row[-1]) for row in self.raw_stats), 'fixed_fallback_scans': sum(not row[-1] for row in self.raw_stats)})
        self.csv(output/'extent_association.csv', self.tracker.extent_events, ['timestamp','track_id','detection_index','residual_m','measurement_std_m'])
        metrics.update({'extent_assisted_matches': self.tracker.extent_matches, 'recorded_rgbd_frames': len(self.camera_records), 'rgbd_recording_error': self.recording_error})
        (output/'perception_metrics.json').write_text(json.dumps(metrics, indent=2))
        print('Saving synchronized RGB-D archive...', flush=True)
        with zipfile.ZipFile(output/'raw_rgbd.zip', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in self.camera_records:
                archive.write(path, path.name)
        self.camera_recording.cleanup()
        if self.previews:
            print('Rendering combined navigation/tracking GIF...', flush=True)
            self.render(output/'navigation_tracking.gif')
        print(json.dumps(metrics, indent=2), flush=True)

    def render(self, path):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter
        from matplotlib.transforms import Affine2D
        from matplotlib.patches import Rectangle, Circle
        m = self.node.static_map
        fig, (ax, camera) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={'width_ratios': [1.15, 1]})
        colors = plt.get_cmap('tab10')
        image = np.where(m.grid == 1, 0.15, np.where(m.grid == 0, 1.0, 0.65))
        transform = Affine2D().rotate(m.origin[2]).translate(*m.origin[:2])
        route = np.asarray([p[1][:2] for p in self.previews] + [tuple(self.node.args.goal)])
        # include every confirmed track in the map view, even outside the route corridor
        positions = np.asarray([[state['x'], state['y']] for preview in self.previews for state in preview[4]], dtype=float).reshape(-1, 2)
        bounds = np.vstack((route, positions))
        low, high = bounds.min(axis=0)-0.8, bounds.max(axis=0)+0.8
        def draw(index):
            t, pose, points, fg, states, rgb, overlays, planned = self.previews[index]
            ax.clear(); camera.clear()
            ax.imshow(image, origin='lower', extent=(0,m.width*m.resolution,0,m.height*m.resolution), cmap='gray', vmin=0,vmax=1, transform=transform+ax.transData)
            ax.scatter(*points[~fg].T, s=2, c='gray', alpha=0.5); ax.scatter(*points[fg].T, s=5, c='orange')
            if planned:
                ax.plot(*np.asarray(planned).T, '--', c='tab:blue', linewidth=1)
            ax.plot(*route[:index+1].T, c='tab:blue', linewidth=1.5)
            ax.scatter(*self.node.args.goal, marker='*', c='tab:green', s=90)
            ax.arrow(pose[0], pose[1], 0.28*math.cos(pose[2]), 0.28*math.sin(pose[2]), width=0.06, color='tab:blue', length_includes_head=True)
            for state in states:
                key = state['public_id']; color = colors(key % 10) if state['motion_verified'] else 'gray'
                x,y = state['x'],state['y']
                ax.add_patch(Circle((x,y), 0.23, fill=False, color=color, linestyle='-' if state['matched'] and state['motion_verified'] else '--', linewidth=2 if state['motion_verified'] else 0.8))
                ax.text(x+0.18,y+0.18,f'ID {key}' if state['motion_verified'] else f"{state['track_id']}?",color=color,fontsize=8)
                if state['motion_verified']:
                    ax.arrow(x,y,state['vx']*0.4,state['vy']*0.4,color=color,width=0.012,length_includes_head=True)
            ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),aspect='equal',xlabel='Map x (m)',ylabel='Map y (m)',title='LiDAR spatial tracking; gray = unverified')
            if rgb is not None:
                camera.imshow(rgb)
                for key, (x0,y0,x1,y1), color_used in overlays:
                    color = colors(key%10)
                    camera.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=color,linewidth=2,linestyle='-' if color_used else '--'))
                    camera.text(x0,max(7,y0-3),f'ID {key}',color='white',fontsize=9,bbox={'facecolor':color,'pad':1,'edgecolor':'none'})
                camera.set_xlim(0,rgb.shape[1]); camera.set_ylim(rgb.shape[0],0)
            else:
                camera.text(0.5,0.5,'No synchronized camera frame',ha='center',va='center',transform=camera.transAxes)
            camera.set_title('RGB-D assisted tracking'); camera.axis('off')
            fig.suptitle(f'Simulation time: {t-self.previews[0][0]:.1f} s')
        fig.tight_layout(rect=(0,0,1,0.94))
        fps = max(1,min(6,len(self.previews)/max(0.1,self.previews[-1][0]-self.previews[0][0])))
        FuncAnimation(fig,draw,frames=len(self.previews),interval=1000/fps).save(path,writer=PillowWriter(fps=fps))
        plt.close(fig)


if __name__ == '__main__':
    import argparse
    from robotics.static_map import StaticOccupancyMap
    parser = argparse.ArgumentParser(description='Check the map and choose a demo goal before starting Gazebo.')
    parser.add_argument('--select-goal', action='store_true', required=True)
    parser.add_argument('--map', default='maps/warehouse.yaml')
    args = parser.parse_args()
    print(*select_goal(StaticOccupancyMap(args.map)))
