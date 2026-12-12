"""Record moving-robot perception alongside the navigation experiment."""
import csv
import json
import math
from collections import deque
from pathlib import Path
import time
import uuid

import numpy as np
from robotics.lidar_detection import LidarDetector
from robotics.moving_perception import AppearanceLidarTracker, attach_appearance, decode_image
from robotics.object_scenario import ObjectScenario, load_scenario, write_json


def default_pedestrians(static_map, goal):
    """Choose two free parallel pedestrian paths along the verified negative-X corridor."""
    if abs(goal[1]) > 0.1 or goal[0] > -1.8:
        raise ValueError('Default pedestrian scene requires a negative-X goal; provide --scenario for other routes')
    objects = []
    for i, side in enumerate((1, -1)):
        for offset in (0.85, 1.05, 1.25, 0.70):
            start, end = [goal[0]-0.5, side*offset, 1.0], [-0.9, side*offset, 1.0]
            points = np.linspace(start[:2], end[:2], 100)
            rows, cols, valid = static_map.world_to_grid(points)
            if valid.all() and static_map.free[rows, cols].all() and (static_map.obstacle_distance[rows, cols] >= 0.35).all():
                color = ([0.8, 0.15, 0.15, 1.0], [0.15, 0.35, 0.8, 1.0])[i]
                objects.append({'id': f'pedestrian_{i+1}', 'kind': 'actor', 'start': start, 'end': end, 'size': [0.6, 0.6, 1.8], 'color': color, 'sweater_color': color, 'speed': 0.45 + 0.1*i, 'start_delay': 0.0, 'animation_speed': 0.65, 'yaw_offset': 0.0, 'scale': 1.0})
                break
    if len(objects) != 2:
        raise RuntimeError('Could not find two clear pedestrian routes beside the navigation corridor; supply --scenario')
    return objects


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
        from rclpy.qos import qos_profile_sensor_data
        self.node = node
        self.detector = LidarDetector(node.static_map, tolerance=0.12, clustering='dbscan', epsilon=0.6, max_extent=None, ray_filter=True, track_guided=True)
        self.tracker = AppearanceLidarTracker(measurement_std=0.25, acceleration_std=0.8, max_age=1.2, min_hits=3, distance_gate=0.65, mahalanobis_gate=9.21)
        self.rgb, self.depth = deque(maxlen=12), deque(maxlen=12)
        self.info = None
        self.last = -math.inf
        self.previews, self.rows, self.detections = [], [], []
        self.processed = self.camera_frames = self.color_detections = self.camera_skipped = 0
        self.last_preview = -math.inf
        node.create_subscription(Image, '/oakd/rgb/preview/image_raw', lambda msg: self.rgb.append(msg), qos_profile_sensor_data)
        node.create_subscription(Image, '/oakd/rgb/preview/depth', lambda msg: self.depth.append(msg), qos_profile_sensor_data)
        node.create_subscription(CameraInfo, '/oakd/rgb/preview/camera_info', self.on_info, qos_profile_sensor_data)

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
            return None, None, None
        if (self.info.width, self.info.height) != (rgb_msg.width, rgb_msg.height):
            return None, None, None
        try:
            tf = self.node.tf.lookup_transform(rgb_msg.header.frame_id, 'map', Time.from_msg(rgb_msg.header.stamp)).transform
            rgb = decode_image(rgb_msg)
            depth_msg = self.nearest(self.depth, self.stamp(rgb_msg), 0.05)
            depth = decode_image(depth_msg) if depth_msg is not None and depth_msg.header.frame_id == rgb_msg.header.frame_id else None
            return rgb, depth, tf
        except (TransformException, ValueError):
            return None, None, None

    def process(self, scan, scan_pose, lidar_pose, robot_pose):
        t = self.stamp(scan)
        if t <= self.last or t-self.last < 0.09:
            return
        self.last = t
        params = {key: getattr(scan, key) for key in ('angle_min', 'angle_increment', 'range_min', 'range_max')}
        predictions = self.tracker.predicted_tracks(t)
        detections, points, fg, _, _ = self.detector.detect(scan.ranges, params, scan_pose, lidar_pose, predictions)
        rgb, depth, tf = self.image_data(t)
        if rgb is not None:
            self.camera_frames += 1
            attach_appearance(detections, rgb, depth, tf, self.info.k)
        else:
            self.camera_skipped += 1
        self.color_detections += sum(d.get('appearance') is not None for d in detections)
        states = self.tracker.update(detections, t)
        self.processed += 1
        for state in states:
            self.rows.append({'timestamp': t, **state})
        confirmed = {s['track_id'] for s in states}
        overlays = []
        for j, detection in enumerate(detections):
            track_id = self.tracker.assignments[j]
            self.detections.append({'timestamp': t, 'track_id': track_id, 'x': detection['position'][0], 'y': detection['position'][1], 'appearance': detection.get('appearance') is not None, 'camera_box': 'bbox' in detection})
            if 'bbox' in detection and track_id in confirmed:
                overlays.append((track_id, detection['bbox'], detection.get('appearance') is not None))
        if t-self.last_preview >= 0.16:
            self.last_preview = t
            self.previews.append((t, tuple(robot_pose), points.copy(), fg.copy(), states, rgb, overlays, list(self.node.controller.path)))

    @staticmethod
    def csv(path, rows, fields):
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)

    def save(self, output):
        self.csv(output/'moving_tracks.csv', self.rows, ['timestamp','track_id','x','y','vx','vy','matched','hits','position_std'])
        self.csv(output/'moving_detections.csv', self.detections, ['timestamp','track_id','x','y','appearance','camera_box'])
        metrics = {'processed_scans': self.processed, 'synchronized_rgb_frames': self.camera_frames, 'skipped_rgb_frames': self.camera_skipped, 'depth_supported_color_detections': self.color_detections, 'appearance_supported_matches': self.tracker.appearance_matches, 'confirmed_track_ids': len({r['track_id'] for r in self.rows}), 'note': 'Association counts are diagnostics, not accuracy; object ground truth evaluation is not yet integrated.'}
        (output/'perception_metrics.json').write_text(json.dumps(metrics, indent=2))
        if self.previews:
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
        low, high = route.min(axis=0)-2.5, route.max(axis=0)+2.5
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
                key = state['track_id']; color = colors(key % 10)
                x,y = state['x'],state['y']
                ax.add_patch(Circle((x,y), 0.23, fill=False, color=color, linestyle='-' if state['matched'] else '--', linewidth=2))
                ax.text(x+0.18,y+0.18,f'ID {key}',color=color,fontsize=9)
                ax.arrow(x,y,state['vx']*0.4,state['vy']*0.4,color=color,width=0.012,length_includes_head=True)
            ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),aspect='equal',xlabel='Map x (m)',ylabel='Map y (m)',title='LiDAR tracks and autonomous navigation')
            if rgb is not None:
                camera.imshow(rgb)
                for key, (x0,y0,x1,y1), color_used in overlays:
                    color = colors(key%10)
                    camera.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=color,linewidth=2,linestyle='-' if color_used else '--'))
                    camera.text(x0,max(7,y0-3),f'ID {key}',color='white',fontsize=9,bbox={'facecolor':color,'pad':1,'edgecolor':'none'})
                camera.set_xlim(0,rgb.shape[1]); camera.set_ylim(rgb.shape[0],0)
            else:
                camera.text(0.5,0.5,'No synchronized camera frame',ha='center',va='center',transform=camera.transAxes)
            camera.set_title('Camera: projected LiDAR identities'); camera.axis('off')
            fig.suptitle(f'Simulation time: {t-self.previews[0][0]:.1f} s')
        fig.tight_layout(rect=(0,0,1,0.94))
        fps = max(1,min(6,len(self.previews)/max(0.1,self.previews[-1][0]-self.previews[0][0])))
        FuncAnimation(fig,draw,frames=len(self.previews),interval=1000/fps).save(path,writer=PillowWriter(fps=fps))
        plt.close(fig)
