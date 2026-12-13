"""Map-frame LiDAR tracking with optional synchronized RGB-D appearance cues."""
from collections import deque
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from robotics.camera_tracking import cluster_histogram, appearance_distance
from robotics.multi_object_tracking import MultiObjectTracker, gated_assignment


class AppearanceLidarTracker(MultiObjectTracker):
    """Use color as a soft association cue without relaxing geometric gates."""

    def __init__(self, appearance_weight=0.30, **kwargs):
        super().__init__(**kwargs)
        self.appearance_weight = appearance_weight
        self.histograms = {}
        self.assignments = {}
        self.appearance_matches = 0

    def associate(self, detections):
        cost = np.zeros((len(self.tracks), len(detections)))
        allowed = np.zeros_like(cost, dtype=bool)
        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(detections):
                position = detection['position']
                innovation = track.filter.mahalanobis_squared(position, detection.get('measurement_std'))
                color = appearance_distance(self.histograms.get(track.id), detection.get('appearance'))
                # missing color is neutral; a crop never bypasses the motion gates
                cost[i, j] = innovation / self.mahalanobis_gate + self.appearance_weight * (0.5 if color is None else color)
                allowed[i, j] = np.linalg.norm(position - track.filter.state[:2]) <= self.distance_gate and innovation <= self.mahalanobis_gate
        matches = super().associate(detections) if any(d.get('sparse', False) for d in detections) else gated_assignment(cost, allowed)
        self.assignments = {j: self.tracks[i].id for i, j in matches}
        self.appearance_matches += sum(appearance_distance(self.histograms.get(self.tracks[i].id), detections[j].get('appearance')) is not None for i, j in matches)
        for index, j in enumerate(j for j in range(len(detections)) if j not in self.assignments):
            self.assignments[j] = self.next_id + index
        return matches

    def update(self, detections, timestamp):
        self.assignments = {}
        states = super().update(detections, timestamp)
        active = {track.id for track in self.tracks}
        self.histograms = {key: value for key, value in self.histograms.items() if key in active}
        for j, track_id in self.assignments.items():
            histogram = detections[j].get('appearance')
            if histogram is not None:
                old = self.histograms.get(track_id)
                self.histograms[track_id] = histogram.copy() if old is None else 0.8 * old + 0.2 * histogram
        return states


def transform_xyz(points, transform):
    """Transform 3D points using a ROS Transform in xyzw convention."""
    q, t = transform.rotation, transform.translation
    return Rotation.from_quat([q.x, q.y, q.z, q.w]).apply(np.asarray(points)) + [t.x, t.y, t.z]


def project_box(position, extent, transform, k, image_shape, height=1.8):
    """Project an approximate upright pedestrian volume into the optical frame."""
    x, y = position
    radius = float(np.clip(np.linalg.norm(extent) / 2, 0.22, 0.45))
    corners = np.array([[x + dx, y + dy, z] for dx in (-radius, radius) for dy in (-radius, radius) for z in (0.0, height)])
    optical = transform_xyz(corners, transform)
    center = transform_xyz([[x, y, 0.3]], transform)[0]
    if center[2] <= 0.3 or np.any(optical[:, 2] <= 0.12):
        return None
    pixels = optical @ np.asarray(k).reshape(3, 3).T
    pixels = pixels[:, :2] / pixels[:, 2:]
    h, w = image_shape[:2]
    low, high = np.floor(pixels.min(axis=0)).astype(int), np.ceil(pixels.max(axis=0)).astype(int)
    left, top = np.maximum(low, [0, 0]); right, bottom = np.minimum(high, [w, h])
    if right - left < 8 or bottom - top < 8:
        return None
    return (int(left), int(top), int(right), int(bottom)), float(center[2]), radius


def overlap(a, b):
    """Return the intersection fraction of the smaller projected rectangle."""
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return area / max(1, min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])))


class MotionVerifier:
    """Classify sustained map-frame motion without changing track association."""

    def __init__(self, window=0.5, displacement=0.08, min_speed=0.12, min_samples=5, angular_margin=0.02, max_gap=0.25, min_coverage=0.85):
        self.window = window
        self.displacement = displacement
        self.min_speed = min_speed
        self.min_samples = min_samples
        self.angular_margin = angular_margin
        self.max_gap = max_gap
        self.min_coverage = min_coverage
        self.history = {}
        self.moving = set()
        self.first_motion = {}

    def update(self, states, timestamp, robot_position=None):
        """Latch motion evidence for a track until its identity expires."""
        active = {state['track_id'] for state in states}
        self.history = {key: value for key, value in self.history.items() if key in active}
        self.moving.intersection_update(active)
        for state in states:
            key = state['track_id']
            history = self.history.setdefault(key, deque())
            history.append((timestamp, state['x'], state['y'], state['matched']))
            while history and timestamp - history[0][0] > self.window + 0.25:
                history.popleft()
            if key not in self.moving and state['matched'] and sum(row[3] for row in history) >= self.min_samples:
                observations = np.asarray(history)
                samples = observations[observations[:, 3] == 1, :3]
                eligible = np.flatnonzero(timestamp - samples[:, 0] >= self.window - 1e-6)
                if len(eligible):
                    samples = samples[eligible[-1]:]
                    coverage = observations[observations[:, 0] >= samples[0, 0], 3].mean()
                    # reject motion inferred across missed observations
                    if coverage < self.min_coverage or np.max(np.diff(samples[:, 0]), initial=0.0) > self.max_gap:
                        state['motion_verified'] = False
                        continue
                    mid = np.searchsorted(samples[:, 0], (samples[0, 0]+samples[-1, 0])/2)
                    first = samples[mid, 1:] - samples[0, 1:]
                    second = samples[-1, 1:] - samples[mid, 1:]
                    # allow for larger map-frame uncertainty at greater sensor distances
                    sensor_range = np.linalg.norm(samples[-1, 1:] - robot_position) if robot_position is not None else 0.0
                    threshold = max(self.displacement + self.angular_margin * sensor_range, 0.75 * state.get('position_std', 0.0))
                    delta = samples[-1, 1:] - samples[0, 1:]
                    distance = np.linalg.norm(delta)
                    centered = samples[:, 0] - samples[:, 0].mean()
                    slope = centered @ samples[:, 1:] / (centered @ centered)
                    traveled = np.linalg.norm(np.diff(samples[:, 1:], axis=0), axis=1).sum()
                    # require coherent displacement and a consistent fitted velocity
                    if len(samples) >= self.min_samples and distance >= threshold and np.linalg.norm(first) >= threshold * 0.30 and np.linalg.norm(second) >= threshold * 0.30 and np.dot(first, second) > 0 and np.linalg.norm(slope) >= self.min_speed and distance >= 0.65 * traveled and np.dot(delta, slope) > 0:
                        self.moving.add(key)
                        self.first_motion[key] = timestamp
            state['motion_verified'] = key in self.moving
        return states


def depth_component(region, distance, radius, anchors, min_pixels=20):
    """Select a connected depth region supported by the projected LiDAR axis."""
    mask = np.isfinite(region) & (region > 0) & (np.abs(region - distance) <= radius + 0.20)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if not len(anchors):
        return None
    h, w = region.shape
    # score the region near the projected vertical axis, not just its size
    candidates = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < min_pixels:
            continue
        v, u = np.nonzero(labels == label)
        separation = np.sqrt((u[:, None] - anchors[None, :, 0]) ** 2 + (v[:, None] - anchors[None, :, 1]) ** 2)
        nearest = separation.min(axis=1)
        anchor_distance = float(separation.min())
        gate = max(3.0, min(12.0, 0.20 * w))
        support = int(np.count_nonzero(nearest <= gate))
        if anchor_distance > gate or support < max(3, min_pixels // 4):
            continue
        residual = float(np.median(np.abs(region[v, u] - distance)))
        score = anchor_distance / gate + residual / max(radius + 0.20, 1e-6) - 0.25 * min(1.0, support / max(1, min_pixels * 2))
        candidates.append((score, label, v, u))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    # avoid assigning a crop when two separate surfaces are almost equally plausible
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.08:
        return None
    return candidates[0][2:]


def attach_appearance(detections, rgb, depth, transform, k):
    """Project detections and retain only connected, depth-supported image regions."""
    if depth is None or depth.shape != rgb.shape[:2]:
        return detections
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    intrinsic = np.asarray(k).reshape(3, 3)
    projections = [project_box(d['position'], d['extent'], transform, k, rgb.shape) for d in detections]
    for i, (detection, projection) in enumerate(zip(detections, projections)):
        if projection is None:
            continue
        box, distance, radius = projection
        x0, y0, x1, y1 = box
        # the observed LiDAR surface anchors a vertical column of possible pedestrian pixels
        x, y = detection.get('surface', detection['position'])
        optical = transform_xyz([[x, y, z] for z in np.linspace(0.15, 1.65, 16)], transform)
        optical = optical[optical[:, 2] > 0.12]
        pixels = optical @ intrinsic.T
        anchors = pixels[:, :2] / pixels[:, 2:] - [x0, y0]
        anchors = anchors[(anchors[:, 0] >= 0) & (anchors[:, 0] < x1-x0) & (anchors[:, 1] >= 0) & (anchors[:, 1] < y1-y0)]
        surface_depth = float(transform_xyz([[x, y, 0.3]], transform)[0, 2])
        component = depth_component(depth[y0:y1, x0:x1], surface_depth, radius, anchors)
        if component is None:
            continue
        v, u = component
        refined = (int(x0+u.min()), int(y0+v.min()), int(x0+u.max()+1), int(y0+v.max()+1))
        if refined[2]-refined[0] < 3 or refined[3]-refined[1] < 5:
            continue
        if any(j != i and other is not None and overlap(refined, other[0]) > 0.25 and abs(distance-other[1]) < radius+other[2]+0.3 for j, other in enumerate(projections)):
            continue
        detection['bbox'] = refined
        detection['appearance'] = cluster_histogram(hsv, u+x0, v+y0)
    return detections


def decode_image(msg):
    """Decode padded ROS image rows and preserve metric depth units."""
    encoding = msg.encoding.lower()
    formats = {'rgb8': ('u1', 3), 'bgr8': ('u1', 3), 'rgba8': ('u1', 4), 'bgra8': ('u1', 4), '32fc1': ('f4', 1), '16uc1': ('u2', 1), 'mono16': ('u2', 1)}
    if encoding not in formats:
        raise ValueError(f'Unsupported image encoding: {msg.encoding}')
    kind, channels = formats[encoding]
    dtype = np.dtype(kind).newbyteorder('>' if msg.is_bigendian else '<')
    stride = msg.width * channels * dtype.itemsize
    if msg.step < stride:
        raise ValueError('Invalid image row stride')
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :stride].copy()
    data = raw.view(dtype).reshape(msg.height, msg.width, channels)
    if channels == 1:
        return data[:, :, 0].astype(np.float32) * (0.001 if kind == 'u2' else 1.0)
    if encoding in ('bgr8', 'bgra8'):
        return data[:, :, [2, 1, 0]].copy()
    return data[:, :, :3].copy()


class UncertaintyMap:
    """Apply a per-return localization uncertainty margin to perception only."""

    def __init__(self, static_map, base=0.06, multiplier=1.5):
        self.map = static_map
        self.base = base
        self.multiplier = multiplier
        self.origin = np.zeros(2)
        self.covariance = None
        self.last_tolerance = np.empty(0)

    def __getattr__(self, name):
        return getattr(self.map, name)

    def classify(self, points, tolerance):
        """Propagate planar pose covariance through the point transform."""
        points = np.asarray(points).reshape(-1, 2)
        if self.covariance is None:
            self.last_tolerance = np.full(len(points), tolerance)
        else:
            offsets = points - self.origin
            jac = np.zeros((len(points), 2, 3))
            jac[:, 0, 0] = jac[:, 1, 1] = 1
            jac[:, 0, 2], jac[:, 1, 2] = -offsets[:, 1], offsets[:, 0]
            cov = jac @ self.covariance @ jac.transpose(0, 2, 1)
            sigma = np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, -1], 0))
            self.last_tolerance = np.minimum(0.35, self.base + self.multiplier * sigma)
        rows, cols, inside = self.map.world_to_grid(points)
        indices = np.flatnonzero(inside)
        foreground = np.zeros(len(points), dtype=bool)
        static = np.zeros(len(points), dtype=bool)
        r, c = rows[indices], cols[indices]
        near = self.map.obstacle_distance[r, c] <= self.last_tolerance[indices]
        static[indices] = near
        foreground[indices] = self.map.free[r, c] & ~near
        return foreground, static, ~(foreground | static)
