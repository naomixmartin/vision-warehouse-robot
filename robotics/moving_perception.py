"""Map-frame LiDAR tracking with optional synchronized RGB-D appearance cues."""
from collections import deque
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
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
        self.extent_matches = 0
        self.extent_events = []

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
        # recover unique extended-object matches only after ordinary association
        rows = [i for i in range(len(self.tracks)) if i not in {a for a, _ in matches}]
        cols = [j for j in range(len(detections)) if j not in {b for _, b in matches}]
        fallback_cost = np.zeros((len(rows), len(cols)))
        fallback_allowed = np.zeros_like(fallback_cost, dtype=bool)
        for a, i in enumerate(rows):
            track = self.tracks[i]
            if not track.confirmed or track.extent is None:
                continue
            for b, j in enumerate(cols):
                detection = detections[j]
                if detection.get('sparse', False) or 'extent' not in detection:
                    continue
                extent = np.asarray(detection['extent'])
                if max(np.linalg.norm(track.extent), np.linalg.norm(extent)) < 0.90:
                    continue
                delta = np.abs(detection['position'] - track.filter.state[:2])
                gap = np.linalg.norm(np.maximum(delta - (track.extent + extent) / 2, 0))
                distance = np.linalg.norm(delta)
                if gap > 0.30 or distance > 1.65:
                    continue
                if any(k != i and other.confirmed and np.linalg.norm(detection['position'] - other.filter.state[:2]) <= self.distance_gate for k, other in enumerate(self.tracks)):
                    continue
                color = appearance_distance(self.histograms.get(track.id), detection.get('appearance'))
                if color is not None and color > 0.65:
                    continue
                fallback_cost[a, b] = gap + 0.1 * distance + self.appearance_weight * (0.5 if color is None else color)
                fallback_allowed[a, b] = True
        fallback_allowed &= (fallback_allowed.sum(axis=0, keepdims=True) == 1) & (fallback_allowed.sum(axis=1, keepdims=True) == 1)
        for a, b in gated_assignment(fallback_cost, fallback_allowed):
            i, j = rows[a], cols[b]
            residual = float(np.linalg.norm(detections[j]['position'] - self.tracks[i].filter.state[:2]))
            detections[j]['measurement_std'] = max(detections[j].get('measurement_std', self.measurement_std), residual / 2, 0.45)
            matches.append((i, j))
            self.extent_matches += 1
            self.extent_events.append({'timestamp': self.last_timestamp, 'track_id': self.tracks[i].id, 'detection_index': j, 'residual_m': residual, 'measurement_std_m': detections[j]['measurement_std']})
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


def depth_world_points(depth, transform, k):
    """Back-project metric optical depth and transform the pixels into the map frame."""
    h, w = depth.shape
    v, u = np.indices((h, w))
    intrinsic = np.asarray(k, dtype=float).reshape(3, 3)
    valid = np.isfinite(depth) & (depth > 0)
    pixels = np.column_stack((u[valid], v[valid], np.ones(np.count_nonzero(valid))))
    optical = (pixels @ np.linalg.inv(intrinsic).T) * depth[valid, None]
    q, t = transform.rotation, transform.translation
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w])
    world = np.full((h*w, 3), np.nan)
    world[valid.ravel()] = rotation.inv().apply(optical - [t.x, t.y, t.z])
    return world.reshape(h, w, 3), valid


def connected_depth_regions(mask, depth):
    """Group adjacent candidate pixels without joining across depth discontinuities."""
    v, u = np.nonzero(mask)
    if not len(v):
        return v, u, np.empty(0, dtype=int)
    indices = np.full(mask.shape, -1, dtype=int)
    indices[v, u] = np.arange(len(v))
    edges_a, edges_b = [], []
    for dv, du in ((0, 1), (1, -1), (1, 0), (1, 1)):
        nv, nu = v+dv, u+du
        valid = (nv >= 0) & (nv < mask.shape[0]) & (nu >= 0) & (nu < mask.shape[1])
        a = np.flatnonzero(valid)
        b = indices[nv[a], nu[a]]
        keep = b >= 0
        a, b = a[keep], b[keep]
        za, zb = depth[v[a], u[a]], depth[v[b], u[b]]
        keep = np.abs(za-zb) <= 0.08 + 0.02*np.minimum(za, zb)
        edges_a.extend(a[keep]); edges_b.extend(b[keep])
    graph = coo_matrix((np.ones(len(edges_a), dtype=np.uint8), (edges_a, edges_b)), shape=(len(v), len(v))).tocsr()
    _, labels = connected_components(graph, directed=False)
    return v, u, labels


def geometry_component(detection, world, depth, valid, camera_origin, lidar_height=None):
    """Select depth surfaces supported by the observed LiDAR footprint, without class-sized boxes."""
    cluster = np.asarray(detection['cluster'], dtype=float).reshape(-1, 2)
    if not len(cluster):
        return None
    distance = np.linalg.norm(cluster.mean(axis=0)-camera_origin[:2])
    # padding allows for registration uncertainty and unobserved surface thickness, not object class
    padding = 0.20 + 0.015*distance
    low, high = cluster.min(axis=0)-padding, cluster.max(axis=0)+padding
    candidate = valid & (world[:, :, 2] > 0.08) & np.all(world[:, :, :2] >= low, axis=2) & np.all(world[:, :, :2] <= high, axis=2)
    v, u, labels = connected_depth_regions(candidate, depth)
    if not len(v):
        return None
    distances, nearest = cKDTree(cluster).query(world[v, u, :2])
    seed_gate = 0.12 + 0.015*distance
    support = distances <= seed_gate
    if lidar_height is not None and np.isfinite(lidar_height):
        # prefer the actual scan plane to distinguish overlapping depth surfaces
        plane_support = support & (np.abs(world[v, u, 2]-lidar_height) <= 0.25)
        if np.count_nonzero(plane_support) >= 3:
            support = plane_support
    candidates = []
    counts = np.bincount(labels)
    seed_counts = np.bincount(labels[support], minlength=len(counts))
    for label in np.flatnonzero((counts >= 12) & (seed_counts >= 3)):
        seeds = (labels == label) & support
        covered = set(nearest[seeds].tolist())
        candidates.append((len(covered), int(seed_counts[label]), int(counts[label]), label, covered))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    _, _, _, label, covered = candidates[0]
    selected = labels == label
    # retain disconnected surfaces only when they explain additional measured LiDAR points
    for _, count, _, other, other_covered in candidates[1:]:
        if len(other_covered-covered) >= max(2, int(np.ceil(0.10*len(cluster)))) and count >= 3:
            selected |= labels == other
            covered |= other_covered
    return v[selected], u[selected]


def attach_appearance(detections, rgb, depth, transform, k, lidar_height=None):
    """Segment visible RGB-D geometry using LiDAR clusters and attach appearance cues."""
    if depth is None or depth.shape != rgb.shape[:2] or not detections:
        return detections
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    world, valid = depth_world_points(depth, transform, k)
    q, t = transform.rotation, transform.translation
    camera_origin = Rotation.from_quat([q.x, q.y, q.z, q.w]).inv().apply(-np.array([t.x, t.y, t.z]))
    regions = []
    for detection in detections:
        if 'cluster' not in detection:
            regions.append(None)
            continue
        regions.append(geometry_component(detection, world, depth, valid, camera_origin, lidar_height))
    # do not use pixels claimed by multiple objects as appearance evidence
    claims = np.zeros(depth.shape, dtype=np.int16)
    for region in regions:
        if region is not None:
            claims[region] += 1
    for detection, region in zip(detections, regions):
        if region is None:
            continue
        v, u = region
        unique = claims[v, u] == 1
        if unique.sum() < 12 or unique.mean() < 0.6:
            continue
        v, u = v[unique], u[unique]
        box = (int(u.min()), int(v.min()), int(u.max()+1), int(v.max()+1))
        if box[2]-box[0] < 3 or box[3]-box[1] < 5:
            continue
        detection['bbox'] = box
        detection['appearance'] = cluster_histogram(hsv, u, v)
        detection['visible_height'] = float(np.ptp(world[v, u, 2]))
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
