"""Map-frame LiDAR tracking with optional synchronized RGB-D appearance cues."""
import math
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


def attach_appearance(detections, rgb, depth, transform, k):
    """Project detections and use depth-consistent image pixels for color descriptors."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    projections = [project_box(d['position'], d['extent'], transform, k, rgb.shape) for d in detections]
    for i, (detection, projection) in enumerate(zip(detections, projections)):
        if projection is None:
            continue
        box, distance, radius = projection
        x0, y0, x1, y1 = box
        if depth is None or depth.shape != rgb.shape[:2]:
            # do not extract color from an unverified crop; retain approximate overlay
            detection['bbox'] = box
            continue
        region = depth[y0:y1, x0:x1]
        mask = np.isfinite(region) & (region > 0) & (np.abs(region-distance) <= radius + 0.25)
        v, u = np.nonzero(mask)
        if len(u) < 30:
            continue
        # use only depth-supported pixels; reject ambiguous overlapping crops for appearance
        detection['bbox'] = (int(x0+u.min()), int(y0+v.min()), int(x0+u.max()+1), int(y0+v.max()+1))
        if any(j != i and other is not None and overlap(box, other[0]) > 0.25 and abs(distance-other[1]) < radius+other[2]+0.3 for j, other in enumerate(projections)):
            continue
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
