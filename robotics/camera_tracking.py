import numpy as np

from robotics.kalman_filter import ConstantVelocityKalmanFilter
from robotics.multi_object_tracking import MultiObjectTracker, gated_assignment


def box_iou(box_a, box_b):
    """Calculate intersection over union for two xywh rectangles."""
    a = np.asarray(box_a, dtype=float)
    b = np.asarray(box_b, dtype=float)
    intersection = np.maximum(0, np.minimum(a[:2] + a[2:], b[:2] + b[2:]) - np.maximum(a[:2], b[:2]))
    intersection_area = float(np.prod(intersection))
    union = float(np.prod(a[2:]) + np.prod(b[2:]) - intersection_area)
    return intersection_area / union if union > 0 else 0.0


class CameraTrack:
    """Maintain image position, velocity, bounding-box dimensions, and identity."""

    def __init__(self, track_id, detection, timestamp, image_width, min_hits):
        self.id = track_id
        self.image_width = image_width
        self.created = timestamp
        self.last_seen = timestamp
        self.hits = 1
        self.consecutive_hits = 1
        self.confirmed = min_hits <= 1
        self.matched = True

        # use image-width normalization so thresholds transfer across resolutions
        center = detection['center'] / image_width
        log_size = np.log(detection['bbox'][2:] / image_width)
        self.center_filter = ConstantVelocityKalmanFilter(center, measurement_std=0.018, acceleration_std=0.20)
        self.size_filter = ConstantVelocityKalmanFilter(log_size, measurement_std=0.12, acceleration_std=0.60)
        self.center_filter.covariance[2:, 2:] = np.eye(2) * 0.25 ** 2
        self.size_filter.covariance[2:, 2:] = np.eye(2) * 0.5 ** 2

    def predict(self, dt):
        """Predict the center and logarithmic dimensions."""
        self.center_filter.predict(dt)
        self.size_filter.predict(dt)
        self.matched = False

    def update(self, detection, timestamp, min_hits):
        """Correct position and dimensions using the associated detection."""
        self.center_filter.update(detection['center'] / self.image_width)
        self.size_filter.update(np.log(detection['bbox'][2:] / self.image_width))
        self.last_seen = timestamp
        self.hits += 1
        self.consecutive_hits += 1
        self.confirmed = self.confirmed or self.consecutive_hits >= min_hits
        self.matched = True

    def bbox(self):
        """Return the estimated bounding box in image pixels."""
        center = self.center_filter.state[:2] * self.image_width
        size = np.exp(np.clip(self.size_filter.state[:2], -8.0, 1.0)) * self.image_width
        return np.concatenate((center - size / 2, size))

    def snapshot(self):
        """Return an independent pixel-space tracking state."""
        cx, cy, vx, vy = self.center_filter.state * self.image_width
        x, y, width, height = self.bbox()
        return {'track_id': self.id, 'cx': cx, 'cy': cy, 'vx': vx, 'vy': vy, 'x': x, 'y': y,
                'width': width, 'height': height, 'matched': self.matched, 'hits': self.hits}


class CameraTracker:
    """Associate image detections with Kalman-filtered object tracks."""

    def __init__(self, image_width, min_hits=3, max_age=0.8, tentative_age=0.25, distance_gate=0.15, mahalanobis_gate=9.21):
        if image_width <= 0 or min_hits < 1 or min(max_age, tentative_age, distance_gate, mahalanobis_gate) <= 0:
            raise ValueError('Invalid camera tracker parameters')

        self.image_width = image_width
        self.min_hits = min_hits
        self.max_age = max_age
        self.tentative_age = tentative_age
        self.distance_gate = distance_gate
        self.mahalanobis_gate = mahalanobis_gate
        self.tracks = []
        self.next_id = 1
        self.last_timestamp = None

    def associate(self, detections):
        """Match tracks and detections with position uncertainty and box overlap."""
        cost = np.zeros((len(self.tracks), len(detections)))
        allowed = np.zeros_like(cost, dtype=bool)

        for i, track in enumerate(self.tracks):
            predicted_box = track.bbox()
            for j, detection in enumerate(detections):
                center = detection['center'] / self.image_width
                distance = np.linalg.norm(center - track.center_filter.state[:2])
                innovation = track.center_filter.mahalanobis_squared(center)
                overlap = box_iou(predicted_box, detection['bbox'])

                # combine uncertainty-aware displacement with geometric overlap
                cost[i, j] = 0.65 * innovation / self.mahalanobis_gate + 0.35 * (1 - overlap)
                allowed[i, j] = distance <= self.distance_gate and innovation <= self.mahalanobis_gate

        return gated_assignment(cost, allowed)

    def update(self, detections, timestamp):
        """Predict, associate, update, and return confirmed tracks."""
        dt = 0.0 if self.last_timestamp is None else timestamp - self.last_timestamp
        if dt < 0:
            raise ValueError('Tracking timestamps must be ordered')
        self.last_timestamp = timestamp

        self.tracks = [track for track in self.tracks if timestamp - track.last_seen <= (self.max_age if track.confirmed else self.tentative_age)]
        for track in self.tracks:
            track.predict(dt)

        matches = self.associate(detections)
        matched_tracks = {i for i, _ in matches}
        matched_detections = {j for _, j in matches}

        for i, j in matches:
            self.tracks[i].update(detections[j], timestamp, self.min_hits)

        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.consecutive_hits = 0

        for j, detection in enumerate(detections):
            if j in matched_detections:
                continue
            self.tracks.append(CameraTrack(self.next_id, detection, timestamp, self.image_width, self.min_hits))
            self.next_id += 1

        return [track.snapshot() for track in self.tracks if track.confirmed]


class DepthCameraTracker(MultiObjectTracker):
    """Track horizontal position and depth using the existing metric tracker."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.last_detections = {}
        self.current_detections = {}

    def associate(self, detections):
        """Preserve the exact assignment to each cluster for visualization."""
        matches = super().associate(detections)
        self.current_detections = {self.tracks[i].id: detections[j] for i, j in matches}
        used = {j for _, j in matches}
        new_detections = [detection for j, detection in enumerate(detections) if j not in used]
        for track_id, detection in enumerate(new_detections, start=self.next_id):
            self.current_detections[track_id] = detection
        return matches

    def update(self, detections, timestamp):
        """Return persistent optical-frame XZ tracks and their last observed boxes."""
        measurements = [{**detection, 'position': np.asarray(detection['xyz'])[[0, 2]]} for detection in detections]
        states = super().update(measurements, timestamp)
        self.last_detections.update(self.current_detections)
        active = {track.id for track in self.tracks}
        self.last_detections = {key: value for key, value in self.last_detections.items() if key in active}
        snapshots = []
        for state in states:
            detection = self.last_detections[state['track_id']]
            snapshots.append({'track_id': state['track_id'], 'x_m': state['x'], 'z_m': state['y'], 'vx_mps': state['vx'], 'vz_mps': state['vy'], 'matched': state['matched'], 'hits': state['hits'], 'position_std_m': state['position_std'], 'cluster_id': detection['label'] if state['matched'] else -1, 'observed_x_m': float(detection['xyz'][0]), 'observed_y_m': float(detection['xyz'][1]), 'observed_z_m': float(detection['xyz'][2]), 'x': int(detection['bbox'][0]), 'y': int(detection['bbox'][1]), 'width': int(detection['bbox'][2]), 'height': int(detection['bbox'][3])})
        return snapshots
