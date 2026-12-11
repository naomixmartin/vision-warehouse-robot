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
        return self.record_matches(detections, super().associate(detections))

    def record_matches(self, detections, matches):
        """Record assignments and the IDs of newly created tracks."""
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



def cluster_histogram(hsv, u, v, bins=(18, 8)):
    """Return a normalized HSV hue-saturation histogram of cluster pixels."""
    pixels = hsv[v, u].copy()
    if not len(pixels):
        return None
    # hue is unreliable for nearly achromatic pixels
    pixels[pixels[:, 1] < 32, 0] = 0
    histogram, _, _ = np.histogram2d(pixels[:, 0], pixels[:, 1], bins=bins, range=((0, 180), (0, 256)))
    return histogram.ravel() / histogram.sum()


def appearance_distance(first, second):
    """Measure Bhattacharyya distance between normalized histograms."""
    if first is None or second is None:
        return None
    return float(np.sqrt(np.clip(1.0 - np.sqrt(first * second).sum(), 0.0, 1.0)))


class AppearanceDepthTracker(DepthCameraTracker):
    """Extend metric tracking with color association and lost-track recovery."""

    def __init__(self, appearance_weight=0.5, appearance_gate=0.65, reid_gate=0.35, reid_margin=0.12, reid_age=5.0, reid_speed=1.5, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= appearance_weight <= 1 or not 0 < reid_gate <= appearance_gate <= 1 or min(reid_margin, reid_age, reid_speed) <= 0:
            raise ValueError('Invalid appearance parameters')
        self.appearance_weight = appearance_weight
        self.appearance_gate = appearance_gate
        self.reid_gate = reid_gate
        self.reid_margin = reid_margin
        self.reid_age = reid_age
        self.reid_speed = reid_speed
        self.histograms = {}
        self.last_positions = {}
        self.lost = {}
        self.reidentifications = 0
        self.reid_diagnostics = []

    def associate(self, detections):
        """Use motion first, then recover unmatched identities with distinctive appearance."""
        cost = np.zeros((len(self.tracks), len(detections)))
        allowed = np.zeros(cost.shape, dtype=bool)
        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(detections):
                position = detection['position']
                distance = np.linalg.norm(position - track.filter.state[:2])
                innovation = track.filter.mahalanobis_squared(position)
                appearance = appearance_distance(self.histograms.get(track.id), detection.get('appearance'))
                cost[i, j] = innovation / self.mahalanobis_gate if appearance is None else (1 - self.appearance_weight) * innovation / self.mahalanobis_gate + self.appearance_weight * appearance
                allowed[i, j] = distance <= self.distance_gate and innovation <= self.mahalanobis_gate and (appearance is None or appearance <= self.appearance_gate)
        matches = gated_assignment(cost, allowed)
        used_tracks = {i for i, _ in matches}
        used_detections = {j for _, j in matches}
        # recently missed active tracks can also fail their motion gate after a turn
        candidates = [(i, track) for i, track in enumerate(self.tracks) if i not in used_tracks and track.confirmed and self.last_timestamp - track.last_seen >= 0.25]
        candidates += [(None, track) for track in self.lost.values()]
        remaining = [j for j in range(len(detections)) if j not in used_detections]
        recovery_cost = np.zeros((len(candidates), len(remaining)))
        recovery_allowed = np.zeros(recovery_cost.shape, dtype=bool)
        for i, (_, track) in enumerate(candidates):
            gap = self.last_timestamp - track.last_seen
            previous = self.last_positions.get(track.id)
            for column, j in enumerate(remaining):
                detection = detections[j]
                histogram = detection.get('appearance')
                distance = appearance_distance(self.histograms.get(track.id), histogram)
                displacement = float(np.linalg.norm(detection['position'] - previous)) if previous is not None else None
                limit = self.distance_gate + self.reid_speed * gap
                others = [appearance_distance(other, histogram) for key, other in self.histograms.items() if key != track.id]
                nearest = min((other for other in others if other is not None), default=None)
                reason = 'eligible'
                if previous is None or gap > self.reid_age:
                    reason = 'expired_or_missing_position'
                elif distance is None:
                    reason = 'missing_histogram'
                elif distance > self.reid_gate:
                    reason = 'color_gate'
                elif displacement > limit:
                    reason = 'spatial_gate'
                elif nearest is not None and nearest < distance + self.reid_margin:
                    reason = 'ambiguous_color'
                self.reid_diagnostics.append({'timestamp': self.last_timestamp, 'track_id': track.id, 'cluster_id': detection['label'], 'gap_s': gap, 'color_distance': distance, 'nearest_other_color_distance': nearest, 'displacement_m': displacement, 'spatial_limit_m': limit, 'reason': reason})
                if reason == 'eligible':
                    recovery_cost[i, column] = distance
                    recovery_allowed[i, column] = True
        for i, column in gated_assignment(recovery_cost, recovery_allowed):
            index, track = candidates[i]
            j = remaining[column]
            if index is None:
                index = len(self.tracks)
                self.tracks.append(track)
                self.lost.pop(track.id, None)
            # old velocity is unreliable after an extended absence
            track.filter = ConstantVelocityKalmanFilter(detections[j]['position'], self.measurement_std, self.acceleration_std)
            matches.append((index, j))
            self.reidentifications += 1
            self.reid_diagnostics.append({'timestamp': self.last_timestamp, 'track_id': track.id, 'cluster_id': detections[j]['label'], 'reason': 'recovered'})
        return self.record_matches(detections, matches)

    def update(self, detections, timestamp):
        """Retain only confirmed expired identities and update observed appearance."""
        for track in self.tracks:
            if track.confirmed and timestamp - track.last_seen > self.max_age and track.id in self.histograms:
                self.lost[track.id] = track
        for key, track in self.lost.items():
            if timestamp - track.last_seen > self.reid_age:
                self.reid_diagnostics.append({'timestamp': timestamp, 'track_id': key, 'gap_s': timestamp - track.last_seen, 'reason': 'identity_expired'})
        self.lost = {key: track for key, track in self.lost.items() if timestamp - track.last_seen <= self.reid_age}
        valid_ids = {track.id for track in self.tracks if timestamp - track.last_seen <= (self.max_age if track.confirmed else self.tentative_age)} | set(self.lost)
        self.histograms = {key: value for key, value in self.histograms.items() if key in valid_ids}
        self.last_positions = {key: value for key, value in self.last_positions.items() if key in valid_ids}
        states = super().update(detections, timestamp)
        for key, detection in self.current_detections.items():
            histogram = detection.get('appearance')
            if histogram is None:
                continue
            old = self.histograms.get(key)
            self.histograms[key] = histogram.copy() if old is None else 0.8 * old + 0.2 * histogram
            self.last_positions[key] = detection['position'].copy()
        return states
