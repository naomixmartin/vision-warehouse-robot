import numpy as np
from scipy.optimize import linear_sum_assignment

from robotics.kalman_filter import ConstantVelocityKalmanFilter


def gated_assignment(cost, allowed):
    """Find one-to-one assignments while prioritizing valid match count."""
    if not cost.size or not np.any(allowed):
        return []

    penalty = (float(np.max(cost[allowed])) + 1.0) * (min(cost.shape) + 1)
    rows, cols = linear_sum_assignment(np.where(allowed, cost, penalty))
    return [(int(row), int(col)) for row, col in zip(rows, cols) if allowed[row, col]]


class Track:
    """Maintain the state and lifetime of one object track."""

    def __init__(self, track_id, detection, timestamp, measurement_std, acceleration_std, min_hits):
        self.id = track_id
        self.filter = ConstantVelocityKalmanFilter(detection['position'], detection.get('measurement_std', measurement_std), acceleration_std)
        self.created = timestamp
        self.last_seen = timestamp
        self.hits = 1
        self.consecutive_hits = 1
        self.confirmed = min_hits <= 1
        self.required_hits = min_hits
        self.matched = True
        self.extent = np.asarray(detection['extent'], dtype=float).copy() if 'extent' in detection else None

    def update(self, detection, timestamp, min_hits):
        """Update the filter and confirm a repeatedly observed track."""
        self.filter.update(detection['position'], detection.get('measurement_std'))
        if 'extent' in detection:
            extent = np.asarray(detection['extent'], dtype=float)
            self.extent = extent.copy() if self.extent is None else 0.9 * self.extent + 0.1 * extent
        self.last_seen = timestamp
        self.hits += 1
        self.consecutive_hits += 1
        self.confirmed = self.confirmed or self.consecutive_hits >= max(min_hits, self.required_hits)
        self.matched = True

    def snapshot(self):
        """Return an independent copy of the current tracking state."""
        x, y, vx, vy = self.filter.state
        return {'track_id': self.id, 'x': x, 'y': y, 'vx': vx, 'vy': vy, 'matched': self.matched, 'hits': self.hits, 'position_std': float(np.sqrt(np.trace(self.filter.covariance[:2, :2])))}


class MultiObjectTracker:
    """Associate detections and manage independent constant-velocity tracks."""

    def __init__(self, min_hits=3, max_age=1.2, tentative_age=0.2, distance_gate=0.65, mahalanobis_gate=9.21, measurement_std=0.12, acceleration_std=0.8, sparse_min_hits=6):
        self.min_hits = min_hits
        self.sparse_min_hits = max(min_hits, sparse_min_hits)
        self.max_age = max_age
        self.tentative_age = tentative_age
        self.distance_gate = distance_gate
        self.mahalanobis_gate = mahalanobis_gate
        self.measurement_std = measurement_std
        self.acceleration_std = acceleration_std
        self.tracks = []
        self.next_id = 1
        self.last_timestamp = None

    def predicted_tracks(self, timestamp, max_gap=0.25):
        """Return recent confirmed track predictions without mutating the filters."""
        dt = 0.0 if self.last_timestamp is None else timestamp - self.last_timestamp
        if dt < 0:
            raise ValueError('Tracking timestamps must be ordered')
        return [{'track_id': track.id, 'position': track.filter.state[:2] + dt * track.filter.state[2:], 'extent': track.extent.copy() if track.extent is not None else None} for track in self.tracks if track.confirmed and timestamp - track.last_seen <= min(max_gap, self.max_age)]

    def associate(self, detections):
        """Match predicted tracks to detections using gated Mahalanobis costs."""
        cost = np.zeros((len(self.tracks), len(detections)))
        allowed = np.zeros(cost.shape, dtype=bool)

        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(detections):
                position = detection['position']
                distance = np.linalg.norm(position - track.filter.state[:2])
                cost[i, j] = track.filter.mahalanobis_squared(position, detection.get('measurement_std'))
                allowed[i, j] = distance <= self.distance_gate and cost[i, j] <= self.mahalanobis_gate

        sparse = np.array([detection.get('sparse', False) for detection in detections], dtype=bool)
        if not sparse.any():
            return gated_assignment(cost, allowed)

        # reliable observations get first choice; sparse observations only fill gaps
        matches = []
        remaining_tracks = list(range(len(self.tracks)))
        for columns, confirmed_only in ((np.flatnonzero(~sparse), False), (np.flatnonzero(sparse), True), (np.flatnonzero(sparse), False)):
            rows = [i for i in remaining_tracks if not confirmed_only or self.tracks[i].confirmed]
            used = {j for _, j in matches}
            columns = [int(j) for j in columns if j not in used]
            selection = np.ix_(rows, columns)
            new_matches = [(rows[i], columns[j]) for i, j in gated_assignment(cost[selection], allowed[selection])]
            matches.extend(new_matches)
            matched = {i for i, _ in new_matches}
            remaining_tracks = [i for i in remaining_tracks if i not in matched]
        return matches

    def update(self, detections, timestamp):
        """Predict, associate, update, and return confirmed tracks."""
        dt = 0.0 if self.last_timestamp is None else timestamp - self.last_timestamp
        if dt < 0:
            raise ValueError('Tracking timestamps must be ordered')
        self.last_timestamp = timestamp

        # expire old tracks before attempting new associations
        self.tracks = [track for track in self.tracks if timestamp - track.last_seen <= (self.max_age if track.confirmed else self.tentative_age)]
        for track in self.tracks:
            track.filter.predict(dt)
            track.matched = False

        matches = self.associate(detections)
        matched_tracks = {i for i, _ in matches}
        matched_detections = {j for _, j in matches}

        for i, j in matches:
            self.tracks[i].update(detections[j], timestamp, self.sparse_min_hits if detections[j].get('sparse', False) else self.min_hits)

        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.consecutive_hits = 0

        for j, detection in enumerate(detections):
            if j in matched_detections:
                continue
            self.tracks.append(Track(self.next_id, detection, timestamp, self.measurement_std, self.acceleration_std, self.sparse_min_hits if detection.get('sparse', False) else self.min_hits))
            self.next_id += 1

        return [track.snapshot() for track in self.tracks if track.confirmed]
