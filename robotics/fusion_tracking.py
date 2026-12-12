"""Detection-level fusion for asynchronous planar object measurements."""

import numpy as np

from robotics.multi_object_tracking import MultiObjectTracker, Track, gated_assignment


SENSORS = ('lidar', 'depth')


def map_from_base(pose):
    """Construct a homogeneous map-to-base pose matrix from planar odometry."""
    x, y, yaw = np.asarray(pose, dtype=float)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0., x], [s, c, 0., y], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def depth_detection_to_map(detection, map_pose, base_from_camera):
    """Transform the full optical XYZ centroid into a planar map measurement."""
    transform = map_from_base(map_pose) @ base_from_camera
    xyz = np.asarray(detection['xyz'], dtype=float)
    world = transform[:3, :3] @ xyz + transform[:3, 3]
    result = {**detection, 'position': world[:2], 'world_xyz': world}
    if 'cluster_points' in detection:
        points = detection['cluster_points'] @ transform[:3, :3].T + transform[:3, 3]
        result['extent'] = np.ptp(points[:, :2], axis=0)
    return result


class FusedTrack(Track):
    """Maintain one identity and independent observation histories per sensor."""

    def __init__(self, track_id, detection, timestamp, measurement_std, acceleration_std, min_hits, sensor):
        super().__init__(track_id, detection, timestamp, measurement_std, acceleration_std, min_hits)
        self.sensor_streaks = {name: int(name == sensor) for name in SENSORS}
        self.sensor_hits = self.sensor_streaks.copy()
        self.sensor_last_seen = {sensor: timestamp}
        self.last_sensor = sensor
        self.sensor_required_hits = {sensor: min_hits}
        self.sensor_geometry = {}
        self.record_geometry(detection, timestamp, sensor)

    def record_geometry(self, detection, timestamp, sensor):
        """Remember sensor-specific surface positions and extents."""
        if 'extent' in detection:
            self.sensor_geometry[sensor] = (np.asarray(detection['position']).copy(), np.asarray(detection['extent']).copy(), timestamp)
        # lidar refinement must use lidar extent, not the camera footprint
        self.extent = self.sensor_geometry['lidar'][1].copy() if 'lidar' in self.sensor_geometry else None

    def observe(self, detection, timestamp, min_hits, sensor):
        """Correct the shared state and confirm repeated observations from a sensor."""
        self.consecutive_hits = self.sensor_streaks[sensor]
        self.required_hits = self.sensor_required_hits.get(sensor, min_hits)
        if min_hits > self.required_hits and self.consecutive_hits == 0:
            self.required_hits = min_hits
        self.sensor_required_hits[sensor] = self.required_hits
        super().update(detection, timestamp, min_hits)
        self.record_geometry(detection, timestamp, sensor)
        self.sensor_streaks[sensor] = self.consecutive_hits
        self.sensor_hits[sensor] += 1
        self.sensor_last_seen[sensor] = timestamp
        self.last_sensor = sensor

    def miss(self, sensor):
        """Reset only the streak for the sensor that just missed the track."""
        self.sensor_streaks[sensor] = 0
        self.sensor_required_hits.pop(sensor, None)

    def sensor_snapshot(self, timestamp):
        """Expose observation histories alongside the common Kalman state."""
        return {**self.snapshot(), 'last_sensor': self.last_sensor, **{f'{name}_hits': self.sensor_hits[name] for name in SENSORS}, **{f'{name}_age_s': timestamp - self.sensor_last_seen[name] if name in self.sensor_last_seen else None for name in SENSORS}}


class FusionTracker(MultiObjectTracker):
    """Associate each sensor's detections with one shared set of object tracks."""

    def __init__(self, lidar_std=0.25, depth_std=0.15, **kwargs):
        super().__init__(measurement_std=lidar_std, **kwargs)
        self.sensor_std = {'lidar': lidar_std, 'depth': depth_std}
        if any(not np.isfinite(value) or value <= 0 for value in self.sensor_std.values()):
            raise ValueError('Invalid sensor measurement uncertainty')
        self.last_assignments = {}
        self.last_events = []
        self.last_extent_matches = []

    def associate_extent(self, measurements, matches, sensor, timestamp):
        """Recover unique extended-object matches after ordinary association."""
        rows = [i for i in range(len(self.tracks)) if i not in {a for a, _ in matches}]
        cols = [j for j in range(len(measurements)) if j not in {b for _, b in matches}]
        cost = np.zeros((len(rows), len(cols)))
        allowed = np.zeros_like(cost, dtype=bool)
        other = 'depth' if sensor == 'lidar' else 'lidar'
        for a, i in enumerate(rows):
            track = self.tracks[i]
            geometry = track.sensor_geometry.get(other)
            if not track.confirmed or geometry is None or timestamp - geometry[2] > 0.30:
                continue
            position, extent, seen = geometry
            predicted = position + track.filter.state[2:] * (timestamp - seen)
            for b, j in enumerate(cols):
                detection = measurements[j]
                if 'extent' not in detection or detection.get('sparse', False):
                    continue
                size = np.asarray(detection['extent'])
                # require extended geometry on at least one sensor and plausible surface overlap
                if max(np.linalg.norm(extent), np.linalg.norm(size)) < 0.90:
                    continue
                delta = np.abs(detection['position'] - predicted)
                gap = np.linalg.norm(np.maximum(delta - (extent + size) / 2, 0))
                distance = np.linalg.norm(delta)
                if gap > 0.30 or distance > 1.65:
                    continue
                # do not steal a detection near another confirmed prediction
                if any(k != i and t.confirmed and np.linalg.norm(detection['position'] - t.filter.state[:2]) <= self.distance_gate for k, t in enumerate(self.tracks)):
                    continue
                cost[a, b] = gap + 0.1 * distance
                allowed[a, b] = True
        # reject ambiguous fallback associations instead of forcing a merge
        allowed &= (allowed.sum(axis=0, keepdims=True) == 1) & (allowed.sum(axis=1, keepdims=True) == 1)
        for a, b in gated_assignment(cost, allowed):
            i, j = rows[a], cols[b]
            detection = measurements[j]
            # surface centroids are biased; inflate uncertainty for extended fallback updates
            residual = float(np.linalg.norm(detection['position'] - self.tracks[i].filter.state[:2]))
            detection['measurement_std'] = max(detection['measurement_std'], residual / 2, 0.45)
            matches.append((i, j))
            self.last_extent_matches.append({'track_id': self.tracks[i].id, 'detection_id': j, 'sensor': sensor, 'residual_m': residual, 'measurement_std_m': detection['measurement_std']})
        return matches

    def update_sensor(self, detections, timestamp, sensor):
        """Predict and update once for a new observation from either sensor."""
        if sensor not in SENSORS:
            raise ValueError(f'Unknown sensor: {sensor}')
        timestamp = float(timestamp)
        dt = 0.0 if self.last_timestamp is None else timestamp - self.last_timestamp
        if not np.isfinite(timestamp) or dt < 0:
            raise ValueError('Tracking timestamps must be finite and ordered')
        self.last_timestamp = timestamp
        measurements = [{**detection, 'measurement_std': self.sensor_std[sensor]} for detection in detections]
        self.last_assignments = {}
        self.last_events = []

        # expire tracks according to time since either sensor last observed them
        active = []
        for track in self.tracks:
            if timestamp - track.last_seen > (self.max_age if track.confirmed else self.tentative_age):
                self.last_events.append({'track_id': track.id, 'event': 'expired', 'confirmed': track.confirmed})
                continue
            track.filter.predict(dt)
            track.matched = False
            active.append(track)
        self.tracks = active

        self.last_extent_matches = []
        matches = self.associate_extent(measurements, self.associate(measurements), sensor, timestamp)
        matched_tracks = {i for i, _ in matches}
        matched_detections = {j for _, j in matches}
        for i, j in matches:
            track = self.tracks[i]
            detection = measurements[j]
            was_confirmed = track.confirmed
            required_hits = self.sparse_min_hits if detection.get('sparse', False) else self.min_hits
            track.observe(detection, timestamp, required_hits, sensor)
            self.last_assignments[j] = track.id
            if track.confirmed and not was_confirmed:
                self.last_events.append({'track_id': track.id, 'event': 'confirmed', 'confirmed': True})
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.miss(sensor)

        # an unmatched detection may initialize a tentative global identity
        for j, detection in enumerate(measurements):
            if j in matched_detections:
                continue
            required_hits = self.sparse_min_hits if detection.get('sparse', False) else self.min_hits
            track = FusedTrack(self.next_id, detection, timestamp, self.sensor_std[sensor], self.acceleration_std, required_hits, sensor)
            self.tracks.append(track)
            self.last_assignments[j] = track.id
            self.last_events.append({'track_id': track.id, 'event': 'created', 'confirmed': track.confirmed})
            self.next_id += 1
        return [track.sensor_snapshot(timestamp) for track in self.tracks if track.confirmed]
