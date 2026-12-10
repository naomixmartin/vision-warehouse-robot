from collections import deque
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist

from robotics.lidar_detection import scan_geometry, cluster_points
from robotics.kalman_filter import ConstantVelocityKalmanFilter
from robotics.multi_object_tracking import MultiObjectTracker, Track


class StationaryBackground:
    """Optionally suppress returns consistent with a stationary background."""

    def __init__(self, ranges, poses, tolerance=0.07):
        self.pose = np.median(poses, axis=0)
        self.tolerance = tolerance
        finite = np.isfinite(ranges)
        self.support = finite.mean(axis=0) >= 0.7
        self.depth = np.full(ranges.shape[1], np.nan)
        self.depth[self.support] = np.nanmedian(np.where(finite[:, self.support], ranges[:, self.support], np.nan), axis=0)

    def usable(self, pose):
        """Disable beam-wise subtraction when the viewpoint changes."""
        delta = pose - self.pose
        yaw = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
        return np.linalg.norm(delta[:2]) <= 0.025 and abs(yaw) <= 0.008

    def classify(self, indices, distances):
        known = self.support[indices]
        return known, known & (distances < self.depth[indices] - self.tolerance)


def surface_measurement(cluster, sensor, robot):
    """Measure the visible front surface and nearest actual return."""
    distances = np.linalg.norm(cluster - sensor, axis=1)
    front = cluster[distances <= np.quantile(distances, 0.5) + 0.03]
    surface = np.median(front, axis=0)
    clearance = np.linalg.norm(cluster - robot, axis=1)
    nearest = cluster[np.argmin(clearance)]
    return {'position': surface, 'surface': surface, 'closest': nearest, 'clearance': float(clearance.min()), 'extent': np.ptp(cluster, axis=0), 'points': len(cluster), 'cluster': cluster, 'sensor': sensor, 'robot': robot}


class SurfaceLidarDetector:
    """Extract range-adaptive foreground fragments in physical map coordinates."""

    def __init__(self, occupancy_map, background=None, tolerance=0.12, min_points=2):
        self.map = occupancy_map
        self.background = background
        self.tolerance = tolerance
        self.min_points = min_points

    def detect(self, ranges, scan_params, robot_pose, lidar_pose):
        """Keep fragments separate until the tracker has temporal merge evidence."""
        points, indices, distances, sensor = scan_geometry(ranges, scan_params, robot_pose, lidar_pose)
        foreground, static, unknown = self.map.classify(points, self.tolerance)
        if self.background is not None and self.background.usable(robot_pose):
            known, nearer = self.background.classify(indices, distances)
            rejected = foreground & known & ~nearer
            foreground = foreground & ~rejected
            static = static | rejected
        clusters = cluster_points(points[foreground], indices[foreground], distances[foreground], len(ranges), scan_params['angle_increment'], min_points=self.min_points)
        detections = [surface_measurement(cluster, sensor[:2], robot_pose[:2]) for cluster in clusters]
        return detections, points, foreground, static, unknown


class SurfaceTrack(Track):
    """Maintain an independently associated fragment, even when grouped."""

    def __init__(self, track_id, detection, timestamp, measurement_std, acceleration_std, min_hits):
        super().__init__(track_id, detection, timestamp, measurement_std, acceleration_std, min_hits)
        self.required_hits = max(min_hits, 6 if detection['points'] <= 2 else min_hits)
        self.confirmation_time = 0.20 if detection['points'] <= 2 else 0.12
        self.streak_start = timestamp
        self.confirmed = False
        self.observation = detection
        self.parent_id = None
        self.public_id = None
        self.pending_since = None

    def update(self, detection, timestamp, min_hits):
        if not self.consecutive_hits:
            self.streak_start = timestamp
        was_confirmed = self.confirmed
        super().update(detection, timestamp, self.required_hits)
        self.confirmed = was_confirmed or (self.consecutive_hits >= self.required_hits and timestamp - self.streak_start >= self.confirmation_time - 1e-9)
        self.observation = detection


class PairEvidence:
    """Measure proximity and relative motion from jointly observed fragments."""

    def __init__(self, gap, window=0.8, min_duration=0.35, min_samples=5):
        self.gap = gap
        self.window = window
        self.min_duration = min_duration
        self.min_samples = min_samples
        self.samples = deque()

    def add(self, timestamp, first, second, gap):
        if self.samples and timestamp - self.samples[-1][0] > 0.22:
            self.samples.clear()
        self.samples.append((timestamp, gap, second - first, (first + second) / 2))
        self.prune(timestamp)

    def prune(self, timestamp):
        while self.samples and timestamp - self.samples[0][0] > self.window:
            self.samples.popleft()

    def status(self):
        """Return same-motion, independent-motion, or insufficient evidence."""
        if len(self.samples) < self.min_samples:
            return 'uncertain'
        times = np.array([sample[0] for sample in self.samples])
        duration = times[-1] - times[0]
        if duration < self.min_duration - 1e-9:
            return 'uncertain'
        gaps = np.array([sample[1] for sample in self.samples])
        offsets = np.array([sample[2] for sample in self.samples])
        centers = np.array([sample[3] for sample in self.samples])
        centered = times - times.mean()
        denominator = centered @ centered
        relative_velocity = centered @ offsets / denominator
        joint_velocity = centered @ centers / denominator
        relative_speed = np.linalg.norm(relative_velocity)
        offset_spread = np.median(np.linalg.norm(offsets - np.median(offsets, axis=0), axis=1))
        # use separate thresholds to avoid repeatedly grouping and splitting noisy observations
        if np.mean(gaps > self.gap + 0.10) >= 0.6 or relative_speed > 0.45:
            return 'independent'
        moving_together = np.linalg.norm(joint_velocity) * duration >= 0.08
        close_together = np.mean(gaps <= self.gap) >= 0.8 and gaps[-1] <= self.gap
        if moving_together and close_together and relative_speed <= 0.25 and offset_spread <= 0.12:
            return 'same'
        return 'uncertain'


class PublishedSurface:
    """Filter the combined surface separately from internal fragment associations."""

    def __init__(self, track, timestamp, measurement_std, acceleration_std, detection):
        position = track.filter.state[:2] if detection is None else detection['position']
        self.filter = ConstantVelocityKalmanFilter(position, measurement_std, acceleration_std)
        self.filter.state[2:] = track.filter.state[2:]
        self.last_timestamp = timestamp

    def snapshot(self, track, detection, timestamp, fragment_count):
        dt = timestamp - self.last_timestamp
        self.filter.predict(dt)
        if detection is not None:
            self.filter.update(detection['position'])
        self.last_timestamp = timestamp
        x, y, vx, vy = self.filter.state
        closest = detection['closest'] if detection is not None else [np.nan, np.nan]
        return {'track_id': track.public_id, 'x': x, 'y': y, 'vx': vx, 'vy': vy, 'matched': detection is not None, 'hits': track.hits, 'position_std': float(np.sqrt(np.trace(self.filter.covariance[:2, :2]))), 'closest_x': closest[0], 'closest_y': closest[1], 'clearance_m': detection['clearance'] if detection is not None else np.nan, 'fragment_count': fragment_count}


class SurfaceTracker(MultiObjectTracker):
    """Associate raw fragments and group only sustained, compatible motions."""

    def __init__(self, min_hits=4, max_age=1.2, merge_gap=0.34, decision_time=0.65):
        super().__init__(min_hits=min_hits, max_age=max_age, tentative_age=0.2)
        self.merge_gap = merge_gap
        self.decision_time = decision_time
        self.evidence = {}
        self.surfaces = {}
        self.merged_detections = []

    def expire_tracks(self, timestamp):
        """Preserve a public identity if its primary fragment disappears."""
        alive = [track for track in self.tracks if timestamp - track.last_seen <= (self.max_age if track.confirmed else self.tentative_age)]
        active_ids = {track.id for track in alive}
        for root in self.tracks:
            if root.id in active_ids or root.public_id is None:
                continue
            children = [track for track in alive if track.parent_id == root.id]
            if not children:
                continue
            promoted = max(children, key=lambda track: (track.last_seen, track.hits))
            promoted.parent_id = None
            promoted.public_id = root.public_id
            for child in children:
                if child is not promoted:
                    child.parent_id = promoted.id
        self.tracks = alive
        public_ids = {track.public_id for track in alive if track.public_id is not None}
        self.surfaces = {key: value for key, value in self.surfaces.items() if key in public_ids}
        self.evidence = {key: value for key, value in self.evidence.items() if key[0] in active_ids and key[1] in active_ids}

    def update_evidence(self, timestamp):
        """Collect measured rather than predicted relative motion."""
        for pair in self.evidence.values():
            pair.prune(timestamp)
        observed = sorted((track for track in self.tracks if track.matched), key=lambda track: track.id)
        for first, second in combinations(observed, 2):
            # never collapse independently established object identities
            if first.public_id is not None and second.public_id is not None:
                continue
            key = (first.id, second.id)
            a, b = first.observation, second.observation
            gap = float(cdist(a['cluster'], b['cluster']).min())
            linked = first.parent_id == second.id or second.parent_id == first.id
            if gap > self.merge_gap and key not in self.evidence and not linked:
                continue
            pair = self.evidence.setdefault(key, PairEvidence(self.merge_gap))
            pair.add(timestamp, a['position'], b['position'], gap)
        self.evidence = {key: pair for key, pair in self.evidence.items() if pair.samples}

    def pair_status(self, first, second):
        key = tuple(sorted((first.id, second.id)))
        pair = self.evidence.get(key)
        return pair.status() if pair is not None else 'uncertain'

    def resolve_groups(self, timestamp):
        """Delay nearby births, merge supported fragments, and recover split objects."""
        by_id = {track.id: track for track in self.tracks}
        for track in self.tracks:
            if track.parent_id is None:
                continue
            parent = by_id[track.parent_id]
            if track.matched and parent.matched and self.pair_status(track, parent) == 'independent':
                track.parent_id = None
                track.public_id = track.id
                track.pending_since = None
        for track in sorted(self.tracks, key=lambda item: item.id):
            if track.public_id is not None or track.parent_id is not None or not track.confirmed or not track.matched:
                continue
            candidates = []
            for root in self.tracks:
                if root.public_id is None or not root.matched:
                    continue
                gap = float(cdist(track.observation['cluster'], root.observation['cluster']).min())
                if gap <= self.merge_gap:
                    candidates.append((gap, root, self.pair_status(track, root)))
            compatible = sorted((item for item in candidates if item[2] == 'same'), key=lambda item: item[0])
            unresolved = [item for item in candidates if item[2] == 'uncertain']
            if len(compatible) == 1 and not unresolved:
                track.parent_id = compatible[0][1].id
                track.pending_since = None
                continue
            if compatible or unresolved:
                if track.pending_since is None:
                    track.pending_since = timestamp
                if timestamp - track.pending_since < self.decision_time:
                    continue
            # unresolved evidence is not proof of a duplicate
            track.public_id = track.id
            track.pending_since = None

    def group_observations(self):
        """Combine only supported groups; retain all unresolved detections."""
        groups = {}
        for track in self.tracks:
            if track.matched:
                key = track.id if track.parent_id is None else track.parent_id
                groups.setdefault(key, []).append(track.observation)
        merged = {}
        for key, observations in groups.items():
            cluster = np.concatenate([observation['cluster'] for observation in observations])
            first = observations[0]
            merged[key] = surface_measurement(cluster, first['sensor'], first['robot'])
            merged[key]['fragment_count'] = len(observations)
        self.merged_detections = list(merged.values())
        return merged

    def update(self, detections, timestamp):
        """Predict, associate one-to-one, accumulate evidence, and publish surfaces."""
        dt = 0.0 if self.last_timestamp is None else timestamp - self.last_timestamp
        if dt < 0:
            raise ValueError('Tracking timestamps must be ordered')
        self.last_timestamp = timestamp
        self.expire_tracks(timestamp)
        for track in self.tracks:
            track.filter.predict(dt)
            track.matched = False
        matches = self.associate(detections)
        matched_tracks = {i for i, _ in matches}
        matched_detections = {j for _, j in matches}
        for i, j in matches:
            self.tracks[i].update(detections[j], timestamp, self.min_hits)
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.consecutive_hits = 0
        for j, detection in enumerate(detections):
            if j not in matched_detections:
                self.tracks.append(SurfaceTrack(self.next_id, detection, timestamp, self.measurement_std, self.acceleration_std, self.min_hits))
                self.next_id += 1
        self.update_evidence(timestamp)
        self.resolve_groups(timestamp)
        merged = self.group_observations()
        snapshots = []
        for root in self.tracks:
            if root.public_id is None:
                continue
            detection = merged.get(root.id)
            if root.public_id not in self.surfaces:
                self.surfaces[root.public_id] = PublishedSurface(root, timestamp, self.measurement_std, self.acceleration_std, detection)
            fragment_count = detection['fragment_count'] if detection is not None else 0
            snapshots.append(self.surfaces[root.public_id].snapshot(root, detection, timestamp, fragment_count))
        return snapshots
