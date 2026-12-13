import numpy as np

from robotics.lidar import scan_to_points


def transform_points(points, pose):
    """Transform planar points from a local frame to its parent frame."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    return np.asarray(points) @ rotation.T + np.array([x, y])


def compose_pose(parent, child):
    """Compose two planar rigid transformations."""
    xy = transform_points(np.asarray(child[:2]).reshape(1, 2), parent)[0]
    return np.array([*xy, parent[2] + child[2]])


def quaternion_yaw(rows):
    """Extract yaw angles from quaternion columns in a pose table."""
    qx, qy, qz, qw = (rows[key].to_numpy() for key in ('qx', 'qy', 'qz', 'qw'))
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def interpolate_poses(rows, timestamps, max_gap=0.25):
    """Interpolate timestamped poses without extrapolating across missing data."""
    rows = rows.sort_values('timestamp').drop_duplicates('timestamp')
    source = rows.timestamp.to_numpy(dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    if len(source) < 2:
        raise ValueError('At least two pose samples are required')

    yaw = np.unwrap(quaternion_yaw(rows))
    poses = np.column_stack([np.interp(timestamps, source, values) for values in (rows.x, rows.y, yaw)])
    right = np.searchsorted(source, timestamps, side='left')
    right = np.clip(right, 1, len(source) - 1)
    gaps = source[right] - source[right - 1]
    exact = np.isclose(timestamps, source[right], rtol=0, atol=1e-9) | np.isclose(timestamps, source[right - 1], rtol=0, atol=1e-9)
    valid = (timestamps >= source[0]) & (timestamps <= source[-1]) & ((gaps <= max_gap) | exact)
    return poses, valid


def scan_geometry(ranges, scan_params, robot_pose, lidar_pose):
    """Convert valid ranges to map points while retaining their beam indices."""
    ranges = np.asarray(ranges, dtype=float)
    valid = np.isfinite(ranges) & (ranges >= scan_params['range_min']) & (ranges <= scan_params['range_max'])
    indices = np.flatnonzero(valid)
    local = scan_to_points(ranges, scan_params['angle_min'], scan_params['angle_increment'], scan_params['range_min'], scan_params['range_max'])
    sensor_pose = compose_pose(robot_pose, lidar_pose)
    points = transform_points(local, sensor_pose)
    return points, indices, ranges[indices], sensor_pose


def cluster_points(points, indices, distances, beam_count, angle_increment, min_points=3, base_gap=0.08, gap_scale=2.0, max_beam_gap=2):
    """Cluster angularly ordered foreground returns using range-adaptive gaps."""
    if not len(points):
        return []

    separation = np.linalg.norm(np.diff(points, axis=0), axis=1)
    beam_gaps = np.diff(indices)
    threshold = base_gap + gap_scale * np.minimum(distances[:-1], distances[1:]) * abs(angle_increment) * beam_gaps
    breaks = np.flatnonzero((separation > threshold) | (beam_gaps > max_beam_gap)) + 1
    groups = list(np.split(np.arange(len(points)), breaks))

    # merge across the angular seam only for a full-circle scan
    if len(groups) > 1 and abs(angle_increment) * (beam_count - 1) >= 2 * np.pi - 0.05:
        gap = int(indices[0] + beam_count - indices[-1])
        threshold = base_gap + gap_scale * min(distances[0], distances[-1]) * abs(angle_increment) * gap
        if gap <= max_beam_gap and np.linalg.norm(points[0] - points[-1]) <= threshold:
            groups[0] = np.concatenate((groups[-1], groups[0]))
            groups.pop()

    return [points[group] for group in groups if len(group) >= min_points]


def dbscan_clusters(points, epsilon=0.40, min_samples=3, min_points=3):
    """Cluster foreground points by spatial density in map coordinates."""
    if not len(points):
        return []
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=epsilon, min_samples=min_samples).fit_predict(points)
    return [points[labels == label] for label in np.unique(labels) if label >= 0 and np.count_nonzero(labels == label) >= min_points]


def two_stage_clusters(points, epsilon, min_samples, min_points):
    """Preserve primary DBSCAN clusters and recover pairs from unused points."""
    if not len(points):
        return []
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=epsilon, min_samples=min_samples).fit_predict(points)
    used = np.zeros(len(points), dtype=bool)
    groups = []
    for label in np.unique(labels):
        mask = labels == label
        if label >= 0 and mask.sum() >= min_points:
            groups.append((points[mask], False))
            used |= mask
    groups.extend((cluster, True) for cluster in dbscan_clusters(points[~used], epsilon, 2, 2))
    return groups


def blocked_rays(occupancy_map, origin, points, tolerance):
    """Identify returns with an occupied map cell strictly before the endpoint."""
    blocked = np.zeros(len(points), dtype=bool)
    if not len(points):
        return blocked

    # only trust ray tests when the sensor origin is in known free space
    rows, cols, inside = occupancy_map.world_to_grid(np.asarray(origin).reshape(1, 2))
    if not inside[0] or not occupancy_map.free[rows[0], cols[0]]:
        return blocked

    vectors = points - origin
    distances = np.linalg.norm(vectors, axis=1)
    step = occupancy_map.resolution / 2
    limits = np.maximum(distances - tolerance, 0.0)
    samples = np.arange(step, limits.max(), step)
    if not len(samples):
        return blocked

    # sample rays at half-cell spacing, stopping before the endpoint tolerance
    directions = vectors / np.maximum(distances[:, None], 1e-9)
    positions = origin + directions[:, None, :] * samples[None, :, None]
    rows, cols, inside = occupancy_map.world_to_grid(positions.reshape(-1, 2))
    occupied = np.zeros(len(rows), dtype=bool)
    occupied[inside] = occupancy_map.occupied[rows[inside], cols[inside]]
    return np.any(occupied.reshape(len(points), -1) & (samples[None, :] < limits[:, None]), axis=1)


def cluster_center(cluster, origin, center_offset):
    """Estimate a center from a visible surface and the sensor direction."""
    surface = cluster.mean(axis=0)
    direction = surface - origin
    return surface + center_offset * direction / max(np.linalg.norm(direction), 1e-9)


def refine_clusters(clusters, predictions, origin, center_offset=0.10, min_points=3, guide_radius=0.65, min_separation=0.35, min_gap=0.12, extent_padding=0.40):
    """Split supported merged clusters and reunite plausible extended-object fragments."""
    events = []
    if not clusters or not predictions:
        return clusters, events
    positions = np.asarray([track['position'] for track in predictions], dtype=float)
    directions = positions - origin
    seeds = positions - center_offset * directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9)
    # each track must have point support, not merely be close to a cluster centroid
    supports = [np.linalg.norm(cluster[:, None, :] - seeds[None, :, :], axis=2).min(axis=0) <= guide_radius for cluster, _ in clusters]
    support_counts = np.sum(supports, axis=0)
    refined = []
    for (cluster, sparse), support in zip(clusters, supports):
        candidates = np.flatnonzero(support & (support_counts == 1))
        # only split when exactly two tracks have exclusive support in this cluster
        if not sparse and len(candidates) == 2 and support.sum() == 2 and len(cluster) >= 2 * min_points:
            first, second = candidates
            separation = np.linalg.norm(seeds[first] - seeds[second])
            if separation >= min_separation:
                distances = np.linalg.norm(cluster[:, None, :] - seeds[candidates][None, :, :], axis=2)
                labels = np.argmin(distances, axis=1)
                groups = [cluster[labels == index] for index in range(2)]
                if all(len(group) >= min_points for group in groups):
                    centers = np.array([cluster_center(group, origin, center_offset) for group in groups])
                    gap = np.linalg.norm(groups[0][:, None, :] - groups[1][None, :, :], axis=2).min()
                    errors = np.linalg.norm(centers - positions[candidates], axis=1)
                    if gap >= min_gap and np.linalg.norm(centers[0] - centers[1]) >= min_separation and np.all(errors <= guide_radius):
                        refined.extend((group, False) for group in groups)
                        events.append({'action': 'split', 'track_ids': f"{predictions[first]['track_id']};{predictions[second]['track_id']}", 'input_clusters': 1, 'output_clusters': 2, 'point_count': len(cluster), 'gap_m': float(gap)})
                        continue
        refined.append((cluster, sparse))

    # only a previously extended track may claim multiple fragments; never merge across competing tracks
    consumed = set()
    merged = []
    for index, track in enumerate(predictions):
        extent = track.get('extent')
        if extent is None or np.linalg.norm(extent) < 0.90:
            continue
        # use the prior measured extent, with modest tolerance, around the predicted surface
        half_extent = np.asarray(extent) / 2 + extent_padding
        candidates = []
        for j, (cluster, sparse) in enumerate(refined):
            if j in consumed or sparse or not np.all(np.abs(cluster - seeds[index]) <= half_extent):
                continue
            nearby = np.linalg.norm(cluster[:, None, :] - seeds[None, :, :], axis=2).min(axis=0) <= guide_radius
            nearby[index] = False
            if not nearby.any():
                candidates.append(j)
        if len(candidates) != 2:
            continue
        first, second = [refined[j][0] for j in candidates]
        combined = np.concatenate([first, second])
        gap = np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2).min()
        if gap > 0.90 or np.any(np.ptp(combined, axis=0) > extent + extent_padding) or np.linalg.norm(cluster_center(combined, origin, center_offset) - positions[index]) > guide_radius:
            continue
        # require the combined measurement to be more consistent with the prior center
        combined_error = np.linalg.norm(cluster_center(combined, origin, center_offset) - positions[index])
        individual_errors = [np.linalg.norm(cluster_center(group, origin, center_offset) - positions[index]) for group in (first, second)]
        if combined_error >= min(individual_errors):
            continue
        consumed.update(candidates)
        merged.append((combined, False))
        events.append({'action': 'merge', 'track_ids': str(track['track_id']), 'input_clusters': 2, 'output_clusters': 1, 'point_count': len(combined), 'gap_m': float(gap)})
    return [item for j, item in enumerate(refined) if j not in consumed] + merged, events


class LidarDetector:
    """Detect unexpected clusters in a static occupancy map."""

    def __init__(self, occupancy_map, tolerance=0.12, min_points=3, center_offset=0.10, max_extent=1.5, clustering="adaptive", epsilon=0.40, dbscan_min_samples=3, ray_filter=False, track_guided=False, guide_radius=0.65, include_geometry=False):
        self.map = occupancy_map
        self.tolerance = tolerance
        self.min_points = min_points
        self.center_offset = center_offset
        self.max_extent = max_extent
        self.clustering = clustering
        self.epsilon = epsilon
        self.dbscan_min_samples = dbscan_min_samples
        self.ray_filter = ray_filter
        self.track_guided = track_guided
        self.guide_radius = guide_radius
        self.include_geometry = include_geometry
        self.last_refinement_events = []
        self.last_ray_rejected = np.empty(0, dtype=bool)
        if clustering not in ("adaptive", "dbscan", "two-stage"):
            raise ValueError("Unknown clustering method")

    def detect(self, ranges, scan_params, robot_pose, lidar_pose, predictions=None):
        """Return detections and point classifications for a single scan."""
        points, indices, distances, sensor_pose = scan_geometry(ranges, scan_params, robot_pose, lidar_pose)
        foreground, static, unknown = self.map.classify(points, self.tolerance)
        self.last_ray_rejected = np.zeros(len(points), dtype=bool)
        if self.ray_filter:
            self.last_ray_rejected[foreground] = blocked_rays(self.map, sensor_pose[:2], points[foreground], self.tolerance)
            foreground &= ~self.last_ray_rejected
            unknown |= self.last_ray_rejected
        if self.clustering == "two-stage":
            clusters = two_stage_clusters(points[foreground], self.epsilon, self.dbscan_min_samples, self.min_points)
        elif self.clustering == "dbscan":
            clusters = [(cluster, False) for cluster in dbscan_clusters(points[foreground], self.epsilon, self.dbscan_min_samples, self.min_points)]
        else:
            clusters = [(cluster, False) for cluster in cluster_points(points[foreground], indices[foreground], distances[foreground], len(ranges), scan_params['angle_increment'], min_points=self.min_points)]
        self.last_refinement_events = []
        if self.track_guided and predictions:
            clusters, self.last_refinement_events = refine_clusters(clusters, predictions, sensor_pose[:2], self.center_offset, self.min_points, self.guide_radius)
        detections = []

        for cluster, sparse in clusters:
            extent = np.ptp(cluster, axis=0)
            if self.max_extent is not None and np.linalg.norm(extent) > self.max_extent:
                continue

            surface = cluster.mean(axis=0)
            direction = surface - sensor_pose[:2]
            distance = np.linalg.norm(direction)
            center = surface + self.center_offset * direction / max(distance, 1e-9)
            detection = {'position': center, 'surface': surface, 'extent': extent, 'points': len(cluster), 'sparse': sparse}
            if self.include_geometry:
                detection['cluster'] = cluster.copy()
            detections.append(detection)

        return detections, points, foreground, static, unknown
