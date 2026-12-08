import numpy as np
from scipy.ndimage import distance_transform_edt
from robotics.lidar import scan_to_points


class ScanMatcher:
    """Refine odometry predictions using LiDAR likelihood-field matching."""

    def __init__(self, grid, search_distance=0.1, search_angle=np.deg2rad(4),
                 position_step=0.05, angle_step=np.deg2rad(2), sigma=0.15,
                 position_prior=0.1, angle_prior=np.deg2rad(4),
                 prior_weight=0.02, min_improvement=0.005):
        self.grid = grid
        self.search_distance = search_distance
        self.search_angle = search_angle
        self.position_step = position_step
        self.angle_step = angle_step
        self.sigma = sigma
        self.position_prior = position_prior
        self.angle_prior = angle_prior
        self.prior_weight = prior_weight
        self.min_improvement = min_improvement
        self.distance_field = None

        self.reset_diagnostics()

    def reset_diagnostics(self, predicted_pose=None):
        """Reset diagnostics for the next scan."""
        self.last_predicted_pose = predicted_pose
        self.last_candidate_pose = predicted_pose
        self.last_corrected_pose = predicted_pose

        self.last_baseline_score = np.nan
        self.last_best_score = np.nan
        self.last_best_objective = np.nan
        self.last_candidate_score_gain = np.nan
        self.last_motion_penalty = np.nan

        self.last_correction_m = 0.0
        self.last_correction_deg = 0.0
        self.last_score_gain = 0.0
        self.last_accepted = False
        self.last_status = "not_evaluated"
        self.last_point_count = 0

    def score_pose(self, points, pose):
        """Score LiDAR endpoints by their distance to mapped obstacles."""
        x, y, yaw = pose
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)

        world_x = x + points[:, 0] * cos_yaw - points[:, 1] * sin_yaw
        world_y = y + points[:, 0] * sin_yaw + points[:, 1] * cos_yaw

        cols = np.floor(world_x / self.grid.resolution + self.grid.width / 2).astype(int)
        rows = np.floor(world_y / self.grid.resolution + self.grid.height / 2).astype(int)
        valid = (rows >= 0) & (rows < self.grid.height) & (cols >= 0) & (cols < self.grid.width)

        scores = np.zeros(len(points), dtype=float)
        distances = self.distance_field[rows[valid], cols[valid]]
        scores[valid] = np.exp(-0.5 * (distances / self.sigma) ** 2)

        return float(np.mean(scores))

    def motion_penalty(self, dx, dy, da):
        """Penalize departures from the odometry-predicted pose."""
        position_error = (dx ** 2 + dy ** 2) / self.position_prior ** 2
        angle_error = (da / self.angle_prior) ** 2
        return 0.5 * self.prior_weight * (position_error + angle_error)

    def match(self, ranges, angle_min, angle_increment, range_min, range_max, predicted_pose):
        """Find a LiDAR alignment without accepting unreliable large corrections."""
        self.reset_diagnostics(predicted_pose)

        ranges = np.asarray(ranges, dtype=float)
        valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges < range_max)
        occupied = self.grid.grid == 1

        # avoid matching when there is insufficient map or scan information
        if np.count_nonzero(valid) < 20 or np.count_nonzero(occupied) < 20:
            self.last_status = "insufficient_information"
            return predicted_pose

        self.distance_field = distance_transform_edt(~occupied) * self.grid.resolution

        filtered_ranges = np.where(valid, ranges, np.nan)
        points = scan_to_points(filtered_ranges, angle_min, angle_increment, range_min, range_max)
        points = points[::3]

        self.last_point_count = len(points)

        if len(points) < 10:
            self.last_status = "insufficient_points"
            return predicted_pose

        x, y, yaw = predicted_pose
        baseline_score = self.score_pose(points, predicted_pose)
        best_pose = predicted_pose
        best_score = baseline_score
        best_objective = baseline_score
        best_penalty = 0.0

        dx_values = np.arange(-self.search_distance, self.search_distance + self.position_step / 2, self.position_step)
        dy_values = dx_values
        angle_values = np.arange(-self.search_angle, self.search_angle + self.angle_step / 2, self.angle_step)

        for dx in dx_values:
            for dy in dy_values:
                for da in angle_values:
                    candidate = (x + dx, y + dy, yaw + da)
                    score = self.score_pose(points, candidate)
                    penalty = self.motion_penalty(dx, dy, da)
                    objective = score - penalty

                    if objective > best_objective:
                        best_objective = objective
                        best_score = score
                        best_pose = candidate
                        best_penalty = penalty

        score_gain = best_score - baseline_score

        # record the best candidate regardless of whether it is accepted
        self.last_candidate_pose = best_pose
        self.last_baseline_score = baseline_score
        self.last_best_score = best_score
        self.last_best_objective = best_objective
        self.last_candidate_score_gain = score_gain
        self.last_motion_penalty = best_penalty

        # reject corrections with insufficient lidar evidence
        if score_gain < self.min_improvement:
            self.last_status = "rejected"
            return predicted_pose

        dx = best_pose[0] - x
        dy = best_pose[1] - y
        da = (best_pose[2] - yaw + np.pi) % (2 * np.pi) - np.pi

        self.last_correction_m = float(np.hypot(dx, dy))
        self.last_correction_deg = float(np.degrees(da))
        self.last_score_gain = float(score_gain)
        self.last_accepted = True
        self.last_corrected_pose = best_pose
        self.last_status = "accepted"

        return best_pose