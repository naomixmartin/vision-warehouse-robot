import math


class RegulatedPurePursuit:
    """
    Follow a 2D path with regulated speed and collision prediction.

    The collision callback must check the robot center against
    a footprint-inflated obstacle map.
    """

    def __init__(
        self,
        lookahead_distance=0.5,
        max_speed=0.3,
        max_angular_speed=1.0,
        min_turning_radius=0.6,
        goal_tolerance=0.08,
        rotate_threshold=0.8,
        approach_distance=0.6,
        max_deceleration=0.5,
        slowdown_distance=0.5,
        collision_horizon=1.5,
        simulation_step=0.05
    ):
        params = (
            lookahead_distance, max_speed, max_angular_speed,
            min_turning_radius, goal_tolerance, rotate_threshold,
            approach_distance, max_deceleration,
            slowdown_distance, collision_horizon, simulation_step
        )
        if any(value <= 0 for value in params):
            raise ValueError("Controller parameters must be positive.")

        self.lookahead_distance = lookahead_distance
        self.max_speed = max_speed
        self.max_angular_speed = max_angular_speed
        self.min_turning_radius = min_turning_radius
        self.goal_tolerance = goal_tolerance
        self.rotate_threshold = rotate_threshold
        self.approach_distance = approach_distance
        self.max_deceleration = max_deceleration
        self.slowdown_distance = slowdown_distance
        self.collision_horizon = collision_horizon
        self.simulation_step = simulation_step

        self.path = []
        self.progress_index = 0
        self.status = "no_path"

    @staticmethod
    def wrap_angle(angle):
        """Normalize an angle to [-pi, pi]."""
        return math.atan2(math.sin(angle), math.cos(angle))

    def set_path(self, path):
        """Assign a new path and reset tracking progress."""
        if len(path) < 2:
            raise ValueError("Path must contain at least two points.")

        self.path = [tuple(map(float, p[:2])) for p in path]
        self.progress_index = 0
        self.status = "tracking"

    def closest_point(self, pose):
        """Project the robot onto the remaining path."""
        x, y, _ = pose
        best_distance = float("inf")
        best_index = self.progress_index
        best_t = 0.0

        # do not search behind the previously reached segment
        for i in range(self.progress_index, len(self.path) - 1):
            ax, ay = self.path[i]
            bx, by = self.path[i + 1]
            dx, dy = bx - ax, by - ay
            length_sq = dx * dx + dy * dy

            if length_sq < 1e-12:
                continue

            t = ((x - ax) * dx + (y - ay) * dy) / length_sq
            t = max(0.0, min(1.0, t))

            px = ax + t * dx
            py = ay + t * dy
            distance = math.hypot(x - px, y - py)

            if distance < best_distance:
                best_distance = distance
                best_index = i
                best_t = t

        self.progress_index = best_index
        return best_index, best_t

    def find_lookahead(self, pose):
        """Find a target ahead of the closest path projection."""
        index, t = self.closest_point(pose)
        remaining = self.lookahead_distance

        for i in range(index, len(self.path) - 1):
            ax, ay = self.path[i]
            bx, by = self.path[i + 1]
            length = math.hypot(bx - ax, by - ay)

            if length < 1e-12:
                continue

            start_t = t if i == index else 0.0
            available = (1.0 - start_t) * length

            if remaining <= available:
                fraction = start_t + remaining / length
                return (ax + fraction * (bx - ax), ay + fraction * (by - ay))

            remaining -= available

        return self.path[-1]

    def remaining_distance(self, pose):
        """Estimate remaining distance along the planned path."""
        index, t = self.closest_point(pose)
        ax, ay = self.path[index]
        bx, by = self.path[index + 1]

        distance = (1.0 - t) * math.hypot(bx - ax, by - ay)

        for i in range(index + 1, len(self.path) - 1):
            x1, y1 = self.path[i]
            x2, y2 = self.path[i + 1]
            distance += math.hypot(x2 - x1, y2 - y1)

        return distance

    def regulate_speed(self, curvature, distance_to_goal, clearance=None):
        """Reduce speed based on curvature, clearance, and goal distance."""
        speed = self.max_speed

        # slow when the requested turning radius is small
        if abs(curvature) > 1e-9:
            radius = 1.0 / abs(curvature)
            if radius < self.min_turning_radius:
                speed *= radius / self.min_turning_radius

        # slow when obstacles are nearby
        if clearance is not None:
            if clearance <= 0:
                return 0.0
            factor = min(1.0, clearance / self.slowdown_distance)
            speed *= factor

        # slow as the end of the path approaches
        if distance_to_goal < self.approach_distance:
            speed *= distance_to_goal / self.approach_distance

        # keep commanded speed low enough to stop near the goal
        braking_speed = math.sqrt(2.0 * self.max_deceleration * distance_to_goal)
        speed = min(speed, braking_speed)

        return max(0.0, speed)

    def collision_free(self, pose, v, omega, is_collision):
        """
        Predict motion and test the robot's inflated footprint.

        is_collision(x, y) must return True for unsafe positions.
        """
        x, y, yaw = pose

        if is_collision(x, y):
            return False

        horizon = self.collision_horizon
        steps = max(1, math.ceil(horizon / self.simulation_step))
        dt = horizon / steps

        for _ in range(steps):
            if abs(omega) < 1e-9:
                x += v * math.cos(yaw) * dt
                y += v * math.sin(yaw) * dt
            else:
                next_yaw = yaw + omega * dt
                x += (v / omega) * (math.sin(next_yaw) - math.sin(yaw))
                y -= (v / omega) * (math.cos(next_yaw) - math.cos(yaw))
                yaw = next_yaw

            if is_collision(x, y):
                return False

        return True

    def compute_command(self, pose, is_collision, clearance_at=None):
        """
        Compute safe linear and angular velocity commands.

        pose: (x, y, yaw)
        is_collision(x, y): collision callback for inflated costmap
        clearance_at(x, y): optional distance-to-obstacle callback

        Returns:
            (linear_velocity, angular_velocity)
        """
        if not self.path:
            self.status = "no_path"
            return 0.0, 0.0

        x, y, yaw = pose

        if is_collision(x, y):
            self.status = "collision_blocked"
            return 0.0, 0.0

        goal_x, goal_y = self.path[-1]
        goal_distance = math.hypot(goal_x - x, goal_y - y)

        remaining = self.remaining_distance(pose)

        if goal_distance <= self.goal_tolerance and (remaining <= self.lookahead_distance):
            self.status = "goal_reached"
            return 0.0, 0.0

        target_x, target_y = self.find_lookahead(pose)
        dx = target_x - x
        dy = target_y - y

        target_heading = math.atan2(dy, dx)
        heading_error = self.wrap_angle(target_heading - yaw)

        # rotate in place instead of attempting a very sharp arc
        if abs(heading_error) > self.rotate_threshold:
            omega = math.copysign(self.max_angular_speed, heading_error)

            if not self.collision_free(pose, 0.0, omega, is_collision):
                self.status = "collision_blocked"
                return 0.0, 0.0

            self.status = "rotating"
            return 0.0, omega

        # transform the lookahead point into robot coordinates
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        distance_sq = dx * dx + dy * dy

        if distance_sq < 1e-12:
            self.status = "tracking"
            return 0.0, 0.0

        curvature = 2.0 * local_y / distance_sq

        clearance = None
        if clearance_at is not None:
            clearance = clearance_at(x, y)

        speed = self.regulate_speed(curvature, min(remaining, goal_distance), clearance)

        # enforce the maximum angular velocity
        if abs(curvature) > 1e-9:
            speed = min(speed, self.max_angular_speed / abs(curvature))

        omega = speed * curvature

        # reduce speed if the predicted motion is unsafe
        for _ in range(12):
            if self.collision_free(pose, speed, omega, is_collision):
                self.status = "tracking"
                return speed, omega

            speed *= 0.5
            omega = speed * curvature

        self.status = "collision_blocked"
        return 0.0, 0.0


class FrontierPurePursuit(RegulatedPurePursuit):
    """Use precise waypoint tracking when pursuit arcs cannot make progress."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.precise_target = None
        self.precise_index = None

    def set_path(self, path):
        super().set_path(path)
        self.precise_target = None
        self.precise_index = None

    def compute_command(self, pose, is_collision, clearance_at=None):
        if self.precise_index is None:
            v, w = super().compute_command(pose, is_collision, clearance_at)
            if self.status in ('goal_reached', 'rotating', 'no_path') or is_collision(*pose[:2]) or v >= 0.02:
                return v, w
            self.precise_index = self.progress_index
        x, y, yaw = pose
        if is_collision(x, y):
            self.status = 'collision_blocked'
            return 0.0, 0.0
        if math.dist((x, y), self.path[-1]) <= self.goal_tolerance and self.remaining_distance(pose) <= self.lookahead_distance:
            self.status = 'goal_reached'
            return 0.0, 0.0
        if self.precise_target is not None and math.dist((x, y), self.path[self.precise_target]) <= 0.004:
            self.precise_index = self.precise_target+1
            self.precise_target = None
        if self.precise_target is None:
            # include the current segment's initial cell center for tight turns
            for i in range(self.precise_index, len(self.path)):
                target = self.path[i]
                distance = math.dist((x, y), target)
                if distance > self.lookahead_distance:
                    break
                if distance <= 0.004:
                    self.precise_index = i+1
                    continue
                steps = max(1, math.ceil(distance/0.005))
                if all(not is_collision(x+(target[0]-x)*j/steps, y+(target[1]-y)*j/steps) for j in range(1, steps+1)):
                    self.precise_target = i
        if self.precise_target is None:
            self.status = 'collision_blocked'
            return 0.0, 0.0
        target = self.path[self.precise_target]
        distance = math.dist((x, y), target)
        error = self.wrap_angle(math.atan2(target[1]-y, target[0]-x)-yaw)
        if abs(error) > 0.025:
            self.status = 'rotating'
            return 0.0, max(-self.max_angular_speed, min(self.max_angular_speed, 3.0*error))
        clearance = clearance_at(x, y) if clearance_at is not None else self.slowdown_distance
        speed = min(self.max_speed*min(1.0, clearance/self.slowdown_distance), distance/self.collision_horizon)
        for _ in range(12):
            if speed > 1e-5 and self.collision_free(pose, speed, 0.0, is_collision):
                self.status = 'tracking'
                return speed, 0.0
            speed *= 0.5
        self.status = 'collision_blocked'
        return 0.0, 0.0
