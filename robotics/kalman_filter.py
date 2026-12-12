import numpy as np


class ConstantVelocityKalmanFilter:
    """Estimate planar position and velocity from position observations."""

    def __init__(self, position, measurement_std=0.12, acceleration_std=0.8):
        self.state = np.array([*position, 0.0, 0.0], dtype=float)
        self.covariance = np.diag([measurement_std ** 2, measurement_std ** 2, 1.0, 1.0])
        self.measurement = np.eye(2, 4)
        self.measurement_noise = np.eye(2) * measurement_std ** 2
        self.acceleration_std = acceleration_std

    def predict(self, dt):
        """Predict the state using the elapsed time between scans."""
        if dt < 0:
            raise ValueError('Negative prediction interval')

        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = dt
        noise = np.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2], [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]])
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + self.acceleration_std ** 2 * noise

    def noise_for(self, measurement_std=None):
        """Return the default or observation-specific measurement covariance."""
        if measurement_std is None:
            return self.measurement_noise
        if not np.isfinite(measurement_std) or measurement_std <= 0:
            raise ValueError('Measurement standard deviation must be positive')
        return np.eye(2) * measurement_std ** 2

    def innovation(self, position, measurement_std=None):
        """Return the measurement residual and its covariance."""
        residual = np.asarray(position) - self.measurement @ self.state
        noise = self.noise_for(measurement_std)
        covariance = self.measurement @ self.covariance @ self.measurement.T + noise
        return residual, covariance

    def mahalanobis_squared(self, position, measurement_std=None):
        """Return the squared normalized innovation distance."""
        residual, covariance = self.innovation(position, measurement_std)
        return float(residual @ np.linalg.solve(covariance, residual))

    def update(self, position, measurement_std=None):
        """Correct the predicted state using a matched detection."""
        residual, covariance = self.innovation(position, measurement_std)
        gain = np.linalg.solve(covariance, self.measurement @ self.covariance).T
        self.state += gain @ residual

        # joseph form preserves numerical stability
        correction = np.eye(4) - gain @ self.measurement
        self.covariance = correction @ self.covariance @ correction.T + gain @ self.noise_for(measurement_std) @ gain.T
        self.covariance = (self.covariance + self.covariance.T) / 2
