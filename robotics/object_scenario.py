import json
import math
import re
import subprocess
import time


class ObjectScenario:
    """Manage scripted objects in a Gazebo world."""

    def __init__(self, world="warehouse", timeout=15000, max_attempts=3):
        self.world = world
        self.timeout = timeout
        self.max_attempts = max_attempts

    def _request(self, service, request_type, request, retry=False):
        """Execute a Gazebo service request with optional retries."""
        command = ["gz", "service", "-s", f"/world/{self.world}/{service}", "--reqtype", request_type, "--reptype", "gz.msgs.Boolean", "--timeout", str(self.timeout), "--req", request]

        attempts = self.max_attempts if retry else 1
        error = ""

        for attempt in range(attempts):
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout / 1000 + 2)

                if result.returncode == 0 and re.search(r"data:\s*true\b", result.stdout):
                    return True

                error = f"{result.stdout} {result.stderr}".strip()

            except subprocess.TimeoutExpired:
                error = "Subprocess timed out"

            # retry transient timeout failures only
            if "timed out" not in error.lower() and "timeout" not in error.lower():
                break

            if attempt + 1 < attempts:
                print(f"Gazebo {service} timed out; retrying ({attempt + 2}/{attempts})", flush=True)
                time.sleep(0.5)

        raise RuntimeError(f"Gazebo service {service} failed: {error}")


    def _pose(self, x, y, z, yaw=0.0):
        """Construct a Gazebo pose message."""
        qz = math.sin(yaw / 2)
        qw = math.cos(yaw / 2)
        return f"position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{z: {qz}, w: {qw}}}"

    def spawn_box(self, name, position, size=(0.3, 0.3, 0.5), color=(1.0, 0.0, 0.0, 1.0)):
        """Spawn a static box that can be repositioned programmatically."""
        dimensions = " ".join(map(str, size))
        rgba = " ".join(map(str, color))

        sdf = f"""
        <sdf version="1.9">
            <model name="{name}">
                <static>true</static>
                <link name="body">
                    <collision name="collision">
                        <geometry><box><size>{dimensions}</size></box></geometry>
                    </collision>
                    <visual name="visual">
                        <geometry><box><size>{dimensions}</size></box></geometry>
                        <material>
                            <ambient>{rgba}</ambient>
                            <diffuse>{rgba}</diffuse>
                        </material>
                    </visual>
                </link>
            </model>
        </sdf>
        """

        pose = self._pose(*position)
        request = f"sdf: {json.dumps(sdf)}, pose: {{{pose}}}"

        return self._request("create", "gz.msgs.EntityFactory", request)

    def set_pose(self, name, position, yaw=0.0):
        """Reposition an existing object."""
        pose = self._pose(*position, yaw)
        request = f"name: {json.dumps(name)}, {pose}"
        return self._request("set_pose", "gz.msgs.Pose", request, retry=True)

    def remove(self, name):
        """Remove an existing model from Gazebo."""
        request = f"name: {json.dumps(name)}, type: MODEL"
        return self._request("remove", "gz.msgs.Entity", request)


class LinearTrajectory:
    """Generate constant-speed motion between two positions."""

    def __init__(self, start, end, speed):
        self.start = tuple(start)
        self.end = tuple(end)
        self.speed = speed
        self.distance = math.dist(self.start, self.end)

        if speed <= 0 or self.distance == 0:
            raise ValueError("Trajectory requires positive speed and distinct endpoints.")

        self.duration = self.distance / self.speed
        self.period = 2 * self.duration

    def position(self, elapsed):
        """Return the position along a repeating back-and-forth trajectory."""
        phase = max(0.0, elapsed) % self.period
        alpha = phase / self.duration if phase <= self.duration else (self.period - phase) / self.duration

        return tuple(a + alpha * (b - a) for a, b in zip(self.start, self.end))