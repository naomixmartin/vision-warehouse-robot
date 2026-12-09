import json
import math
import re
import subprocess


class ObjectScenario:
    """Manage scripted objects in a Gazebo world."""

    def __init__(self, world="warehouse", timeout=5000):
        self.world = world
        self.timeout = timeout

    def _request(self, service, request_type, request):
        """Execute a Gazebo service request and verify its response."""
        command = [
            "gz", "service",
            "-s", f"/world/{self.world}/{service}",
            "--reqtype", request_type,
            "--reptype", "gz.msgs.Boolean",
            "--timeout", str(self.timeout),
            "--req", request
        ]

        result = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout / 1000 + 2)

        if result.returncode != 0 or not re.search(r"data:\s*true\b", result.stdout):
            raise RuntimeError(f"Gazebo service {service} failed: {result.stdout} {result.stderr}")

        return True

    @staticmethod
    def _pose(x, y, z, yaw=0.0):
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
                        <geometry>
                            <box><size>{dimensions}</size></box>
                        </geometry>
                    </collision>
                    <visual name="visual">
                        <geometry>
                            <box><size>{dimensions}</size></box>
                        </geometry>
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

        return self._request("set_pose", "gz.msgs.Pose", request)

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

        if phase <= self.duration:
            alpha = phase / self.duration
        else:
            alpha = (self.period - phase) / self.duration

        return tuple(a + alpha * (b - a) for a, b in zip(self.start, self.end))