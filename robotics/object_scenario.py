import json
import math
import re
import subprocess

from pathlib import Path
from xml.sax.saxutils import escape


class LinearTrajectory:
    """Generate a repeating constant-speed trajectory."""

    def __init__(self, start, end, speed):
        self.start = tuple(start)
        self.end = tuple(end)
        self.speed = float(speed)
        self.distance = math.dist(self.start, self.end)

        if self.speed <= 0 or self.distance == 0:
            raise ValueError('Positive speed and distinct endpoints required')

        self.duration = self.distance / self.speed
        self.period = 2 * self.duration

    def position(self, elapsed):
        """Calculate the object position at a given elapsed time."""
        phase = max(0.0, elapsed) % self.period
        alpha = min(phase, self.period - phase) / self.duration

        return tuple(start + alpha * (end - start) for start, end in zip(self.start, self.end))


def validate_scenario_parameters(config):
    """Validate the experiment timing and recording parameters."""
    fields = ('duration', 'background_duration', 'settle_duration', 'ground_truth_rate')

    for key in fields:
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'Invalid {key}')

    if not config['objects']:
        raise ValueError('At least one object required')


def validate_object_geometry(obj):
    """Validate object dimensions, appearance, and trajectory endpoints."""
    object_id = obj['id']
    fields = [('start', 3), ('end', 3), ('size', 3), ('color', 4)]

    for key, length in fields:
        values = obj[key]

        if len(values) != length or not all(math.isfinite(value) for value in values):
            raise ValueError(f'Invalid {object_id}.{key}')

    if min(obj['size']) <= 0:
        raise ValueError(f'Invalid size for {object_id}')

    if not all(0 <= value <= 1 for value in obj['color']):
        raise ValueError(f'Invalid color for {object_id}')


def validate_object_trajectory(obj, duration):
    """Validate an object's speed, start delay, and trajectory."""
    object_id = obj['id']
    speed = obj['speed']
    start_delay = obj.get('start_delay', 0)

    if not math.isfinite(speed):
        raise ValueError(f'Invalid speed for {object_id}')

    if not math.isfinite(start_delay) or not 0 <= start_delay < duration:
        raise ValueError(f'Invalid start delay for {object_id}')

    LinearTrajectory(obj['start'], obj['end'], speed)


def validate_objects(config):
    """Validate object identities, geometry, and trajectories."""
    object_ids = set()

    for obj in config['objects']:
        object_id = obj['id']

        if not re.fullmatch(r'[A-Za-z0-9_-]+', object_id) or object_id in object_ids:
            raise ValueError(f'Invalid or duplicate object ID: {object_id}')

        object_ids.add(object_id)

        validate_object_geometry(obj)
        validate_object_trajectory(obj, config['duration'])


def load_scenario(path):
    """Load and validate an experiment configuration."""
    config = json.loads(Path(path).read_text())

    validate_scenario_parameters(config)
    validate_objects(config)

    return config


class ObjectScenario:
    """Manage scripted objects in a Gazebo world."""

    def __init__(self, world='warehouse', timeout=15000):
        self.world = world
        self.timeout = timeout

    def _request(self, service, request_type, request):
        """Execute a Gazebo service request."""
        command = [
            'gz', 'service',
            '-s', f'/world/{self.world}/{service}',
            '--reqtype', request_type,
            '--reptype', 'gz.msgs.Boolean',
            '--timeout', str(self.timeout),
            '--req', request
        ]

        result = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout / 1000 + 2)

        if result.returncode != 0 or not re.search(r'data:\s*true\b', result.stdout):
            raise RuntimeError(f'{service}: {result.stdout} {result.stderr}')

    def _pose(self, x, y, z, yaw=0.0):
        """Construct a Gazebo pose message."""
        qz = math.sin(yaw / 2)
        qw = math.cos(yaw / 2)

        return f'position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{z: {qz}, w: {qw}}}'

    def _create_plugin(self, plugin_config):
        """Construct the SDF configuration for the trajectory plugin."""
        if plugin_config is None:
            return ''

        config_path = escape(str(Path(plugin_config).resolve()))

        return f"""
        <plugin filename="gz-sim-python-system-loader-system" name="gz::sim::systems::PythonSystemLoader">
            <module_name>robotics.object_trajectory_plugin</module_name>
            <config_path>{config_path}</config_path>
        </plugin>
        """

    def _create_box_sdf(self, name, size, color, plugin_config):
        """Construct the SDF model for a configurable box."""
        dimensions = ' '.join(map(str, size))
        rgba = ' '.join(map(str, color))
        plugin = self._create_plugin(plugin_config)

        return f"""
        <sdf version="1.9">
            <model name="{escape(name)}">
                <static>true</static>

                <link name="body">
                    <collision name="collision">
                        <geometry>
                            <box>
                                <size>{dimensions}</size>
                            </box>
                        </geometry>
                    </collision>

                    <visual name="visual">
                        <geometry>
                            <box>
                                <size>{dimensions}</size>
                            </box>
                        </geometry>

                        <material>
                            <ambient>{rgba}</ambient>
                            <diffuse>{rgba}</diffuse>
                        </material>
                    </visual>
                </link>

                {plugin}
            </model>
        </sdf>
        """

    def spawn_box(self, name, position, size=(0.3, 0.3, 0.5), color=(1, 0, 0, 1), plugin_config=None):
        """Spawn a box with optional simulator-side trajectory control."""
        sdf = self._create_box_sdf(name, size, color, plugin_config)
        pose = self._pose(*position)
        request = f'sdf: {json.dumps(sdf)}, pose: {{{pose}}}'

        self._request('create', 'gz.msgs.EntityFactory', request)

    def set_pose(self, name, position, yaw=0.0):
        """Reposition an existing object in the world."""
        pose = self._pose(*position, yaw)
        request = f'name: {json.dumps(name)}, {pose}'

        self._request('set_pose', 'gz.msgs.Pose', request)

    def remove(self, name):
        """Remove an existing object from the world."""
        request = f'name: {json.dumps(name)}, type: MODEL'

        self._request('remove', 'gz.msgs.Entity', request)


def write_json(path, data):
    """Atomically publish a JSON file."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')

    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)