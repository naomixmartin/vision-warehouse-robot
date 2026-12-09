import json
import math
import re
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape


class LinearTrajectory:
    """Generate a repeating constant-speed trajectory."""

    def __init__(self, start, end, speed):
        self.start, self.end, self.speed = tuple(start), tuple(end), float(speed)
        self.distance = math.dist(self.start, self.end)
        if self.speed <= 0 or self.distance == 0:
            raise ValueError('Positive speed and distinct endpoints required')
        self.duration = self.distance / self.speed
        self.period = 2 * self.duration

    def position(self, elapsed):
        phase = max(0.0, elapsed) % self.period
        alpha = min(phase, self.period - phase) / self.duration
        return tuple(a + alpha * (b - a) for a, b in zip(self.start, self.end))


def load_scenario(path):
    """Load and validate an experiment configuration."""
    config = json.loads(Path(path).read_text())
    for key in ('duration', 'background_duration', 'settle_duration', 'ground_truth_rate'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'Invalid {key}')
    ids = set()
    if not config['objects']:
        raise ValueError('At least one object required')
    for obj in config['objects']:
        name = obj['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in ids:
            raise ValueError(f'Invalid or duplicate object ID: {name}')
        ids.add(name)
        for key, length in [('start', 3), ('end', 3), ('size', 3), ('color', 4)]:
            if len(obj[key]) != length or not all(math.isfinite(v) for v in obj[key]):
                raise ValueError(f'Invalid {name}.{key}')
        if min(obj['size']) <= 0 or not all(0 <= v <= 1 for v in obj['color']):
            raise ValueError(f'Invalid size or color for {name}')
        if not math.isfinite(obj['speed']) or not math.isfinite(obj.get('start_delay', 0)) or not 0 <= obj.get('start_delay', 0) < config['duration']:
            raise ValueError(f'Invalid speed or delay for {name}')
        LinearTrajectory(obj['start'], obj['end'], obj['speed'])
    return config


class ObjectScenario:
    """Manage scripted objects in a Gazebo world."""

    def __init__(self, world='warehouse', timeout=15000):
        self.world, self.timeout = world, timeout

    def _request(self, service, request_type, request):
        command = ['gz', 'service', '-s', f'/world/{self.world}/{service}', '--reqtype', request_type, '--reptype', 'gz.msgs.Boolean', '--timeout', str(self.timeout), '--req', request]
        result = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout / 1000 + 2)
        if result.returncode != 0 or not re.search(r'data:\s*true\b', result.stdout):
            raise RuntimeError(f'{service}: {result.stdout} {result.stderr}')

    def _pose(self, x, y, z, yaw=0.0):
        return f'position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}'

    def spawn_box(self, name, position, size=(0.3, 0.3, 0.5), color=(1, 0, 0, 1), plugin_config=None):
        dimensions = ' '.join(map(str, size))
        rgba = ' '.join(map(str, color))
        plugin = ''
        if plugin_config is not None:
            config_path = escape(str(Path(plugin_config).resolve()))
            plugin = f'<plugin filename="gz-sim-python-system-loader-system" name="gz::sim::systems::PythonSystemLoader"><module_name>robotics.object_trajectory_plugin</module_name><config_path>{config_path}</config_path></plugin>'
        sdf = f'''<sdf version="1.9"><model name="{escape(name)}"><static>true</static><link name="body"><collision name="collision"><geometry><box><size>{dimensions}</size></box></geometry></collision><visual name="visual"><geometry><box><size>{dimensions}</size></box></geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual></link>{plugin}</model></sdf>'''
        self._request('create', 'gz.msgs.EntityFactory', f'sdf: {json.dumps(sdf)}, pose: {{{self._pose(*position)}}}')

    def set_pose(self, name, position, yaw=0.0):
        self._request('set_pose', 'gz.msgs.Pose', f'name: {json.dumps(name)}, {self._pose(*position, yaw)}')

    def remove(self, name):
        self._request('remove', 'gz.msgs.Entity', f'name: {json.dumps(name)}, type: MODEL')


def write_json(path, data):
    """Atomically publish a JSON file."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)
