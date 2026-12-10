import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET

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
        """Calculate position along the back-and-forth trajectory."""
        phase = max(0.0, elapsed) % self.period
        alpha = min(phase, self.period - phase) / self.duration
        return tuple(start + alpha * (end - start) for start, end in zip(self.start, self.end))

    def heading(self, elapsed):
        """Calculate the direction of travel in the horizontal plane."""
        heading = math.atan2(self.end[1] - self.start[1], self.end[0] - self.start[0])
        return heading if max(0.0, elapsed) % self.period < self.duration else heading + math.pi


def write_json(path, data):
    """Atomically publish a JSON file."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def validate_scenario_parameters(config):
    """Validate experiment timing and recording parameters."""
    for key in ('duration', 'background_duration', 'settle_duration', 'ground_truth_rate'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'Invalid {key}')

    if not config['objects']:
        raise ValueError('At least one object required')

    camera = config.get('camera', {})
    if camera.get('enabled', False):
        for key in ('rgb_rate', 'depth_rate'):
            if not math.isfinite(camera[key]) or camera[key] <= 0:
                raise ValueError(f'Invalid camera {key}')


def validate_objects(config):
    """Validate object identities, geometry, and trajectories."""
    object_ids = set()

    for obj in config['objects']:
        object_id = obj['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', object_id) or object_id in object_ids:
            raise ValueError(f'Invalid or duplicate object ID: {object_id}')

        object_ids.add(object_id)
        kind = obj.get('kind', 'box')
        if kind not in ('box', 'actor', 'forklift'):
            raise ValueError(f'Unsupported object kind: {kind}')

        for key, length in (('start', 3), ('end', 3), ('size', 3), ('color', 4)):
            values = obj[key]
            if len(values) != length or not all(math.isfinite(value) for value in values):
                raise ValueError(f'Invalid {object_id}.{key}')

        if min(obj['size']) <= 0 or not all(0 <= value <= 1 for value in obj['color']):
            raise ValueError(f'Invalid size or color for {object_id}')

        delay = obj.get('start_delay', 0)
        if not math.isfinite(obj['speed']) or not math.isfinite(delay) or not 0 <= delay < config['duration']:
            raise ValueError(f'Invalid speed or delay for {object_id}')

        if kind == 'actor' and (obj.get('animation_speed', 1) <= 0 or not math.isfinite(obj.get('animation_speed', 1))):
            raise ValueError(f'Invalid animation speed for {object_id}')

        if kind == 'actor' and 'sweater_color' in obj:
            color = obj['sweater_color']
            if len(color) != 4 or not all(math.isfinite(value) and 0 <= value <= 1 for value in color):
                raise ValueError(f'Invalid sweater color for {object_id}')

        LinearTrajectory(obj['start'], obj['end'], obj['speed'])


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
        self.root = Path(__file__).resolve().parents[1]

    def _request(self, service, request_type, request):
        """Execute a Gazebo service request."""
        command = ['gz', 'service', '-s', f'/world/{self.world}/{service}', '--reqtype', request_type,
                   '--reptype', 'gz.msgs.Boolean', '--timeout', str(self.timeout), '--req', request]
        result = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout / 1000 + 2)

        if result.returncode != 0 or not re.search(r'data:\s*true\b', result.stdout):
            raise RuntimeError(f'{service}: {result.stdout} {result.stderr}')

    def _pose(self, x, y, z, yaw=0.0):
        """Construct a Gazebo pose message."""
        qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
        return f'position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{z: {qz}, w: {qw}}}'

    def _create_plugin(self, plugin_config):
        """Construct the trajectory plugin configuration."""
        if plugin_config is None:
            return ''

        config_path = escape(str(Path(plugin_config).resolve()))
        return f'''
        <plugin filename="gz-sim-python-system-loader-system" name="gz::sim::systems::PythonSystemLoader">
            <module_name>robotics.object_trajectory_plugin</module_name>
            <config_path>{config_path}</config_path>
        </plugin>'''

    def _create(self, sdf, position, yaw=0.0):
        """Submit a complete model or actor to Gazebo."""
        pose = self._pose(*position, yaw)
        self._request('create', 'gz.msgs.EntityFactory', f'sdf: {json.dumps(sdf)}, pose: {{{pose}}}')

    def spawn_box(self, name, position, size=(0.3, 0.3, 0.5), color=(1, 0, 0, 1), plugin_config=None):
        """Spawn a box with optional trajectory control."""
        dimensions = ' '.join(map(str, size))
        rgba = ' '.join(map(str, color))
        plugin = self._create_plugin(plugin_config)
        sdf = f'''
        <sdf version="1.9">
            <model name="{escape(name)}">
                <static>true</static>
                <link name="body">
                    <collision name="collision">
                        <geometry><box><size>{dimensions}</size></box></geometry>
                    </collision>
                    <visual name="visual">
                        <geometry><box><size>{dimensions}</size></box></geometry>
                        <material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>
                    </visual>
                </link>
                {plugin}
            </model>
        </sdf>'''
        self._create(sdf, position)

    def actor_mesh(self, obj):
        """Generate an optional recolored skin without modifying the original actor."""
        mesh = self.root / 'assets/pedestrians/walk.dae'
        if not mesh.is_file():
            raise FileNotFoundError(mesh)

        color = obj.get('sweater_color')
        if color is None:
            return mesh

        text = mesh.read_text()
        suffix = '_'.join(str(round(float(value) * 100000000)) for value in color)
        rgba = ' '.join(format(float(value), '.8g') for value in color)

        # locate the original sweater material
        effect = re.search(r'<effect\b[^>]*\bid=["\']sweater-green-effect["\'][^>]*>.*?</effect>', text, re.DOTALL)
        if effect is None:
            raise ValueError('Pedestrian mesh has no sweater-green-effect material')

        # update ambient and diffuse colors
        updated = effect.group()
        for property_name in ('ambient', 'diffuse'):
            pattern = re.compile(rf'(<{property_name}\b[^>]*>\s*<color\b[^>]*>)[^<]+(</color>\s*</{property_name}>)',
                                 re.DOTALL)
            updated, count = pattern.subn(lambda match: match.group(1) + rgba + match.group(2), updated)
            if count != 1:
                raise ValueError(f'Expected one sweater {property_name} color')

        text = text[:effect.start()] + updated + text[effect.end():]

        # give each variant unique material identifiers
        text = text.replace('sweater-green-effect', f'sweater-{suffix}-effect')
        text = text.replace('sweater-green-material', f'sweater-{suffix}-material')

        ET.fromstring(text)

        variant = mesh.with_name(f'walk_sweater_{suffix}.dae')
        temporary = variant.with_suffix('.tmp')
        temporary.write_text(text)
        temporary.replace(variant)
        return variant

    def spawn_actor(self, name, obj, plugin_config):
        """Spawn an animated pedestrian with an externally controlled trajectory."""
        mesh = self.actor_mesh(obj)
        uri = escape(str(mesh.resolve()))
        plugin = self._create_plugin(plugin_config)
        scale = obj.get('scale', 1.0)
        sdf = f'''
        <sdf version="1.9">
            <actor name="{escape(name)}">
                <skin><filename>{uri}</filename><scale>{scale}</scale></skin>
                <animation name="walk">
                    <filename>{uri}</filename><scale>{scale}</scale><interpolate_x>false</interpolate_x>
                </animation>
                <script><loop>true</loop><auto_start>false</auto_start></script>
                {plugin}
            </actor>
        </sdf>'''
        self._create(sdf, obj['start'])

    def spawn_forklift(self, name, obj, plugin_config):
        """Reuse the supplied forklift SDF and resolve its local mesh URI."""
        path = self.root / 'assets/forklift/model.sdf'
        tree = ET.parse(path)
        model = tree.getroot().find('model')
        model.set('name', name)

        for uri in model.findall('.//mesh/uri'):
            mesh = (path.parent / uri.text).resolve()
            if not mesh.is_file():
                raise FileNotFoundError(mesh)
            uri.text = mesh.as_uri()

        # retain the supplied collision geometry and visual mesh
        model.find('link').set('name', 'body')
        model.append(ET.fromstring(self._create_plugin(plugin_config)))
        self._create(ET.tostring(tree.getroot(), encoding='unicode'), obj['start'], obj.get('yaw', 0.0))

    def spawn_object(self, name, obj, plugin_config):
        """Dispatch creation according to the configured object type."""
        kind = obj.get('kind', 'box')
        if kind == 'actor':
            self.spawn_actor(name, obj, plugin_config)
        elif kind == 'forklift':
            self.spawn_forklift(name, obj, plugin_config)
        else:
            self.spawn_box(name, obj['start'], obj['size'], obj['color'], plugin_config)

    def set_pose(self, name, position, yaw=0.0):
        """Reposition an existing model."""
        self._request('set_pose', 'gz.msgs.Pose', f'name: {json.dumps(name)}, {self._pose(*position, yaw)}')

    def remove(self, name):
        """Remove a model from the simulation."""
        self._request('remove', 'gz.msgs.Entity', f'name: {json.dumps(name)}, type: MODEL')
