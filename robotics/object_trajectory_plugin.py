import csv
import json

from datetime import timedelta
from pathlib import Path

from gz.math7 import Pose3d
from gz.sim8 import Actor, Model, Link

from robotics.object_scenario import LinearTrajectory, write_json


class ObjectTrajectoryPlugin:
    """Execute synchronized object motion and record simulator poses."""

    def __init__(self):
        self.start = None
        self.spawn_time = None
        self.last_poll = -1.0
        self.last_sample = None
        self.pending = None
        self.finished = False
        self.count = 0
        self.parked = False
        self.last_cleanup_poll = -1.0

    def configure(self, entity, sdf, ecm, event_mgr):
        """Load object configuration and initialize the simulator entity."""
        path = Path(sdf.get_string('config_path'))
        self.config = json.loads(path.read_text())
        self.directory = path.parent
        self.obj = self.config['object']
        self.kind = self.obj.get('kind', 'box')
        self.trajectory = LinearTrajectory(self.obj['start'], self.obj['end'], self.obj['speed'])
        self.interval = 1 / self.config['ground_truth_rate']

        if self.kind == 'actor':
            self.actor = Actor(entity)
            self.actor.set_animation_name(ecm, 'walk')
        else:
            self.model = Model(entity)
            self.link = Link(self.model.link_by_name(ecm, 'body'))
            self.link.enable_velocity_checks(ecm, True)

        self.open_recordings()
        print(f'Trajectory configured: {self.obj["id"]} ({self.kind})', flush=True)

    def open_recordings(self):
        """Create buffered command and pose recordings."""
        self.commands_file = open(self.directory / 'commands.csv', 'w', newline='')
        self.truth_file = open(self.directory / 'ground_truth.csv', 'w', newline='')
        self.commands = csv.writer(self.commands_file)
        self.truth = csv.writer(self.truth_file)
        self.commands.writerow(['timestamp', 'object_id', 'x', 'y', 'z'])
        self.truth.writerow(['timestamp', 'object_id', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])

    def check_start(self, now):
        """Read the common experiment start signal."""
        if self.start is not None or now - self.last_poll < 0.02:
            return

        self.last_poll = now
        signal = self.directory.parent / 'start.json'
        if signal.exists():
            self.start = json.loads(signal.read_text())['motion_start']

    def apply_pose(self, ecm, position, elapsed):
        """Move the model or control the actor's trajectory and skeleton."""
        if self.kind == 'actor':
            # actor trajectory pose is relative to its fixed spawn origin
            offset = tuple(value - origin for value, origin in zip(position, self.trajectory.start))
            yaw = self.trajectory.heading(elapsed) + self.obj.get('yaw_offset', 0.0)
            self.actor.set_trajectory_pose(ecm, Pose3d(*offset, 0.0, 0.0, yaw))
            animation_time = elapsed * self.obj.get('animation_speed', 1.0)
            self.actor.set_animation_time(ecm, timedelta(seconds=animation_time))
        else:
            yaw = self.obj.get('yaw', 0.0)
            self.model.set_world_pose_cmd(ecm, Pose3d(*position, 0.0, 0.0, yaw))

    def park_actor(self, now, ecm):
        """Move a completed or cancelled actor below the sensing environment."""
        if self.kind != 'actor' or self.parked:
            return self.parked

        if not self.finished:
            self.commands_file.close()
            self.truth_file.close()
            self.finished = True

        self.actor.set_trajectory_pose(ecm, Pose3d(0.0, 0.0, -30.0, 0.0, 0.0, 0.0))
        self.parked = True
        write_json(self.directory / 'parked.json', {'timestamp': now})
        return True

    def pre_update(self, info, ecm):
        """Execute motion before the simulator update."""
        if info.paused or self.parked:
            return

        now = info.sim_time.total_seconds()
        if self.kind == 'actor' and now - self.last_cleanup_poll >= 0.1:
            self.last_cleanup_poll = now
            if (self.directory.parent / 'cleanup.json').exists():
                self.park_actor(now, ecm)
                return

        if self.finished:
            return

        if self.spawn_time is None:
            self.spawn_time = now

        self.check_start(now)
        elapsed = 0.0 if self.start is None else max(0.0, min(now - self.start, self.config['duration']) - self.obj.get('start_delay', 0.0))
        position = self.trajectory.position(elapsed)
        self.apply_pose(ecm, position, elapsed)

        final = self.start is not None and now >= self.start + self.config['duration']
        if self.last_sample is None or now - self.last_sample >= self.interval - 1e-9 or final:
            self.pending = (now, position, final)

    def read_pose(self, ecm):
        """Retrieve the actual simulator world pose of the entity."""
        if self.kind == 'actor':
            return self.actor.world_pose(ecm)
        return self.link.world_pose(ecm)

    def post_update(self, info, ecm):
        """Record simulator state after each sampled update."""
        if info.paused or self.pending is None or self.finished:
            return

        now, position, final = self.pending
        self.pending = None
        pose = self.read_pose(ecm)
        if pose is None:
            # actor world poses are populated by the rendering system
            return

        p, q = pose.pos(), pose.rot()
        self.commands.writerow([now, self.obj['id'], *position])
        self.truth.writerow([info.sim_time.total_seconds(), self.obj['id'], p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()])
        self.last_sample = now
        self.count += 1

        if self.count == 1:
            write_json(self.directory / 'ready.json', {'spawn_time': self.spawn_time})

        if final:
            self.finish(now)
        elif self.count % 50 == 0:
            self.commands_file.flush()
            self.truth_file.flush()

    def finish(self, now):
        """Flush recordings and signal successful trajectory completion."""
        self.commands_file.close()
        self.truth_file.close()
        self.finished = True
        write_json(self.directory / 'done.json', {'motion_start': self.start, 'motion_end': now, 'samples': self.count})
        print(f'Trajectory complete: {self.obj["id"]}, samples={self.count}', flush=True)


def get_system():
    """Return the Gazebo Python system."""
    return ObjectTrajectoryPlugin()
