import csv
import json
from pathlib import Path
from gz.math7 import Pose3d
from gz.sim8 import Model, Link
from robotics.object_scenario import LinearTrajectory, write_json


class ObjectTrajectoryPlugin:
    """Execute synchronized motion and record actual world poses."""

    def __init__(self):
        self.start = None
        self.spawn_time = None
        self.last_poll = -1.0
        self.last_sample = None
        self.pending = None
        self.finished = False
        self.count = 0

    def configure(self, entity, sdf, ecm, event_mgr):
        self.model = Model(entity)
        self.link = Link(self.model.link_by_name(ecm, 'body'))
        self.link.enable_velocity_checks(ecm, True)
        path = Path(sdf.get_string('config_path'))
        self.config = json.loads(path.read_text())
        self.directory = path.parent
        self.obj = self.config['object']
        self.trajectory = LinearTrajectory(self.obj['start'], self.obj['end'], self.obj['speed'])
        self.interval = 1 / self.config['ground_truth_rate']
        self.commands_file = open(self.directory / 'commands.csv', 'w', newline='')
        self.truth_file = open(self.directory / 'ground_truth.csv', 'w', newline='')
        self.commands = csv.writer(self.commands_file)
        self.truth = csv.writer(self.truth_file)
        self.commands.writerow(['timestamp', 'object_id', 'x', 'y', 'z'])
        self.truth.writerow(['timestamp', 'object_id', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
        print(f'Trajectory configured: {self.obj["id"]}', flush=True)

    def pre_update(self, info, ecm):
        if info.paused or self.finished:
            return

        now = info.sim_time.total_seconds()

        if self.spawn_time is None:
            self.spawn_time = now

        if self.start is None and now - self.last_poll >= 0.02:
            self.last_poll = now
            signal = self.directory.parent / 'start.json'
            if signal.exists():
                self.start = json.loads(signal.read_text())['motion_start']

        elapsed = 0.0 if self.start is None else max(0.0, min(now - self.start, self.config['duration']) - self.obj.get('start_delay', 0.0))
        position = self.trajectory.position(elapsed)
        self.model.set_world_pose_cmd(ecm, Pose3d(*position, 0.0, 0.0, 0.0))
        final = self.start is not None and now >= self.start + self.config['duration']

        if self.last_sample is None or now - self.last_sample >= self.interval - 1e-9 or final:
            self.pending = (now, position, final)

    def post_update(self, info, ecm):
        if info.paused or self.pending is None or self.finished:
            return

        now, position, final = self.pending
        self.pending = None
        pose = self.link.world_pose(ecm)

        if pose is None:
            # world pose components may not be available on all model types
            return

        p, q = pose.pos(), pose.rot()
        self.commands.writerow([now, self.obj['id'], *position])
        self.truth.writerow([info.sim_time.total_seconds(), self.obj['id'], p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()])
        self.last_sample = now
        self.count += 1

        if self.count == 1:
            write_json(self.directory / 'ready.json', {'spawn_time': self.spawn_time})

        if final:
            self.commands_file.close()
            self.truth_file.close()
            self.finished = True
            write_json(self.directory / 'done.json', {'motion_start': self.start, 'motion_end': now, 'samples': self.count})
            print(f'Trajectory complete: {self.obj["id"]}, samples={self.count}', flush=True)

        elif self.count % 50 == 0:
            self.commands_file.flush()
            self.truth_file.flush()


def get_system():
    return ObjectTrajectoryPlugin()
