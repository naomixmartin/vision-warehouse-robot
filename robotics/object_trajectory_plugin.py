import csv
import json

from pathlib import Path

from gz.math7 import Pose3d
from gz.sim8 import Model

from robotics.object_scenario import LinearTrajectory


class ObjectTrajectoryPlugin:
    """Execute and record scripted object trajectories inside Gazebo."""

    def __init__(self):
        self.model = None
        self.trajectory = None
        self.output_dir = None

        self.spawn_time = None
        self.motion_start = None
        self.motion_end = None

        self.duration = None
        self.settle_duration = None

        self.record_interval = 0.02
        self.last_record_time = None
        self.command_count = 0
        self.finished = False

    def configure(self, entity, sdf, ecm, event_mgr):
        """Initialize the model and read its trajectory configuration."""
        self.model = Model(entity)

        start = tuple(sdf.get_double(f"start_{axis}") for axis in "xyz")
        end = tuple(sdf.get_double(f"end_{axis}") for axis in "xyz")

        self.trajectory = LinearTrajectory(start, end, sdf.get_double("speed"))
        self.duration = sdf.get_double("duration")
        self.settle_duration = sdf.get_double("settle_duration")
        self.output_dir = Path(sdf.get_string("output_dir"))

        self.output_dir.mkdir(parents=True, exist_ok=True)

        with open(self.output_dir / "object_commands.csv", "w", newline="") as file:
            csv.writer(file).writerow(["request_time", "response_time", "x", "y", "z"])

        print(f"Trajectory plugin configured for {self.model.name(ecm)}", flush=True)

    def write_status(self):
        """Publish experiment timing through an atomic status file."""
        status = {
            "spawn_time": self.spawn_time,
            "motion_start": self.motion_start,
            "motion_end": self.motion_end,
            "command_count": self.command_count,
            "completed": self.finished
        }

        temporary = self.output_dir / "trajectory_status.tmp"
        destination = self.output_dir / "trajectory_status.json"

        temporary.write_text(json.dumps(status))
        temporary.replace(destination)

    def record_position(self, now, position):
        """Record a timestamped simulator-side pose command."""
        with open(self.output_dir / "object_commands.csv", "a", newline="") as file:
            csv.writer(file).writerow([now, now, *position])

        self.last_record_time = now
        self.command_count += 1

    def pre_update(self, info, ecm):
        """Update the object trajectory using simulation time."""
        if info.paused or self.finished:
            return

        now = info.sim_time.total_seconds()

        if self.spawn_time is None:
            self.spawn_time = now
            self.motion_start = now + self.settle_duration

            self.record_position(now, self.trajectory.start)
            self.write_status()

        elapsed = now - self.motion_start

        if elapsed < 0:
            return

        complete = elapsed >= self.duration
        position = self.trajectory.position(min(elapsed, self.duration))

        self.model.set_world_pose_cmd(ecm, Pose3d(*position, 0.0, 0.0, 0.0))

        if complete or now - self.last_record_time >= self.record_interval:
            self.record_position(now, position)

        if complete:
            self.motion_end = now
            self.finished = True
            self.write_status()

            print(f"Object trajectory complete | recorded commands={self.command_count}", flush=True)


def get_system():
    """Return the trajectory system to Gazebo's Python loader."""
    return ObjectTrajectoryPlugin()