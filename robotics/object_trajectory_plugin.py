from gz.math7 import Pose3d
from gz.sim8 import Model

from robotics.object_scenario import LinearTrajectory


class ObjectTrajectoryPlugin:
    """Execute scripted object trajectories inside Gazebo."""

    def __init__(self):
        self.model = None
        self.start_time = None
        self.settle_duration = 1.0
        self.duration = 20.0
        self.finished = False
        self.trajectory = LinearTrajectory(start=(1.5, 0.0, 0.25), end=(3.0, 0.0, 0.25), speed=0.3)

    def configure(self, entity, sdf, ecm, event_mgr):
        """Initialize the controller for the attached model."""
        self.model = Model(entity)
        print(f"Object trajectory plugin configured for {self.model.name(ecm)}", flush=True)

    def pre_update(self, info, ecm):
        """Update the object pose using Gazebo simulation time."""
        if info.paused or self.finished:
            return

        now = info.sim_time.total_seconds()

        if self.start_time is None:
            self.start_time = now

        elapsed = now - self.start_time - self.settle_duration

        if elapsed < 0:
            return

        if elapsed >= self.duration:
            position = self.trajectory.start
            self.finished = True
            print("Object trajectory complete.", flush=True)
        else:
            position = self.trajectory.position(elapsed)

        self.model.set_world_pose_cmd(ecm, Pose3d(*position, 0.0, 0.0, 0.0))


def get_system():
    """Return the trajectory system to Gazebo's Python loader."""
    return ObjectTrajectoryPlugin()