"""Launch and evaluate autonomous navigation with the existing Nav2 AMCL node."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


class Runner:
    def __init__(self, logs, timeout):
        self.logs = logs
        self.timeout = timeout
        self.processes = []
        self.env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=str(Path.cwd()) + os.pathsep + os.environ.get('PYTHONPATH', ''))

    def start(self, name, command):
        """Start a managed process group and save its output."""
        with (self.logs / f'{name}.log').open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=self.env)
        self.processes.append((name, process))
        return process

    def check(self):
        for name, process in self.processes:
            if process.poll() is not None:
                raise RuntimeError(f'{name} exited with status {process.returncode}; inspect {self.logs / (name + ".log")}')

    def query(self, command, timeout=30):
        """Run a bounded ROS CLI request and return its output."""
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=self.env)
            return result.returncode, result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            return 124, 'Command timed out'

    def wait(self, description, command, pattern):
        print(f'Waiting for {description}...', flush=True)
        deadline = time.monotonic() + self.timeout
        output = ''
        while time.monotonic() < deadline:
            self.check()
            code, output = self.query(command, min(30, max(1, deadline-time.monotonic())))
            if code == 0 and re.search(pattern, output, re.MULTILINE):
                print(f'{description} ready.', flush=True)
                return output
            time.sleep(2)
        raise RuntimeError(f'{description} not ready: {output}')

    def require(self, command, timeout=120, pattern=None):
        code, output = self.query(command, timeout)
        print(output, end='', flush=True)
        if code or (pattern and not re.search(pattern, output)):
            raise RuntimeError(f'Command failed: {command}')

    def foreground(self, name, command, timeout=None):
        """Run a child with visible output and monitor startup processes."""
        process = subprocess.Popen(command, start_new_session=True, env=self.env)
        deadline = time.monotonic() + timeout if timeout else None
        try:
            while process.poll() is None:
                self.check()
                if deadline and time.monotonic() > deadline:
                    raise RuntimeError(f'{name} timed out')
                time.sleep(0.25)
            if process.returncode:
                raise RuntimeError(f'{name} exited with status {process.returncode}')
        finally:
            self.stop(process, 30)

    @staticmethod
    def stop(process, grace=10):
        # signal the whole group, including children of ros2 launch
        for sig, duration in ((signal.SIGINT, grace), (signal.SIGTERM, 3), (signal.SIGKILL, 1)):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                process.poll()
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                continue
            break
        process.wait(timeout=3)

    def close(self):
        for _, process in reversed(self.processes):
            try:
                self.stop(process)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f'Cleanup warning: {exc}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing-gazebo', action='store_true', help='Reuse a fresh simulation at the original spawn pose')
    parser.add_argument('--goal', nargs=2, type=float, default=[1.0, 0.0])
    parser.add_argument('--speed', type=float, default=0.15)
    parser.add_argument('--timeout', type=float, default=120.0, help='Navigation timeout in simulation seconds')
    parser.add_argument('--startup-timeout', type=float, default=300.0, help='Readiness timeout per step in wall seconds')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--perception', action='store_true', help='Track pedestrians and render the combined camera/map GIF')
    parser.add_argument('--scenario', type=Path, help='Optional pedestrian scenario JSON')
    args = parser.parse_args()
    if args.perception and args.plan_only:
        parser.error('Perception requires robot motion')
    if args.scenario and not args.perception:
        parser.error('--scenario requires --perception')
    if not 0 < args.speed <= 0.3 or args.timeout <= 0 or args.startup_timeout <= 0:
        parser.error('Invalid speed or timeout')
    if os.environ.get('ROS_DISTRO') != 'jazzy':
        parser.error('First run: source /opt/ros/jazzy/setup.bash')
    os.chdir(Path(__file__).resolve().parents[2])
    logs = Path('results/navigation') / f'startup_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    logs.mkdir(parents=True)
    runner = Runner(logs, args.startup_timeout)
    scene = None
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        code, nodes = runner.query(['ros2', 'node', 'list'])
        if code:
            raise RuntimeError(f'Unable to list ROS nodes: {nodes}')
        if re.search(r'^/(amcl|map_server)$', nodes, re.MULTILINE):
            raise RuntimeError('Stop existing AMCL and map server nodes first.')
        if not args.existing_gazebo:
            if re.search(r'^/(motion_control|clock_bridge|diffdrive_controller)$', nodes, re.MULTILINE):
                raise RuntimeError('Gazebo appears to be running. Stop it or use --existing-gazebo.')
            runner.start('gazebo', ['ros2', 'launch', './launch/headless_warehouse.launch.py'])
        runner.wait('LiDAR', ['ros2', 'topic', 'echo', '/scan', '--once', '--field', 'header'], r'frame_id:')
        runner.wait('odometry', ['ros2', 'topic', 'echo', '/odom', '--once', '--field', 'header'], r'frame_id: odom')
        # runner.wait('disabled simulated cliff reflex', ['ros2', 'param', 'get', '/motion_control', 'reflexes.REFLEX_CLIFF'], r'Boolean value is: False')
        runner.start('map_server', ['ros2', 'run', 'nav2_map_server', 'map_server', '--ros-args', '-p', 'use_sim_time:=true', '-p', f'yaml_filename:={Path("maps/warehouse.yaml").resolve()}'])
        params = {'use_sim_time': 'true', 'base_frame_id': 'base_link', 'odom_frame_id': 'odom', 'global_frame_id': 'map', 'scan_topic': '/scan', 'set_initial_pose': 'true', 'initial_pose.x': '0.0', 'initial_pose.y': '0.0', 'initial_pose.yaw': '0.0', 'min_particles': '500', 'max_particles': '2000', 'update_min_d': '0.05', 'update_min_a': '0.05'}
        command = ['ros2', 'run', 'nav2_amcl', 'amcl', '--ros-args']
        for key, value in params.items():
            command.extend(['-p', f'{key}:={value}'])
        runner.start('amcl', command)
        for node in ('map_server', 'amcl'):
            runner.wait(f'{node} lifecycle', ['ros2', 'lifecycle', 'get', f'/{node}'], r'^unconfigured')
            for transition, state in (('configure', 'inactive'), ('activate', 'active')):
                runner.require(['ros2', 'lifecycle', 'set', f'/{node}', transition], pattern='Transitioning successful')
                runner.wait(f'{node} {state}', ['ros2', 'lifecycle', 'get', f'/{node}'], f'^{state}')
        covariance = [0.0] * 36
        covariance[0] = covariance[7] = 0.04
        covariance[35] = 0.01
        pose = {'header': {'frame_id': 'map'}, 'pose': {'pose': {'position': {'x': 0.0, 'y': 0.0}, 'orientation': {'w': 1.0}}, 'covariance': covariance}}
        runner.require(['ros2', 'topic', 'pub', '--once', '/initialpose', 'geometry_msgs/msg/PoseWithCovarianceStamped', json.dumps(pose)], timeout=90)
        runner.wait('AMCL pose', ['ros2', 'topic', 'echo', '/amcl_pose', '--once', '--field', 'header'], r'frame_id: map')
        dock = runner.wait('dock status', ['ros2', 'topic', 'echo', '/dock_status', '--once'], r'is_docked: (true|false)')
        if 'is_docked: true' in dock and not args.plan_only:
            runner.foreground('undocking', [sys.executable, '-m', 'scripts.ros_undock'], timeout=args.startup_timeout)
            runner.wait('undocked robot', ['ros2', 'topic', 'echo', '/dock_status', '--once'], r'is_docked: false')
        if args.perception:
            from experiments.navigation.moving_perception_demo import DemoScene
            from robotics.static_map import StaticOccupancyMap
            scene = DemoScene(logs / 'objects', StaticOccupancyMap('maps/warehouse.yaml'), args.goal, args.timeout+5.0, args.scenario)
            scene.spawn(args.startup_timeout)
        command = [sys.executable, '-m', 'experiments.navigation.ros_amcl_navigation', '--goal', *map(str, args.goal), '--speed', str(args.speed), '--timeout', str(args.timeout)]
        if args.plan_only:
            command.append('--plan-only')
        if args.perception:
            command.extend(['--perception', '--scene-dir', str(scene.directory)])
        print('Starting navigation experiment...', flush=True)
        runner.foreground('navigation', command)
        return 0
    except KeyboardInterrupt:
        print('Interrupted.', flush=True)
        return 130
    except (RuntimeError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        if scene is not None:
            scene.close()
        runner.close()
        print(f'Startup logs: {logs}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
