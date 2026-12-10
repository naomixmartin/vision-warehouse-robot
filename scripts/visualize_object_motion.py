import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def load_data(directory):
    """Load experiment metadata, sensor measurements, and ground truth."""
    metadata = json.loads((directory / 'metadata.json').read_text())
    with np.load(directory / 'lidar_scans.npz') as scans:
        scans = {key: scans[key] for key in scans.files}

    truth = pd.read_csv(directory / 'object_ground_truth.csv')
    commands = pd.read_csv(directory / 'object_commands.csv')
    robot = pd.read_csv(directory / 'robot_pose.csv').sort_values('timestamp').drop_duplicates('timestamp')

    if robot.empty or truth.empty or not metadata['completed']:
        raise ValueError('Complete experiment with robot and object ground truth required')

    groups = {}
    for obj in metadata['scenario']['objects']:
        object_id = obj['id']
        groups[object_id] = truth[truth.object_id == object_id].sort_values('timestamp').drop_duplicates('timestamp')

    return metadata, scans, commands, robot, groups


def interpolate_robot_pose(robot, timestamps):
    """Interpolate robot ground truth at LiDAR scan timestamps."""
    qx, qy, qz, qw = (robot[key].to_numpy() for key in ('qx', 'qy', 'qz', 'qw'))
    yaw = np.unwrap(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))

    return np.column_stack([np.interp(timestamps, robot.timestamp, values) for values in (robot.x, robot.y, yaw)])


def valid_ranges(scans):
    """Identify finite LiDAR measurements within the sensor range limits."""
    ranges = scans['ranges']
    return np.isfinite(ranges) & (ranges >= scans['range_min']) & (ranges <= scans['range_max'])


def scan_to_world(ranges, angles, translation, robot_pose):
    """Transform valid LiDAR measurements into world coordinates."""
    robot_x, robot_y, heading = robot_pose
    x = ranges * np.cos(angles) + translation[0]
    y = ranges * np.sin(angles) + translation[1]
    cosine, sine = np.cos(heading), np.sin(heading)

    return np.column_stack((robot_x + cosine * x - sine * y, robot_y + sine * x + cosine * y))


def transform_scans(scans, metadata, robot_poses, valid):
    """Transform all recorded LiDAR scans into the world frame."""
    ranges = scans['ranges']
    angles = float(scans['angle_min']) + np.arange(ranges.shape[1]) * float(scans['angle_increment']) + metadata['lidar_yaw']
    translation = np.asarray(metadata['lidar_translation'][:2])

    return [scan_to_world(scan[mask], angles[mask], translation, pose) for scan, mask, pose in zip(ranges, valid, robot_poses)]


def compute_background(scans, robot_poses, valid):
    """Estimate reference beam ranges when the robot remains stationary."""
    displacement = np.linalg.norm(robot_poses[:, :2] - robot_poses[0, :2], axis=1)
    heading_change = np.abs(robot_poses[:, 2] - robot_poses[0, 2])
    stationary = np.max(displacement) < 0.02 and np.max(heading_change) < 0.02
    background_mask = scans['phases'] == 'background'

    if not stationary or not np.any(background_mask):
        return None

    background_ranges = np.where(valid[background_mask], scans['ranges'][background_mask], np.inf)
    return np.median(background_ranges, axis=0)


def extract_foreground(ranges, valid, background, threshold=0.1):
    """Identify valid returns closer than the static reference ranges."""
    return (background[valid] - ranges[valid]) > threshold


def plot_trajectories(directory, phases, world_points, robot_poses, groups):
    """Plot static LiDAR returns and actual object trajectories."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for index in np.flatnonzero(phases == 'background')[::10]:
        points = world_points[index]
        ax.scatter(points[:, 0], points[:, 1], s=1, c='gray', alpha=0.15)

    for object_id, truth in groups.items():
        if truth.empty:
            continue

        ax.plot(truth.x, truth.y, label=object_id)
        ax.scatter(truth.x.iloc[0], truth.y.iloc[0], s=30)

    ax.plot(robot_poses[:, 0], robot_poses[:, 1], label='robot ground truth')
    ax.set_aspect('equal')
    ax.legend()
    ax.set_xlabel('World x (m)')
    ax.set_ylabel('World y (m)')
    ax.set_title('Actual object trajectories (evaluation frame)')

    fig.tight_layout()
    fig.savefig(directory / 'lidar_trajectory.png', dpi=150)
    plt.close(fig)


def plot_motion_summary(directory, commands, groups, motion_start):
    """Compare commanded and actual object positions along both axes."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for object_id, truth in groups.items():
        object_commands = commands[commands.object_id == object_id]

        for ax, field in zip(axes, 'xy'):
            line, = ax.plot(object_commands.timestamp - motion_start, object_commands[field], label=f'{object_id} command')
            ax.plot(truth.timestamp - motion_start, truth[field], '--', color=line.get_color(), label=f'{object_id} actual')

    for ax, field in zip(axes, 'xy'):
        ax.set_ylabel(f'World {field} (m)')
        ax.legend()
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel('Elapsed simulation time (s)')
    fig.tight_layout()
    fig.savefig(directory / 'motion_summary.png', dpi=150)
    plt.close(fig)


def create_object_trace(obj, truth, timestamp):
    """Create an axis-aligned ground truth box for a replay frame."""
    object_id = obj['id']
    if truth.empty or timestamp < truth.timestamp.iloc[0] or timestamp > truth.timestamp.iloc[-1] + 0.5:
        return go.Scatter(x=[], y=[], mode='lines', name=object_id)

    center_x, center_y = (np.interp(timestamp, truth.timestamp, truth[key]) for key in 'xy')
    half_width, half_height = np.asarray(obj['size'][:2]) / 2
    x = [center_x - half_width, center_x + half_width, center_x + half_width, center_x - half_width, center_x - half_width]
    y = [center_y - half_height, center_y - half_height, center_y + half_height, center_y + half_height, center_y - half_height]

    return go.Scatter(x=x, y=y, mode='lines', name=object_id)


def create_frame_traces(points, robot_pose, timestamp, objects, groups, foreground=None):
    """Construct LiDAR, robot, and object traces for one replay frame."""
    traces = [go.Scattergl(x=points[:, 0], y=points[:, 1], mode='markers', marker=dict(size=3, color='gray'), name='LiDAR')]

    if foreground is not None:
        foreground_points = points[foreground]
        traces.append(go.Scattergl(x=foreground_points[:, 0], y=foreground_points[:, 1], mode='markers', marker=dict(size=5, color='blue'), name='Foreground'))

    traces.append(go.Scatter(x=[robot_pose[0]], y=[robot_pose[1]], mode='markers', marker=dict(size=10, color='black'), name='Robot ground truth'))

    for obj in objects:
        traces.append(create_object_trace(obj, groups[obj['id']], timestamp))

    return traces


def create_replay_controls(indices, timestamps, motion_start):
    """Create playback buttons and a simulation-time slider."""
    play = dict(label='Play', method='animate', args=[None, dict(frame=dict(duration=50, redraw=True), fromcurrent=True)])
    pause = dict(label='Pause', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0))])
    steps = []

    for index in indices:
        args = [[str(index)], dict(mode='immediate', frame=dict(duration=0, redraw=True))]
        steps.append(dict(label=f'{timestamps[index] - motion_start:.2f}', method='animate', args=args))

    return [dict(type='buttons', buttons=[play, pause])], [dict(steps=steps)]


def create_replay(directory, metadata, scans, world_points, robot_poses, groups, valid, background):
    """Generate an interactive HTML replay of the experiment."""
    timestamps = scans['timestamps']
    objects = metadata['scenario']['objects']
    motion_start = metadata['motion_start']

    # cap replay size without changing the recorded data
    indices = np.unique(np.linspace(0, len(timestamps) - 1, min(len(timestamps), 600), dtype=int))
    frames = []

    for index in indices:
        foreground = None
        if background is not None:
            foreground = extract_foreground(scans['ranges'][index], valid[index], background)

        traces = create_frame_traces(world_points[index], robot_poses[index], timestamps[index], objects, groups, foreground)
        frames.append(go.Frame(data=traces, name=str(index)))

    replay = go.Figure(data=frames[0].data, frames=frames)
    all_points = np.concatenate([world_points[index] for index in indices], axis=0)
    if not len(all_points):
        raise ValueError('No valid LiDAR points available for replay')

    x_min, y_min = all_points.min(axis=0) - 0.5
    x_max, y_max = all_points.max(axis=0) + 0.5
    buttons, sliders = create_replay_controls(indices, timestamps, motion_start)

    replay.update_layout(
        title='LiDAR and object ground truth (world frame; evaluation only)',
        xaxis=dict(range=[float(x_min), float(x_max)], title='World x (m)'),
        yaxis=dict(range=[float(y_min), float(y_max)], scaleanchor='x', title='World y (m)'),
        updatemenus=buttons,
        sliders=sliders
    )

    replay.write_html(directory / 'lidar_replay.html', include_plotlyjs=True)


def visualize(directory):
    """Generate all visualizations for an object motion experiment."""
    directory = Path(directory)
    metadata, scans, commands, robot, groups = load_data(directory)

    robot_poses = interpolate_robot_pose(robot, scans['timestamps'])
    valid = valid_ranges(scans)
    world_points = transform_scans(scans, metadata, robot_poses, valid)
    background = compute_background(scans, robot_poses, valid)

    plot_trajectories(directory, scans['phases'], world_points, robot_poses, groups)
    plot_motion_summary(directory, commands, groups, metadata['motion_start'])
    create_replay(directory, metadata, scans, world_points, robot_poses, groups, valid, background)

    print(f'Visualizations saved to {directory}')


def main():
    """Parse command-line arguments and visualize the experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    args = parser.parse_args()

    visualize(args.directory)


if __name__ == '__main__':
    main()
