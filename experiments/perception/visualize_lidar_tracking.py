import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from matplotlib.colors import ListedColormap
from robotics.static_map import StaticOccupancyMap


COLORS = ['#2563eb', '#dc2626', '#16a34a', '#9333ea', '#d97706', '#0891b2', '#be185d']


def load_data(directory, map_path, profile="lidar_tracking"):
    """Load tracking output and its corresponding reference map."""
    output = Path(directory) / profile
    with np.load(output / 'observations.npz') as archive:
        observations = {key: archive[key] for key in archive.files}
    tracks = pd.read_csv(output / 'tracks.csv')
    detections = pd.read_csv(output / 'detections.csv')
    settings = json.loads((output / 'tracking_settings.json').read_text())
    occupancy_map = StaticOccupancyMap(map_path or settings['map_path'])
    return output, observations, tracks, detections, occupancy_map


def frame_points(observations, frame):
    """Extract points and classifications for one recorded scan."""
    start, end = observations['offsets'][frame:frame + 2]
    return observations['points'][start:end], observations['classes'][start:end]


def get_limits(observations, tracks):
    """Choose fixed plot limits that contain foreground returns and tracks."""
    points = observations['points'][observations['classes'] == 1]
    robot = observations['robot_poses'][observations['valid'], :2]
    parts = [robot, points]
    if not tracks.empty:
        parts.append(tracks[['x', 'y']].to_numpy())
    points = np.concatenate(parts)
    lower, upper = points.min(axis=0) - 0.8, points.max(axis=0) + 0.8
    return lower, upper


def map_points(occupancy_map, lower, upper, stride=2):
    """Return a sparse set of occupied map cell centers for display."""
    rows, cols = np.nonzero(occupancy_map.occupied[::stride, ::stride])
    points = occupancy_map.grid_to_world(rows * stride, cols * stride)
    inside = np.all((points >= lower) & (points <= upper), axis=1)
    return points[inside]


def plot_map_alignment(output, observations, occupancy_map):
    """Overlay an empty-scene scan on the reference occupancy grid."""
    frames = np.flatnonzero(observations['valid'] & (observations['phases'] == 'background'))
    if not len(frames):
        print('No background scans available for map overlay')
        return

    frame = frames[len(frames) // 2]
    points, classes = frame_points(observations, frame)
    robot = observations['robot_poses'][frame]
    lower = np.minimum(points.min(axis=0), robot[:2]) - 0.5 if len(points) else robot[:2] - 3
    upper = np.maximum(points.max(axis=0), robot[:2]) + 0.5 if len(points) else robot[:2] + 3
    occupied = map_points(occupancy_map, lower, upper)

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.scatter(occupied[:, 0], occupied[:, 1], s=2, c='lightgray', label='Map obstacles')
    for value, label, color in [(0, 'Matched static', '#16a34a'), (1, 'Unexpected in free space', '#dc2626'), (-1, 'Unknown / outside', '#d97706')]:
        subset = points[classes == value]
        ax.scatter(subset[:, 0], subset[:, 1], s=8, color=color, label=label)

    ax.scatter(*robot[:2], c='black', marker='^', s=80, label='Estimated robot pose')
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_aspect('equal')
    ax.set_xlabel('Map x (m)')
    ax.set_ylabel('Map y (m)')
    ax.set_title('Reference map alignment — empty-scene LiDAR')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'map_alignment.png', dpi=150)
    plt.close(fig)


def plot_tracks(output, observations, tracks, occupancy_map, lower, upper):
    """Plot estimated trajectories and all foreground returns."""
    occupied = map_points(occupancy_map, lower, upper)
    foreground = observations['points'][observations['classes'] == 1]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(occupied[:, 0], occupied[:, 1], s=3, c='lightgray', label='Map obstacles')
    ax.scatter(foreground[::5, 0], foreground[::5, 1], s=3, c='gray', alpha=0.18, label='Foreground returns')
    for track_id, group in tracks.groupby('track_id'):
        color = COLORS[(int(track_id) - 1) % len(COLORS)]
        ax.plot(group.x, group.y, color=color, label=f'ID {track_id}')
        ax.scatter(group.x.iloc[0], group.y.iloc[0], color=color, marker='o', s=20)

    robot = observations['robot_poses'][observations['valid']]
    ax.plot(robot[:, 0], robot[:, 1], 'k-', label='Estimated robot path')
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_aspect('equal')
    ax.set_xlabel('Map x (m)')
    ax.set_ylabel('Map y (m)')
    ax.set_title('LiDAR multi-object tracks — estimated states only')
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'tracking_trajectories.png', dpi=150)
    plt.close(fig)


def create_frame_traces(observations, frame, detections, tracks):
    """Create fixed-order traces for one interactive tracking frame."""
    points, classes = frame_points(observations, frame)
    robot = observations['robot_poses'][frame]
    traces = []
    for value, name, color in [(0, 'Static returns', 'gray'), (1, 'Foreground', '#2563eb'), (-1, 'Unknown', '#d97706')]:
        subset = points[classes == value]
        traces.append(go.Scattergl(x=subset[:, 0], y=subset[:, 1], mode='markers', marker=dict(size=4, color=color), name=name))

    traces.append(go.Scatter(x=[robot[0]], y=[robot[1]], mode='markers', marker=dict(size=12, color='black', symbol='triangle-up'), name='Robot'))
    traces.append(go.Scatter(x=detections.x, y=detections.y, mode='markers', marker=dict(size=11, color='orange', symbol='x'), name='Detections'))
    for matched, name, symbol in [(True, 'Updated tracks', 'circle'), (False, 'Predicted tracks', 'circle-open')]:
        group = tracks[tracks.matched == matched]
        labels = [f'ID {int(row.track_id)} ({np.hypot(row.vx, row.vy):.2f} m/s)' for row in group.itertuples()]
        colors = [COLORS[(int(track_id) - 1) % len(COLORS)] for track_id in group.track_id]
        traces.append(go.Scatter(x=group.x, y=group.y, mode='markers+text', text=labels, textposition='top center', marker=dict(size=12, color=colors, symbol=symbol), name=name))

    return traces


def create_replay(output, observations, tracks, detections, occupancy_map, lower, upper):
    """Create an interactive HTML replay without using ground truth inputs."""
    valid_frames = np.flatnonzero(observations['valid'])
    indices = valid_frames[np.unique(np.linspace(0, len(valid_frames) - 1, min(len(valid_frames), 600), dtype=int))]
    detections_by_frame = dict(tuple(detections.groupby('frame')))
    tracks_by_frame = dict(tuple(tracks.groupby('frame')))
    empty_detections = detections.iloc[:0]
    empty_tracks = tracks.iloc[:0]
    occupied = map_points(occupancy_map, lower, upper)
    background = go.Scattergl(x=occupied[:, 0], y=occupied[:, 1], mode='markers', marker=dict(size=3, color='lightgray'), name='Map obstacles')

    frames = []
    for frame in indices:
        traces = create_frame_traces(observations, frame, detections_by_frame.get(frame, empty_detections), tracks_by_frame.get(frame, empty_tracks))
        frames.append(go.Frame(data=traces, traces=list(range(1, 8)), name=str(frame)))

    timestamps = observations['timestamps']
    interval = max(1, int(1000 * np.median(np.diff(timestamps[indices])))) if len(indices) > 1 else 50
    buttons = [
        dict(label='Play', method='animate', args=[None, dict(frame=dict(duration=interval, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
        dict(label='Pause', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
    ]
    steps = [dict(label=f'{timestamps[frame] - timestamps[indices[0]]:.2f}', method='animate', args=[[str(frame)], dict(mode='immediate', frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for frame in indices]
    replay = go.Figure(data=[background, *frames[0].data], frames=frames)
    replay.update_layout(
        title='LiDAR multi-object tracking (map frame)',
        xaxis=dict(range=[float(lower[0]), float(upper[0])], title='Map x (m)'),
        yaxis=dict(range=[float(lower[1]), float(upper[1])], title='Map y (m)', scaleanchor='x'),
        updatemenus=[dict(type='buttons', buttons=buttons)],
        sliders=[dict(steps=steps, currentvalue=dict(prefix='Elapsed time (s): '))]
    )
    replay.write_html(output / 'tracking_replay.html', include_plotlyjs=True)


def visualize(directory, map_path=None, profile="lidar_tracking"):
    """Generate alignment, trajectory, and replay visualizations."""
    output, observations, tracks, detections, occupancy_map = load_data(directory, map_path, profile)
    lower, upper = get_limits(observations, tracks)
    plot_map_alignment(output, observations, occupancy_map)
    plot_tracks(output, observations, tracks, occupancy_map, lower, upper)
    create_replay(output, observations, tracks, detections, occupancy_map, lower, upper)
    print(f'Visualizations saved to {output}')


def main():
    """Parse visualization arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--map', default=None)
    parser.add_argument('--profile', default='lidar_tracking')
    args = parser.parse_args()
    visualize(args.directory, args.map, args.profile)


if __name__ == '__main__':
    main()
