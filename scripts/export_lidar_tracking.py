import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter, writers
from matplotlib.patches import Circle
from scripts.visualize_lidar_tracking import load_data, frame_points, map_points, COLORS


class TrackingAnimation:
    """Render recorded LiDAR observations and estimated tracks."""

    def __init__(self, observations, tracks, occupancy_map, motion_start):
        self.observations = observations
        self.motion_start = motion_start
        self.tracks = dict(tuple(tracks.groupby('frame')))
        self.history = dict(tuple(tracks.groupby('track_id')))
        self.empty_tracks = tracks.iloc[:0]
        self.fig, self.ax = plt.subplots(figsize=(8, 5.6), dpi=110)
        self.fig.subplots_adjust(left=0.10, right=0.97, bottom=0.13, top=0.85)

        robot = observations['robot_poses'][observations['valid'], :2]
        positions = np.concatenate([robot, tracks[['x', 'y']].to_numpy()])
        lower, upper = positions.min(axis=0) - 0.65, positions.max(axis=0) + 0.65
        occupied = map_points(occupancy_map, lower, upper)
        self.ax.scatter(occupied[:, 0], occupied[:, 1], s=3, c='#cbd5e1', label='Static map')
        self.ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), xlabel='Map x (m)', ylabel='Map y (m)', aspect='equal')
        self.ax.grid(alpha=0.15)
        self.fig.suptitle('LiDAR multi-object tracking', fontsize=18, fontweight='bold')
        self.ax.set_title('Estimated states only | solid: observed · dashed: predicted', fontsize=10)
        self.static = self.ax.scatter([], [], s=7, c='#94a3b8', alpha=0.6, label='Static returns')
        self.foreground = self.ax.scatter([], [], s=12, c='#2563eb', label='Foreground returns')
        self.robot = self.ax.scatter([], [], s=65, c='#111827', marker='^', label='Robot')
        self.ax.legend(loc='upper left', fontsize=8)
        self.clock = self.fig.text(0.96, 0.035, '', ha='right', fontsize=10)
        self.artists = []

    def draw_track(self, row, timestamp):
        """Draw an estimated center, velocity and recent track history."""
        color = COLORS[(int(row.track_id) - 1) % len(COLORS)]
        circle = Circle((row.x, row.y), 0.23, fill=False, color=color, linewidth=2, linestyle='-' if row.matched else '--')
        self.ax.add_patch(circle)
        label = self.ax.annotate(f'ID {int(row.track_id)} | {np.hypot(row.vx, row.vy):.2f} m/s', (row.x, row.y), xytext=(0, 20), textcoords='offset points', ha='center', color=color, fontsize=8, fontweight='bold')
        arrow = self.ax.annotate('', (row.x + row.vx, row.y + row.vy), (row.x, row.y), arrowprops={'arrowstyle': '->', 'color': color, 'lw': 1.8})
        history = self.history[row.track_id]
        recent = history[history.timestamp.between(timestamp - 2.0, timestamp)]
        line, = self.ax.plot(recent.x, recent.y, color=color, alpha=0.65, linewidth=1.5)
        self.artists.extend([circle, label, arrow, line])

    def update(self, frame):
        """Render a single recorded scan and its associated track states."""
        for artist in self.artists:
            artist.remove()
        self.artists.clear()
        points, classes = frame_points(self.observations, frame)
        self.static.set_offsets(points[classes == 0])
        self.foreground.set_offsets(points[classes == 1])
        self.robot.set_offsets(self.observations['robot_poses'][frame, :2].reshape(1, 2))
        timestamp = self.observations['timestamps'][frame]
        for row in self.tracks.get(frame, self.empty_tracks).itertuples():
            self.draw_track(row, timestamp)
        self.clock.set_text(f'Simulation time: {timestamp - self.motion_start:.2f} s')


def export(directory, map_path, fps, speed, mp4):
    """Export a time-resampled GIF and optionally an MP4."""
    directory = Path(directory)
    output, observations, tracks, _, occupancy_map = load_data(directory, map_path)
    metadata = json.loads((directory / 'metadata.json').read_text())
    if tracks.empty:
        raise ValueError('No tracks available to animate')
    start, end = metadata['motion_start'], metadata['motion_end']
    timestamps = observations['timestamps']
    valid = np.flatnonzero(observations['valid'] & (timestamps >= start) & (timestamps <= end))
    if not len(valid):
        raise ValueError('No valid motion scans')
    targets = np.arange(timestamps[valid[0]], timestamps[valid[-1]] + 1e-9, speed / fps)
    indices = np.searchsorted(timestamps[valid], targets, side='right') - 1
    frames = valid[np.clip(indices, 0, len(valid) - 1)]
    renderer = TrackingAnimation(observations, tracks, occupancy_map, start)
    animation = FuncAnimation(renderer.fig, renderer.update, frames=frames, interval=1000 / fps, repeat=True, cache_frame_data=False)
    gif = output / 'lidar_tracking.gif'
    animation.save(gif, writer=PillowWriter(fps=fps), dpi=100)
    print(f'Saved {gif}')
    if mp4:
        if not writers.is_available('ffmpeg'):
            raise RuntimeError('Install ffmpeg to export MP4')
        video = output / 'lidar_tracking.mp4'
        animation.save(video, writer=FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p']), dpi=100)
        print(f'Saved {video}')
    plt.close(renderer.fig)


def main():
    """Parse export options."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--map', default=None)
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--speed', type=float, default=2.0)
    parser.add_argument('--mp4', action='store_true')
    args = parser.parse_args()
    if args.fps <= 0 or args.speed <= 0:
        parser.error('fps and speed must be positive')
    export(args.directory, args.map, args.fps, args.speed, args.mp4)


if __name__ == '__main__':
    main()
