import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def load_experiment(directory):
    """Load recorded LiDAR data, object commands, and metadata."""
    scans = np.load(directory / "lidar_scans.npz")
    commands = pd.read_csv(directory / "object_commands.csv")

    with open(directory / "metadata.json") as file:
        metadata = json.load(file)

    return scans, commands, metadata


def scan_to_points(ranges, angles, metadata, range_min, range_max):
    """Convert a LiDAR scan into robot-frame Cartesian points."""
    valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)

    x = ranges[valid] * np.cos(angles[valid])
    y = ranges[valid] * np.sin(angles[valid])

    yaw = metadata["lidar_yaw"]
    tx, ty, _ = metadata["lidar_translation"]

    base_x = np.cos(yaw) * x - np.sin(yaw) * y + tx
    base_y = np.sin(yaw) * x + np.cos(yaw) * y + ty

    return np.column_stack((base_x, base_y))


def foreground_mask(ranges, background, range_min, range_max, threshold=0.10):
    """Identify new returns that are closer than the static background."""
    valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
    changed = np.zeros(len(ranges), dtype=bool)

    changed[valid] = (np.isposinf(background[valid]) | ((background[valid] - ranges[valid]) > threshold))

    return changed


def extract_foreground(ranges, background, angles, metadata, range_min, range_max):
    """Extract foreground points using background subtraction."""
    mask = foreground_mask(ranges, background, range_min, range_max)
    foreground = np.where(mask, ranges, np.inf)

    return scan_to_points(foreground, angles, metadata, range_min, range_max)


def setup_axes(ax, title):
    """Configure a top-down LiDAR visualization."""
    ax.set_title(title)
    ax.set_xlabel("Forward x (m)")
    ax.set_ylabel("Left y (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    ax.scatter(0, 0, marker="^", s=100, c="red", label="Robot", zorder=5)


def plot_motion_summary(directory, scans, commands, metadata, angles):
    """Compare commanded motion against observed LiDAR distance."""
    motion_start = metadata["motion_start"]

    if motion_start is None or commands.empty:
        print("No motion data available for motion summary.")
        return

    ranges = scans["ranges"]
    timestamps = scans["timestamps"] - motion_start
    motion = scans["phases"] == "motion"

    forward = np.abs(angles + np.pi / 2) <= np.deg2rad(3.0)
    measurements = ranges[:, forward]

    valid = (np.isfinite(measurements) & (measurements >= float(scans["range_min"])) & (measurements <= float(scans["range_max"])))

    measurements = np.where(valid, measurements, np.inf)
    closest = np.min(measurements, axis=1)
    closest[~np.isfinite(closest)] = np.nan

    command_times = commands["response_time"].to_numpy() - motion_start
    command_x = commands["x"].to_numpy()

    expected_range = command_x - metadata["box_size"][0] / 2 - metadata["lidar_translation"][0]

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.step(command_times, command_x, where="post", label="Commanded box center", color="tab:blue")
    ax.step(command_times, expected_range, where="post", label="Expected front-surface range", color="tab:orange", linestyle="--")
    ax.scatter(timestamps[motion], closest[motion], s=12, color="tab:green", label="Measured LiDAR range")

    ax.set_title("Scripted object motion")
    ax.set_xlabel("Elapsed simulation time (s)")
    ax.set_ylabel("Distance (m)")
    ax.set_xlim(left=0)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(directory / "motion_summary.png", dpi=180)
    plt.close(fig)


def plot_trajectory(directory, scans, metadata, angles, background):
    """Plot the foreground measurements accumulated throughout motion."""
    ranges = scans["ranges"]
    range_min = float(scans["range_min"])
    range_max = float(scans["range_max"])

    background_points = scan_to_points(background, angles, metadata, range_min, range_max)

    fig, ax = plt.subplots(figsize=(9, 9))
    setup_axes(ax, "Warehouse LiDAR and moving-object trajectory")

    ax.scatter(background_points[:, 0], background_points[:, 1], s=5, color="gray", alpha=0.65, label="Static background")

    all_points = []
    all_times = []

    motion_indices = np.flatnonzero(scans["phases"] == "motion")

    for i in motion_indices:
        points = extract_foreground(ranges[i], background, angles, metadata, range_min, range_max)

        if len(points):
            all_points.append(points)
            elapsed = scans["timestamps"][i] - metadata["motion_start"]
            all_times.extend([elapsed] * len(points))

    if all_points:
        points = np.concatenate(all_points)

        scatter = ax.scatter(points[:, 0], points[:, 1], c=all_times, cmap="viridis", s=14)

        fig.colorbar(scatter, ax=ax, label="Elapsed simulation time (s)")

    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "lidar_trajectory.png", dpi=180)
    plt.close(fig)


def create_replay(directory, scans, metadata, angles, background):
    """Create an interactive browser-based LiDAR replay."""
    ranges = scans["ranges"]
    timestamps = scans["timestamps"]
    phases = scans["phases"]

    range_min = float(scans["range_min"])
    range_max = float(scans["range_max"])

    indices = np.argsort(timestamps)
    frames = []

    start_time = timestamps[indices[0]]
    background_points = scan_to_points(background, angles, metadata, range_min, range_max)

    extent = max(4.0, float(np.max(np.abs(background_points))) + 0.5) if len(background_points) else 12.0

    for i in indices:
        points = scan_to_points(ranges[i], angles, metadata, range_min, range_max)

        foreground = extract_foreground(ranges[i], background, angles, metadata, range_min, range_max)

        elapsed = timestamps[i] - start_time

        frames.append(go.Frame(
            name=str(i),
            traces=[0, 1],
            data=[
                go.Scatter(
                    x=points[:, 0],
                    y=points[:, 1],
                    mode="markers",
                    marker=dict(size=4, color="gray")
                ),
                go.Scatter(
                    x=foreground[:, 0],
                    y=foreground[:, 1],
                    mode="markers",
                    marker=dict(size=8, color="royalblue")
                )
            ],
            layout=go.Layout(
                title_text=f"LiDAR replay | t={elapsed:.2f}s | {phases[i]}"
            )
        ))

    fig = go.Figure(
        data=[
            go.Scatter(
                x=frames[0].data[0].x,
                y=frames[0].data[0].y,
                mode="markers",
                marker=dict(size=4, color="gray"),
                name="LiDAR scan"
            ),
            go.Scatter(
                x=frames[0].data[1].x,
                y=frames[0].data[1].y,
                mode="markers",
                marker=dict(size=8, color="royalblue"),
                name="Foreground"
            ),
            go.Scatter(
                x=[0], y=[0],
                mode="markers",
                marker=dict(size=15, color="red", symbol="triangle-right"),
                name="Robot"
            )
        ],
        frames=frames
    )

    slider_steps = []

    for frame, i in zip(frames, indices):
        slider_steps.append(dict(
            method="animate",
            args=[[frame.name], {
                "mode": "immediate",
                "frame": {"duration": 0, "redraw": True},
                "transition": {"duration": 0}
            }],
            label=f"{timestamps[i] - start_time:.2f}"
        ))

    sorted_times = timestamps[indices]
    intervals = np.diff(sorted_times)
    intervals = intervals[intervals > 0]
    frame_duration = int(1000 * np.median(intervals)) if len(intervals) else 100

    fig.update_layout(
        title="Warehouse LiDAR replay",
        template="plotly_white",
        height=800,
        xaxis=dict(title="Forward x (m)", range=[-extent, extent], autorange=False),
        yaxis=dict(title="Left y (m)", range=[-extent, extent], scaleanchor="x", scaleratio=1, autorange=False),
        updatemenus=[dict(
            type="buttons",
            direction="left",
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[None, {
                        "frame": {"duration": frame_duration, "redraw": True},
                        "transition": {"duration": 0},
                        "fromcurrent": True
                    }]
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None], {
                        "mode": "immediate",
                        "frame": {"duration": 0, "redraw": False},
                        "transition": {"duration": 0}
                    }]
                )
            ]
        )],
        sliders=[dict(active=0, currentvalue={"prefix": "Simulation time: ", "suffix": " s"}, steps=slider_steps)]
    )

    fig.write_html(directory / "lidar_replay.html", include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()

    directory = args.directory
    scans, commands, metadata = load_experiment(directory)

    ranges = scans["ranges"]

    angles = (float(scans["angle_min"]) + np.arange(ranges.shape[1]) * float(scans["angle_increment"]))

    background_mask = scans["phases"] == "background"

    if not np.any(background_mask):
        raise RuntimeError("No background scans were recorded.")

    # use the median background to reduce measurement noise
    background = np.median(ranges[background_mask], axis=0)

    plot_motion_summary(directory, scans, commands, metadata, angles)
    plot_trajectory(directory, scans, metadata, angles, background)
    create_replay(directory, scans, metadata, angles, background)

    print(f"Recorded scans: {len(ranges)}")
    print(f"Background scans: {np.sum(background_mask)}")
    print(f"Motion scans: {np.sum(scans['phases'] == 'motion')}")
    print(f"Visualizations saved to {directory}")


if __name__ == "__main__":
    main()