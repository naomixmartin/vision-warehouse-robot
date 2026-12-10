import argparse

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from PIL import Image

from experiments.perception.camera_tracking_test import load_rgb_manifest, read_frame


COLORS = [(40, 220, 255), (70, 240, 80), (255, 150, 40), (240, 80, 230), (220, 220, 60), (70, 130, 255)]


def select_frames(manifest, fps, speed):
    """Sample recorded motion frames using their original simulation timestamps."""
    motion = manifest[manifest.phase == 'motion'].reset_index(drop=True)
    if motion.empty:
        raise ValueError('No motion RGB frames to visualize')

    timestamps = motion.timestamp.to_numpy()
    targets = np.arange(timestamps[0], timestamps[-1] + 1e-9, speed / fps)
    indices = np.unique(np.append(np.searchsorted(timestamps, targets).clip(0, len(motion) - 1), len(motion) - 1))
    return motion.iloc[indices]


def dashed_line(image, start, end, color, thickness):
    """Draw a dashed segment for a predicted, unmatched track."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    length = np.linalg.norm(end - start)
    if length == 0:
        return

    direction = (end - start) / length
    for offset in np.arange(0, length, 9):
        a = tuple(np.rint(start + direction * offset).astype(int))
        b = tuple(np.rint(start + direction * min(offset + 5, length)).astype(int))
        cv2.line(image, a, b, color, thickness, cv2.LINE_AA)


def draw_track(image, track):
    """Overlay one estimated object bounding box and persistent ID."""
    height, width = image.shape[:2]
    color = COLORS[(int(track.track_id) - 1) % len(COLORS)]
    x1, y1 = np.rint([track.x, track.y]).astype(int)
    x2, y2 = np.rint([track.x + track.width, track.y + track.height]).astype(int)
    if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
        return

    x1, x2 = int(np.clip(x1, 0, width - 1)), int(np.clip(x2, 0, width - 1))
    y1, y2 = int(np.clip(y1, 0, height - 1)), int(np.clip(y2, 0, height - 1))
    if track.matched:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    else:
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            dashed_line(image, a, b, color, 1)

    label = f'ID {int(track.track_id)}' if track.matched else f'ID {int(track.track_id)} pred'
    scale = max(0.38, width / 1100)
    (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    text_y = max(text_height + 4, y1 - 4)
    text_x = max(0, min(x1, width - text_width - 4))
    cv2.rectangle(image, (text_x, text_y - text_height - 3), (text_x + text_width + 3, text_y + baseline), (20, 20, 20), -1)
    cv2.putText(image, label, (text_x + 1, text_y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render_frame(directory, row, tracks, motion_start, raw=False):
    """Render a first-person camera frame with optional estimated tracking overlays."""
    image = read_frame(directory, row)
    if not raw:
        for track in tracks.itertuples(index=False):
            draw_track(image, track)

        label = f'Classical RGB tracking | {row.timestamp - motion_start:.1f}s'
        scale = max(0.32, image.shape[1] / 1200)
        cv2.rectangle(image, (0, image.shape[0] - 20), (image.shape[1], image.shape[0]), (20, 20, 20), -1)
        cv2.putText(image, label, (5, image.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)

    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def frame_durations(timestamps, speed, fps):
    """Convert acquisition times into GIF frame durations."""
    gaps = np.diff(timestamps) * 1000 / speed
    final_gap = float(np.median(gaps)) if len(gaps) else 1000 / fps
    return np.maximum(20, 10 * np.rint(np.append(gaps, final_gap) / 10)).astype(int).tolist()


def export_gif(directory, selected, tracks, destination, fps, speed, max_width, raw=False):
    """Export first-person imagery at a chosen simulation playback speed."""
    groups = {frame: group for frame, group in tracks.groupby('frame')} if not raw else {}
    empty = tracks.iloc[:0]
    start = float(selected.timestamp.iloc[0])
    frames = []

    for row in selected.itertuples(index=False):
        image = render_frame(directory, row, groups.get(row.frame, empty), start, raw)
        if image.width > max_width:
            image = image.resize((max_width, round(image.height * max_width / image.width)), Image.Resampling.LANCZOS)
        frames.append(image)

    durations = frame_durations(selected.timestamp.to_numpy(), speed, fps)
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=durations, loop=0, disposal=2, optimize=False)
    print(f'Saved {destination} ({len(frames)} frames)')


def visualize(directory, fps, speed, max_width, raw_only):
    """Generate raw and tracking GIFs directly from the recorded camera images."""
    directory = Path(directory)
    output = directory / 'camera_tracking'
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_rgb_manifest(directory)
    selected = select_frames(manifest, fps, speed)
    export_gif(directory, selected, pd.DataFrame(), output / 'camera_raw.gif', fps, speed, max_width, raw=True)

    if not raw_only:
        tracks = pd.read_csv(output / 'tracks.csv')
        tracks['matched'] = tracks['matched'].astype(str).str.lower().isin(['true', '1'])
        export_gif(directory, selected, tracks, output / 'camera_tracking.gif', fps, speed, max_width)


def main():
    """Parse export options and create the GIFs."""
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--fps', type=float, default=12.0)
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--max-width', type=int, default=640)
    parser.add_argument('--raw-only', action='store_true')
    args = parser.parse_args()
    if args.fps <= 0 or args.speed <= 0 or args.max_width < 32:
        parser.error('Invalid GIF parameters')
    visualize(args.directory, args.fps, args.speed, args.max_width, args.raw_only)


if __name__ == '__main__':
    main()
