from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from mcap_ros2.reader import read_ros2_messages


bag = (Path(__file__).resolve().parents[1] / "data/rosbag/stationary_rgbd_01/stationary_rgbd_01_0.mcap")

rgb = None
depth = None
rgb_time = None
depth_time = None


def timestamp(msg):
    """Return the sensor timestamp in seconds."""
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


for message in read_ros2_messages(bag):
    topic = message.channel.topic
    msg = message.ros_msg

    if topic == "/oakd/rgb/preview/image_raw" and rgb is None:
        assert msg.encoding == "rgb8"

        # account for the image's row stride
        rgb = np.frombuffer(msg.data, dtype=np.uint8)
        rgb = rgb.reshape(msg.height, msg.step)
        rgb = rgb[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        rgb_time = timestamp(msg)

    elif topic == "/oakd/rgb/preview/depth" and depth is None:
        assert msg.encoding == "32FC1"

        dtype = np.dtype(">f4" if msg.is_bigendian else "<f4")
        depth = np.frombuffer(msg.data, dtype=dtype)
        depth = depth.reshape(msg.height, msg.step // 4)
        depth = depth[:, :msg.width].copy()
        depth_time = timestamp(msg)

    if rgb is not None and depth is not None:
        break


if rgb is None or depth is None:
    raise RuntimeError("Missing RGB or depth frames in recording.")

valid = np.isfinite(depth) & (depth > 0)
values = depth[valid]

print(f"RGB shape: {rgb.shape}")
print(f"Depth shape: {depth.shape}")
print(f"Frame timestamp difference: {abs(rgb_time - depth_time):.4f} s")
print(f"Valid depth pixels: {100 * valid.mean():.1f}%")

if values.size:
    print(f"Depth range: {values.min():.2f} to {values.max():.2f} m")

depth_display = np.ma.masked_where(~valid, depth)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(rgb)
axes[0].set_title("RGB image")

im = axes[1].imshow(depth_display, cmap="turbo", vmin=0, vmax=10)
axes[1].set_title("Gazebo depth measurements")
fig.colorbar(im, ax=axes[1], label="Meters")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("rgb_depth_comparison.png", dpi=150)
plt.show()
