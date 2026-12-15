import argparse
import json
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_erosion


def load_map(path):
    """Load a ROS occupancy map and its spatial metadata."""
    path = Path(path)
    with path.open() as f:
        metadata = yaml.safe_load(f)

    image = np.asarray(Image.open(path.parent / metadata["image"]).convert("L"), dtype=float)
    probability = image / 255.0 if metadata.get("negate", 0) else 1.0 - image / 255.0

    grid = np.full(image.shape, -1, dtype=np.int8)
    grid[probability < metadata["free_thresh"]] = 0
    grid[probability > metadata["occupied_thresh"]] = 1

    return np.flipud(grid), metadata


def load_trajectory(path):
    """Load finite timestamped positions in chronological order."""
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    positions = np.column_stack([data["time"], data["x"], data["y"]])
    positions = positions[np.isfinite(positions).all(axis=1)]

    return positions[np.argsort(positions[:, 0], kind="stable")]


def estimate_alignment(trajectory, ground_truth, max_time_difference=0.05):
    """Fit a rigid SE(2) transform from timestamp-matched robot positions."""
    if not np.isfinite(max_time_difference) or max_time_difference <= 0:
        raise ValueError("Maximum time difference must be positive and finite.")

    slam = load_trajectory(trajectory)
    truth = load_trajectory(ground_truth)

    if len(slam) < 3 or len(truth) < 3:
        raise ValueError("Both trajectories must contain at least three valid poses.")

    # match each slam pose to the closest ground-truth timestamp
    right = np.clip(np.searchsorted(truth[:, 0], slam[:, 0]), 1, len(truth) - 1)
    left = right - 1

    nearest = np.where(np.abs(truth[right, 0] - slam[:, 0]) < np.abs(truth[left, 0] - slam[:, 0]), right, left)

    time_errors = np.abs(truth[nearest, 0] - slam[:, 0])
    valid = (time_errors <= max_time_difference) & (slam[:, 0] >= truth[0, 0]) & (slam[:, 0] <= truth[-1, 0] + max_time_difference)

    source = slam[valid, 1:3]
    target = truth[nearest[valid], 1:3]

    if len(source) < 3 or np.linalg.norm(source - source.mean(axis=0)) < 1e-6 or np.linalg.norm(target - target.mean(axis=0)) < 1e-6:
        raise ValueError("Insufficient timestamp-matched motion to estimate a rigid transform.")

    # center the corresponding positions
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)

    # estimate the optimal rotation using svd
    covariance = (source - source_center).T @ (target - target_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T

    # prevent reflections
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    # estimate translation
    translation = target_center - rotation @ source_center

    # evaluate trajectory alignment
    aligned = source @ rotation.T + translation

    rmse_before = np.sqrt(np.mean(np.sum((source - target)**2, axis=1)))
    rmse_after = np.sqrt(np.mean(np.sum((aligned - target)**2, axis=1)))

    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])

    return {
        "method": "timestamp_matched_svd",
        "trajectory": str(trajectory),
        "ground_truth_trajectory": str(ground_truth),
        "matched_poses": int(len(source)),
        "trajectory_poses": int(len(slam)),
        "max_time_difference_s": float(max_time_difference),
        "mean_time_difference_s": float(time_errors[valid].mean()),
        "yaw_deg": float(np.degrees(yaw)),
        "dx_m": float(translation[0]),
        "dy_m": float(translation[1]),
        "rotation_matrix": rotation.tolist(),
        "rmse_before_m": float(rmse_before),
        "rmse_after_m": float(rmse_after),
    }


def project_map(source, source_meta, target, target_meta, dx=0.0, dy=0.0, yaw=0.0):
    """Project the source occupancy map onto the target grid."""
    rows, cols = np.indices(target.shape)

    # convert target cells to world coordinates
    resolution = target_meta["resolution"]
    tx, ty, theta = target_meta["origin"]

    u = (cols + 0.5) * resolution
    v = (rows + 0.5) * resolution

    x = tx + np.cos(theta) * u - np.sin(theta) * v
    y = ty + np.sin(theta) * u + np.cos(theta) * v

    # undo the rigid alignment
    a = x - dx
    b = y - dy

    x = np.cos(yaw) * a + np.sin(yaw) * b
    y = -np.sin(yaw) * a + np.cos(yaw) * b

    # convert world coordinates to source cells
    sx, sy, theta = source_meta["origin"]

    a = x - sx
    b = y - sy

    source_cols = np.floor((np.cos(theta) * a + np.sin(theta) * b) / source_meta["resolution"]).astype(int)
    source_rows = np.floor((-np.sin(theta) * a + np.cos(theta) * b) / source_meta["resolution"]).astype(int)

    # exclude cells outside the source map
    valid = (source_rows >= 0) & (source_rows < source.shape[0]) & (source_cols >= 0) & (source_cols < source.shape[1])

    projected = np.full(target.shape, -1, dtype=np.int8)
    projected[valid] = source[source_rows[valid], source_cols[valid]]

    return projected


def divide(a, b):
    """Return a ratio or None when its denominator is zero."""
    return float(a / b) if b else None


def evaluate(predicted, truth, resolution):
    """Evaluate map coverage, occupancy classification, and obstacle geometry."""
    valid = truth != -1
    observed = valid & (predicted != -1)

    truth_free = truth == 0
    truth_occupied = truth == 1

    pred_free = valid & (predicted == 0)
    pred_occupied = valid & (predicted == 1)

    # calculate exact obstacle classification counts
    tp = np.count_nonzero(pred_occupied & truth_occupied)
    fp = np.count_nonzero(pred_occupied & truth_free)
    fn = np.count_nonzero(truth_occupied & ~pred_occupied)

    metrics = {
        "ground_truth_free_area_m2": float(truth_free.sum() * resolution**2),
        "mapped_free_area_m2": float(pred_free.sum() * resolution**2),
        "known_space_coverage": divide(observed.sum(), valid.sum()),
        "free_space_coverage": divide((pred_free & truth_free).sum(), truth_free.sum()),
        "free_space_iou": divide((pred_free & truth_free).sum(), (pred_free | truth_free).sum()),
        "occupied_space_iou": divide(tp, tp + fp + fn),
        "observed_accuracy": divide(((predicted == truth) & observed).sum(), observed.sum()),
        "obstacle_precision": divide(tp, tp + fp),
        "obstacle_recall": divide(tp, tp + fn),
        "obstacle_f1": divide(2 * tp, 2 * tp + fp + fn),
        "false_free_area_m2": float((pred_free & truth_occupied).sum() * resolution**2),
    }

    # calculate distance to the nearest occupied cell in each map
    if pred_occupied.any() and truth_occupied.any():
        distance_to_truth = distance_transform_edt(~truth_occupied, sampling=resolution)
        distance_to_pred = distance_transform_edt(~pred_occupied, sampling=resolution)

        pred_distances = distance_to_truth[pred_occupied]
        truth_distances = distance_to_pred[truth_occupied]
    else:
        pred_distances = np.full(pred_occupied.sum(), np.inf)
        truth_distances = np.full(truth_occupied.sum(), np.inf)

    # evaluate obstacle detection at different spatial tolerances
    for tolerance in (0.03, 0.05, 0.10):
        label = f"{round(tolerance * 100)}cm"

        precision = divide(np.count_nonzero(pred_distances <= tolerance + 1e-9), len(pred_distances))
        recall = divide(np.count_nonzero(truth_distances <= tolerance + 1e-9), len(truth_distances))

        f1 = None if precision is None or recall is None else (2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0)

        iou = None if precision is None or recall is None else divide(precision * recall, precision + recall - precision * recall)

        metrics[f"obstacle_precision_at_{label}"] = precision
        metrics[f"obstacle_recall_at_{label}"] = recall
        metrics[f"obstacle_f1_at_{label}"] = f1
        metrics[f"obstacle_iou_equivalent_at_{label}"] = iou


    # extract obstacle boundaries
    pred_boundary = pred_occupied & ~binary_erosion(pred_occupied)
    truth_boundary = truth_occupied & ~binary_erosion(truth_occupied)

    # calculate bidirectional obstacle boundary distances
    if pred_boundary.any() and truth_boundary.any():
        distance_to_truth_boundary = distance_transform_edt(~truth_boundary, sampling=resolution)
        distance_to_pred_boundary = distance_transform_edt(~pred_boundary, sampling=resolution)

        pred_boundary_distances = distance_to_truth_boundary[pred_boundary]
        truth_boundary_distances = distance_to_pred_boundary[truth_boundary]

        distances = np.concatenate([pred_boundary_distances, truth_boundary_distances])

        metrics["pred_to_truth_boundary_mean_m"] = float(pred_boundary_distances.mean())
        metrics["truth_to_pred_boundary_mean_m"] = float(truth_boundary_distances.mean())
        metrics["boundary_mean_distance_m"] = float(distances.mean())
        metrics["boundary_rmse_m"] = float(np.sqrt(np.mean(distances**2)))
        metrics["boundary_p95_distance_m"] = float(np.percentile(distances, 95))
        metrics["boundary_max_distance_m"] = float(distances.max())
    else:
        for name in ("pred_to_truth_boundary_mean_m", "truth_to_pred_boundary_mean_m", "boundary_mean_distance_m", "boundary_rmse_m", "boundary_p95_distance_m", "boundary_max_distance_m"):
            metrics[name] = None

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--ground-truth", default="maps/warehouse.yaml")
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--ground-truth-trajectory", required=True)
    parser.add_argument("--max-time-difference", type=float, default=0.05)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    # estimate the coordinate transformation
    alignment = estimate_alignment(args.trajectory, args.ground_truth_trajectory, args.max_time_difference)

    # load occupancy maps
    predicted, pred_meta = load_map(args.map)
    truth, truth_meta = load_map(args.ground_truth)

    # align the predicted map to the ground-truth coordinate frame
    aligned_grid = project_map(predicted, pred_meta, truth, truth_meta, alignment["dx_m"], alignment["dy_m"], np.deg2rad(alignment["yaw_deg"]))

    # evaluate map similarity
    metrics = evaluate(aligned_grid, truth, truth_meta["resolution"])

    result = {
        "map": args.map,
        "ground_truth_map": args.ground_truth,
        "alignment": alignment,
        "metrics": metrics,
    }

    # report the estimated transformation
    print("\nAlignment (SLAM -> ground truth):")
    print(json.dumps(alignment, indent=4))

    # report map similarity metrics
    print("\nMap similarity:")

    for name, value in metrics.items():
        if value is None:
            print(f"{name}: N/A")
        elif name.endswith("_m2"):
            print(f"{name}: {value:.2f} m²")
        elif name.endswith("_m"):
            print(f"{name}: {value:.4f} m")
        elif "iou" in name:
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value:.2%}")

    # save results
    output = Path(args.output) if args.output else Path(args.map).parent / "map_similarity.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=4, allow_nan=False) + "\n")

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()