import cv2
import numpy as np


def odd_kernel(value):
    """Return an odd positive morphological kernel size."""
    value = max(1, int(value))
    return value if value % 2 else value + 1


class CameraDetector:
    """Detect foreground objects against a learned stationary camera background."""

    def __init__(self, min_area_fraction=0.0006, variance_threshold=16.0, opening_size=None, closing_size=None, segmentation="contours", watershed_peak_fraction=0.45, watershed_min_distance=8):
        if min_area_fraction <= 0 or variance_threshold <= 0:
            raise ValueError('Invalid detector parameters')

        if any(size is not None and (size < 1 or size % 2 == 0) for size in (opening_size, closing_size)):
            raise ValueError('Morphological kernels must be positive odd integers')
        if segmentation not in ('contours', 'watershed') or not 0 < watershed_peak_fraction <= 1 or watershed_min_distance < 1:
            raise ValueError('Invalid segmentation parameters')
        self.opening_size = opening_size
        self.closing_size = closing_size
        self.segmentation = segmentation
        self.watershed_peak_fraction = watershed_peak_fraction
        self.watershed_min_distance = watershed_min_distance
        self.min_area_fraction = min_area_fraction
        self.background = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=variance_threshold, detectShadows=True)
        self.background_count = 0
        self.shape = None

    def train(self, image):
        """Learn the empty warehouse from a clean background frame."""
        if self.shape is not None and image.shape != self.shape:
            raise ValueError('Camera resolution changed during background training')

        self.shape = image.shape
        self.background.apply(image, learningRate=-1)
        self.background_count += 1

    def mask_stages(self, mask):
        """Return shadow-filtered, opened, and closed foreground masks."""
        _, width = mask.shape
        opening_size = self.opening_size or odd_kernel(3 * width / 640)
        closing_size = self.closing_size or odd_kernel(9 * width / 640)
        opening = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening_size, opening_size))
        closing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_size, closing_size))

        # mog2 marks foreground as 255 and shadows as 127
        foreground = np.where(mask > 200, 255, 0).astype(np.uint8)
        opened = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, opening)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, closing)
        return foreground, opened, closed

    def clean_mask(self, mask):
        """Return the final cleaned foreground mask."""
        return self.mask_stages(mask)[-1]

    def extract_detections(self, mask):
        """Convert sufficiently large foreground contours into bounding boxes."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(12.0, self.min_area_fraction * mask.size)
        detections = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            if min(width, height) < 3:
                continue

            box = np.array([x, y, width, height], dtype=float)
            center = np.array([x + width / 2, y + height / 2])
            detections.append({'bbox': box, 'center': center, 'area': float(area)})

        return sorted(detections, key=lambda detection: tuple(detection['center']))

    def watershed_detections(self, mask):
        """Split connected foreground regions using distance-transform peaks."""
        from skimage.feature import peak_local_max
        from skimage.segmentation import watershed

        count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        labels = np.zeros(mask.shape, dtype=np.int32)
        next_label = 1
        min_area = max(12.0, self.min_area_fraction * mask.size)
        detections = []
        for component in range(1, count):
            x, y, width, height, area = stats[component]
            if area < min_area or min(width, height) < 3:
                continue
            region = components[y:y + height, x:x + width] == component
            padded = np.pad(region.astype(np.uint8), 1)
            distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
            peaks = peak_local_max(distance, min_distance=self.watershed_min_distance, threshold_rel=self.watershed_peak_fraction, exclude_border=False, labels=region.astype(np.uint8))
            if not len(peaks):
                peaks = np.array([np.unravel_index(np.argmax(distance), distance.shape)])
            markers = np.zeros(region.shape, dtype=np.int32)
            for index, (v, u) in enumerate(peaks, start=1):
                markers[v, u] = index
            segments = watershed(-distance, markers, mask=region)
            for index in range(1, len(peaks) + 1):
                segment = segments == index
                # apply the same contour-area and box filters as the baseline
                candidates = self.extract_detections(np.pad(segment.astype(np.uint8) * 255, ((y, mask.shape[0] - y - height), (x, mask.shape[1] - x - width))))
                if not candidates:
                    continue
                detections.extend(candidates)
                labels[y:y + height, x:x + width][segment] = next_label
                next_label += 1
        return sorted(detections, key=lambda detection: tuple(detection['center'])), labels

    def raw_mask(self, image):
        """Compute the MOG2 mask without updating the background."""
        if self.background_count < 3:
            raise ValueError('At least three clean background frames are required')
        if image.shape != self.shape:
            raise ValueError('Camera resolution changed after background training')

        # freezing the model retains foreground objects even when they stop
        return self.background.apply(image, learningRate=0)

    def detect(self, image):
        """Detect objects while freezing the clean-background model."""
        mask = self.clean_mask(self.raw_mask(image))
        detections = self.extract_detections(mask) if self.segmentation == 'contours' else self.watershed_detections(mask)[0]
        return detections, mask


class DepthClusterDetector:
    """Extract stationary-scene foreground and cluster its visible 3D surfaces."""

    def __init__(self, intrinsics, depth_threshold=0.15, stride=2, min_samples=5, min_points=50):
        self.fx, self.fy, self.cx, self.cy = intrinsics
        if min(self.fx, self.fy, depth_threshold) <= 0 or min(stride, min_samples, min_points) < 1:
            raise ValueError('Invalid depth clustering parameters')
        self.depth_threshold = depth_threshold
        self.stride = stride
        self.min_samples = min_samples
        self.min_points = min_points
        self.background = None

    def train(self, depths):
        """Estimate a frozen median background from valid depth samples."""
        import warnings

        values = np.stack(depths).astype(np.float32)
        valid = np.isfinite(values) & (values > 0)
        values[~valid] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            self.background = np.nanmedian(values, axis=0)
        self.background[valid.mean(axis=0) < 0.5] = np.nan

    def foreground(self, depth, rgb_mask=None):
        """Reject unchanged surfaces and invalid depth measurements."""
        if self.background is None or depth.shape != self.background.shape:
            raise ValueError('Depth background missing or resolution changed')
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(self.background)
        mask = np.zeros(depth.shape, dtype=bool)
        mask[valid] = self.background[valid] - depth[valid] > self.depth_threshold
        if rgb_mask is not None:
            if rgb_mask.shape != depth.shape:
                raise ValueError('RGB and depth must be registered')
            mask &= rgb_mask > 0
        return mask

    def back_project(self, depth, mask):
        """Return metric optical-frame XYZ coordinates and their source pixels."""
        v, u = np.where(mask[::self.stride, ::self.stride])
        v, u = v * self.stride, u * self.stride
        z = depth[v, u]
        points = np.column_stack(((u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z))
        return points, u, v

    def cluster(self, points, u, v, epsilon):
        """Cluster visible surfaces and return accepted detections and point labels."""
        from sklearn.cluster import DBSCAN

        if epsilon <= 0:
            raise ValueError('Epsilon must be positive')
        labels = DBSCAN(eps=epsilon, min_samples=self.min_samples).fit_predict(points) if len(points) else np.empty(0, dtype=int)
        detections = []
        for label in np.unique(labels[labels >= 0]):
            selected = labels == label
            count = int(selected.sum())
            if count < self.min_points:
                labels[selected] = -1
                continue
            x, y = int(u[selected].min()), int(v[selected].min())
            width, height = int(u[selected].max()) - x + 1, int(v[selected].max()) - y + 1
            detections.append({'label': int(label), 'bbox': np.array([x, y, width, height]), 'xyz': np.median(points[selected], axis=0), 'point_count': count})
        return detections, labels
