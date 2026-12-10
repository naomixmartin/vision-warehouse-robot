import cv2
import numpy as np


def odd_kernel(value):
    """Return an odd positive morphological kernel size."""
    value = max(1, int(value))
    return value if value % 2 else value + 1


class CameraDetector:
    """Detect foreground objects against a learned stationary camera background."""

    def __init__(self, min_area_fraction=0.0006, variance_threshold=16.0):
        if min_area_fraction <= 0 or variance_threshold <= 0:
            raise ValueError('Invalid detector parameters')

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

    def clean_mask(self, mask):
        """Remove shadows and isolated pixels, then join nearby foreground regions."""
        _, width = mask.shape
        opening_size = odd_kernel(3 * width / 640)
        closing_size = odd_kernel(9 * width / 640)
        opening = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening_size, opening_size))
        closing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_size, closing_size))

        # mog2 marks foreground as 255 and shadows as 127
        foreground = np.where(mask > 200, 255, 0).astype(np.uint8)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, opening)
        return cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, closing)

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

    def detect(self, image):
        """Detect objects while freezing the clean-background model."""
        if self.background_count < 3:
            raise ValueError('At least three clean background frames are required')
        if image.shape != self.shape:
            raise ValueError('Camera resolution changed after background training')

        # freezing the model retains foreground objects even when they stop
        raw_mask = self.background.apply(image, learningRate=0)
        mask = self.clean_mask(raw_mask)
        return self.extract_detections(mask), mask
