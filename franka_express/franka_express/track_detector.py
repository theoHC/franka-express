from typing import List, Tuple

import cv2 as cv

import numpy as np

from scipy.interpolate import splev, splprep


class DetectorConfig:
    """Configuration parameters for track detection."""

    dark_thresh: int = 70
    ridge_thresh: int = 50
    bright_low: int = 155
    bright_high: int = 250
    band_min: int = 8
    band_max: int = 29
    min_area: int = 100
    marker_step: int = 50  # Distance between generated poses (pixels)


class TrackDetector:
    """Detect track rails in an image and generates path poses (x, y, theta).

    uses skeletonization and spline interpolation.
    """

    def __init__(self, config: DetectorConfig = DetectorConfig()):
        """Initialize variables, servies, and callbacks."""
        self.cfg = config

    def detect_track(self, img, debug: bool = False):
        """Detect the track."""
        # Skelotonize the track
        skeleton, _ = self.get_track_skeleton(img)

        skeletonimg = img.copy()

        skeletonimg[skeleton == 255] = (255, 0, 0)

        # raw_rails = self.get_bright_rails_mask(img)
        # filtered_rails, skel_dist = self.filter_by_skeleton_distance(
        # raw_rails, skeleton)
        # final_rails = self.filter_contours_by_area(filtered_rails)
        # rail_binary = self.create_rail_binary_mask(final_rails, skel_dist)
        # rail_centerline, dilated = self.get_rail_centerline(rail_binary)

        # rail_centerline, dilated = self.get_rail_centerline(skeleton)
        curves = self.get_centerline_xy(skeleton)

        if debug:
            debug_info = {
                'skeleton': skeleton,
                # 'raw_rails': raw_rails,
                # 'filtered_rails': filtered_rails,
                # 'final_rails': final_rails,
                # 'rail_binary': rail_binary,
                # 'rail_centerline': rail_centerline,
            }
            return curves, debug_info, skeletonimg

        return curves

    def visualize(self, img):
        """Visualize the image."""
        flip_img = cv.flip(img, 0)

        curves, debug_data, skeletonimg = self.detect_track(
            flip_img, debug=True
        )

        vis_img = flip_img.copy()

        # curves is now a single (N, 2) array, not a list
        if len(curves) > 0:
            # Draw all points
            for pt in curves:
                cv.circle(
                    vis_img, (int(pt[0]), int(pt[1])), 1, (0, 0, 255), -1
                )

            # Mark first/last points
            cv.circle(
                vis_img,
                (int(curves[0, 0]),
                 int(curves[0, 1])), 5, (0, 255, 0), -1
            )   # Start = green
            cv.circle(
                vis_img,
                (int(curves[-1, 0]), int(curves[-1, 1])), 5, (0, 0, 255), -1
            )  # End = red

        combined = np.hstack((flip_img, vis_img))

        cv.imshow('Track Detector', combined)
        cv.imshow('Skeleton', skeletonimg)
        if cv.waitKey(1) == ord('q'):
            exit()

        return combined

    # Core Image Processing  #########

    def get_centerline_xy(self, centerline_mask):
        """Return (x, y) points along centerline. Fast - unordered.

        Returns:
            np.ndarray shape (N, 2) with [x, y] columns.
        """
        ys, xs = np.where(centerline_mask > 0)
        return np.column_stack((xs, ys))

    def skeletonize(self, img: np.ndarray) -> np.ndarray:
        """Morphological skeletonization."""
        skel = np.zeros(img.shape, np.uint8)
        element = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
        temp = img.copy()
        while True:
            eroded = cv.erode(temp, element)
            dilated = cv.dilate(eroded, element)
            diff = cv.subtract(temp, dilated)
            skel = cv.bitwise_or(skel, diff)
            temp = eroded.copy()
            if cv.countNonZero(temp) == 0:
                break
        return skel

    def get_track_skeleton(
            self, img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract rough skeleton based on darkness thresholds."""
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        blurred = cv.GaussianBlur(gray, (5, 5), 0)
        _, dark_mask = cv.threshold(
            blurred, self.cfg.dark_thresh, 255, cv.THRESH_BINARY_INV
        )

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (10, 10))
        dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_CLOSE, kernel)
        dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_OPEN, kernel)

        dist = cv.distanceTransform(dark_mask, cv.DIST_L2, 5)
        dist_norm = cv.normalize(
            dist, None, 0, 255, cv.NORM_MINMAX
        ).astype(np.uint8)

        thresh_val = (self.cfg.ridge_thresh / 100.0) * dist_norm.max()
        _, ridge = cv.threshold(dist_norm, thresh_val, 255, cv.THRESH_BINARY)

        return self.skeletonize(ridge), dark_mask

    def get_bright_rails_mask(self, img: np.ndarray):
        """Enhances contrast and extracts bright regions (rails)."""
        bright = cv.convertScaleAbs(img, alpha=2.6, beta=0)
        lab = cv.cvtColor(bright, cv.COLOR_BGR2LAB)
        l, a, b = cv.split(lab)
        clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
        l = clahe.apply(l)
        enhanced = cv.cvtColor(cv.merge([l, a, b]), cv.COLOR_LAB2BGR)
        blurred = cv.GaussianBlur(enhanced, (5, 5), 0)
        return cv.inRange(
            blurred,
            np.array([0, 0, self.cfg.bright_low]),
            np.array([255, 255, self.cfg.bright_high])
        )

    def filter_by_skeleton_distance(
            self, rail_mask: np.ndarray, skeleton: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Keep rail pixels within a specific distance band of the skeleton."""
        skeleton_inv = cv.bitwise_not(skeleton)
        skel_dist = cv.distanceTransform(skeleton_inv, cv.DIST_L2, 5)
        valid_band = ((skel_dist >= self.cfg.band_min) & (skel_dist <= self.cfg.band_max)).astype(np.uint8) * 255
        return cv.bitwise_and(rail_mask, valid_band), skel_dist

    def filter_contours_by_area(self, mask: np.ndarray) -> np.ndarray:
        """Remove noise by filtering small contours."""
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(mask)
        for cnt in contours:
            if cv.contourArea(cnt) > self.cfg.min_area:
                cv.drawContours(clean_mask, [cnt], -1, 255, thickness=cv.FILLED)
        return clean_mask

    # Citation AI
    def create_rail_binary_mask(
            self, final_rails: np.ndarray, skel_dist: np.ndarray
    ) -> np.ndarray:
        """Reconstructs the full rail mask based on connected component distance averages."""
        num_labels, labels, _, _ = cv.connectedComponentsWithStats(
            final_rails, connectivity=8
        )
        mask = np.zeros(skel_dist.shape, dtype=np.uint8)

        for label_id in range(1, num_labels):
            coords = np.where(labels == label_id)
            if len(coords[0]) > 0:
                avg_dist = np.mean(skel_dist[coords[0], coords[1]])
                # Re-grow band around this specific distance
                band = (np.abs(skel_dist - avg_dist) <= 1).astype(np.uint8) * 255
                mask = cv.bitwise_or(mask, band)
        return mask

    # End Citation

    def get_rail_centerline(self, rail_binary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # First dilate
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
        dilated = cv.dilate(rail_binary, kernel, iterations=2)

        # Close gaps (larger kernel = connects bigger gaps)
        gap_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (30, 30))
        closed = cv.morphologyEx(dilated, cv.MORPH_CLOSE, gap_kernel)

        # Re-skeletonize the closed mask
        skel = self.skeletonize(closed)
        skel = self.remove_border_pixels(skel, border=20)

        return skel, closed

    # Geometry & Splines ---

    # Citation AI

    def remove_border_pixels(self, img, border=20):
        """Set a border of width `border` to zero so edge artifacts are removed."""
        h, w = img.shape[:2]
        img[:border, :] = 0
        img[h-border:, :] = 0
        img[:, :border] = 0
        img[:, w-border:] = 0
        return img
    # End Citation