import cv2 as cv
import numpy as np
from scipy.interpolate import splprep, splev
from typing import List, Tuple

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
    """
    Detects track rails in an image and generates path poses (x, y, theta)
    using skeletonization and spline interpolation.
    """

    def __init__(self, config: DetectorConfig = DetectorConfig()):
        self.cfg = config


    def detect_track(self, img, debug: bool = False):
        skeleton, _ = self.get_track_skeleton(img)
        raw_rails = self.get_bright_rails_mask(img)
        filtered_rails, skel_dist = self.filter_by_skeleton_distance(raw_rails, skeleton)
        final_rails = self.filter_contours_by_area(filtered_rails)
        rail_binary = self.create_rail_binary_mask(final_rails, skel_dist)
        rail_centerline, dilated = self.get_rail_centerline(rail_binary)
        curves = self.get_centerline_xy(rail_centerline)

        if debug:
            debug_info = {
                "skeleton": skeleton,
                "raw_rails": raw_rails,
                "filtered_rails": filtered_rails,
                "final_rails": final_rails,
                "rail_binary": rail_binary,
                "rail_centerline": rail_centerline,
            }
            return curves, debug_info

        return curves
        
    def visualize(self, img):
        flip_img = cv.flip(img, 0)

        curves, debug_data = self.detect_track(flip_img, debug=True)
        # curves is already the list of (N,2) arrays - no need to call get_centerline_xy again

        vis_img = flip_img.copy()

        # Draw each curve segment with different color
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0), (255, 0, 255)]
        
        for i, curve in enumerate(curves):
            color = colors[i % len(colors)]
            # Draw as connected polyline (fast)
            pts = curve.astype(np.int32).reshape((-1, 1, 2))
            cv.polylines(vis_img, [pts], False, color, 2)
            
            # Mark start/end points
            if len(curve) > 0:
                cv.circle(vis_img, tuple(curve[0].astype(int)), 5, (0, 255, 0), -1)   # Start = green
                cv.circle(vis_img, tuple(curve[-1].astype(int)), 5, (0, 0, 255), -1)  # End = red

        combined = np.hstack((flip_img, vis_img))

        cv.imshow("Track Detector", combined)
        if cv.waitKey(1) == ord('q'):
            exit()

        return combined


    ###### Core Image Processing  #########


    def get_centerline_xy(self, centerline_mask):
        """
        Returns ordered (x, y) points along centerline. F
        
        Returns:
            List of np.ndarray, each shape (N, 2) with [x, y] columns.
        """
        _, labels, num_segments = self.segment_skeleton_at_junctions(centerline_mask)
        all_curves = []

        for label_id in range(1, num_segments + 1):
            points = self.order_segment_points(labels, label_id)
            if points is not None:
                all_curves.append(points)  # Already (N, 2) with [x, y]

        return all_curves
    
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

    def get_track_skeleton(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extracts rough skeleton based on darkness thresholds."""
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        blurred = cv.GaussianBlur(gray, (5, 5), 0)
        _, dark_mask = cv.threshold(blurred, self.cfg.dark_thresh, 255, cv.THRESH_BINARY_INV)
        
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (10, 10))
        dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_CLOSE, kernel)
        dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_OPEN, kernel)
        
        dist = cv.distanceTransform(dark_mask, cv.DIST_L2, 5)
        dist_norm = cv.normalize(dist, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        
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
        return cv.inRange(blurred, np.array([0, 0, self.cfg.bright_low]), np.array([255, 255, self.cfg.bright_high]))

    def filter_by_skeleton_distance(self, rail_mask: np.ndarray, skeleton: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Keeps rail pixels only within a specific distance band of the skeleton."""
        skeleton_inv = cv.bitwise_not(skeleton)
        skel_dist = cv.distanceTransform(skeleton_inv, cv.DIST_L2, 5)
        valid_band = ((skel_dist >= self.cfg.band_min) & (skel_dist <= self.cfg.band_max)).astype(np.uint8) * 255
        return cv.bitwise_and(rail_mask, valid_band), skel_dist

    def filter_contours_by_area(self, mask: np.ndarray) -> np.ndarray:
        """Removes noise by filtering small contours."""
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(mask)
        for cnt in contours:
            if cv.contourArea(cnt) > self.cfg.min_area:
                cv.drawContours(clean_mask, [cnt], -1, 255, thickness=cv.FILLED)
        return clean_mask

    #### Citation AI
    def create_rail_binary_mask(self, final_rails: np.ndarray, skel_dist: np.ndarray) -> np.ndarray:
        """Reconstructs the full rail mask based on connected component distance averages."""
        num_labels, labels, _, _ = cv.connectedComponentsWithStats(final_rails, connectivity=8)
        mask = np.zeros(skel_dist.shape, dtype=np.uint8)
        
        for label_id in range(1, num_labels):
            coords = np.where(labels == label_id)
            if len(coords[0]) > 0:
                avg_dist = np.mean(skel_dist[coords[0], coords[1]])
                # Re-grow band around this specific distance
                band = (np.abs(skel_dist - avg_dist) <= 1).astype(np.uint8) * 255
                mask = cv.bitwise_or(mask, band)
        return mask

    #### End Citation

    def get_rail_centerline(self, rail_binary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
        dilated = cv.dilate(rail_binary, kernel, iterations=2)
        skel = self.skeletonize(dilated)

        # Remove border artifacts
        skel = self.remove_border_pixels(skel, border=20)

        return skel, dilated


    # --- Geometry & Splines ---

    #### Citation AI
    def segment_skeleton_at_junctions(self, skeleton: np.ndarray):
        """Breaks skeleton into segments based on intersection points."""
        kernel = np.ones((3, 3), np.uint8)
        kernel[1, 1] = 0
        neighbor_count = cv.filter2D((skeleton > 0).astype(np.uint8), -1, kernel)
        junctions = (neighbor_count >= 3) & (skeleton > 0)
        junction_mask = cv.dilate(junctions.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
        
        segments = skeleton.copy()
        segments[junction_mask > 0] = 0
        num_labels, labels = cv.connectedComponents(segments)
        return segments, labels, num_labels - 1


    def remove_border_pixels(self, img, border=20):
        """
        Sets a border of width `border` to zero so edge artifacts are removed.
        """
        h, w = img.shape[:2]
        img[:border, :] = 0        
        img[h-border:, :] = 0      
        img[:, :border] = 0     
        img[:, w-border:] = 0       
        return img

    
    def order_segment_points(self, labels, label_id):
        """Sorts pixels in a line segment from one end to the other."""
        ys, xs = np.where(labels == label_id)
        if len(xs) < 5: return None
        points = np.column_stack((xs, ys))
        
        # Start at the point with minimum 
        start_idx = np.argmin(xs)
        ordered = [points[start_idx]]
        remaining = set(range(len(points))) - {start_idx}
        
        while remaining:
            last = ordered[-1]
            # Nearest neighbor search
            remaining_list = list(remaining)
            pts_remaining = points[remaining_list]
            dists = np.sum((pts_remaining - last)**2, axis=1)
            min_idx = np.argmin(dists)
            
            if dists[min_idx] > 100: # Distance threshold squared around 10 pixels
                break
                
            nearest_idx = remaining_list[min_idx]
            ordered.append(points[nearest_idx])
            remaining.remove(nearest_idx)
            
        return np.array(ordered) if len(ordered) > 10 else None

    def process_centerline_to_tfs(self, centerline_mask):
        """Converts centerline image to list of poses via spline fitting."""
        _, labels, num_segments = self.segment_skeleton_at_junctions(centerline_mask)
        all_tfs = []
        all_spline_curves = []

        for label_id in range(1, num_segments + 1):
            points = self.order_segment_points(labels, label_id)
            if points is None: continue

            # Fit Spline
            try:
                # Downsample for speed and smoothness
                step = max(1, len(points) // 50)
                d_points = points[::step]
                if len(d_points) < 4: continue
                
                tck, _ = splprep([d_points[:, 0], d_points[:, 1]], s=len(d_points)*2, k=3)
                
                # Visualize curve
                u_fine = np.linspace(0, 1, 200)
                x_fine, y_fine = splev(u_fine, tck)
                curve_points = np.vstack((x_fine, y_fine)).T.astype(np.int32).reshape((-1, 1, 2))
                all_spline_curves.append(curve_points)

                # Sample Equidistant Poses
                tf_points, tf_angles = self.sample_spline_equidistant(tck)
                for (x, y), theta in zip(tf_points, tf_angles):
                    all_tfs.append((x, y, theta))
            except Exception as e:
                # Spline fitting failed for this segment
                continue
                
        return all_tfs, labels, all_spline_curves

    def sample_spline_equidistant(self, tck, num_samples=1000):
        """Walks along the spline to generate evenly spaced points."""
        u_fine = np.linspace(0, 1, num_samples)
        x_fine, y_fine = splev(u_fine, tck)
        dx, dy = np.diff(x_fine), np.diff(y_fine)
        distances = np.sqrt(dx**2 + dy**2)
        cumulative = np.concatenate([[0], np.cumsum(distances)])
        total_length = cumulative[-1]

        sampled_points, sampled_angles = [], []
        target_dist = 0
        
        while target_dist <= total_length:
            idx = np.searchsorted(cumulative, target_dist)
            idx = min(idx, len(x_fine) - 2)
            
            # Position
            sampled_points.append((x_fine[idx], y_fine[idx]))
            
            # Orientation (Tangent)
            angle = np.arctan2(dy[min(idx, len(dy)-1)], dx[min(idx, len(dx)-1)])
            sampled_angles.append(angle)
            
            target_dist += self.cfg.marker_step
            
        return sampled_points, sampled_angles

    ## End Citation