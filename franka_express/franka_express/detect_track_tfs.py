import numpy as np
import cv2 as cv
from mcap_ros2.reader import read_ros2_messages
from cv_bridge import CvBridge
from pathlib import Path

pkg_dir = Path(__file__).resolve().parent
ws_dir = pkg_dir.parents[3]
bag_path = ws_dir / "data/track_data_real/track_data/track_data1" / "track_data1_0.mcap"

bridge = CvBridge()
cv.namedWindow("Track Detection", cv.WINDOW_NORMAL)
cv.createTrackbar("Alpha", "Track Detection", 20, 100, lambda x: None)

DARK_THRESH = 70
RIDGE_THRESH = 50
BRIGHT_LOW = 155
BRIGHT_HIGH = 250
BAND_MIN = 8
BAND_MAX = 29
MIN_AREA = 100


def skeletonize(img):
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


def get_track_skeleton(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray, (5, 5), 0)
    _, dark_mask = cv.threshold(blurred, DARK_THRESH, 255, cv.THRESH_BINARY_INV)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (10, 10))
    dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_CLOSE, kernel)
    dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_OPEN, kernel)
    dist = cv.distanceTransform(dark_mask, cv.DIST_L2, 5)
    dist_norm = cv.normalize(dist, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    thresh_val = (RIDGE_THRESH / 100.0) * dist_norm.max()
    _, ridge = cv.threshold(dist_norm, thresh_val, 255, cv.THRESH_BINARY)
    return skeletonize(ridge), dark_mask


def get_bright_rails_mask(img):
    bright = cv.convertScaleAbs(img, alpha=2.6, beta=0)
    lab = cv.cvtColor(bright, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    l = clahe.apply(l)
    enhanced = cv.cvtColor(cv.merge([l, a, b]), cv.COLOR_LAB2BGR)
    blurred = cv.GaussianBlur(enhanced, (5, 5), 0)
    return cv.inRange(blurred, np.array([0, 0, BRIGHT_LOW]), np.array([255, 255, BRIGHT_HIGH]))


def filter_by_skeleton_distance(rail_mask, skeleton):
    skeleton_inv = cv.bitwise_not(skeleton)
    skel_dist = cv.distanceTransform(skeleton_inv, cv.DIST_L2, 5)
    valid_band = ((skel_dist >= BAND_MIN) & (skel_dist <= BAND_MAX)).astype(np.uint8) * 255
    return cv.bitwise_and(rail_mask, valid_band), skel_dist


def filter_contours_by_area(mask):
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(mask)
    for cnt in contours:
        if cv.contourArea(cnt) > MIN_AREA:
            cv.drawContours(clean_mask, [cnt], -1, 255, thickness=cv.FILLED)
    return clean_mask


def create_rail_binary_mask(skel_dist, component_offsets):
    mask = np.zeros(skel_dist.shape, dtype=np.uint8)
    for _, avg_dist in component_offsets:
        band = (np.abs(skel_dist - avg_dist) <= 1).astype(np.uint8) * 255
        mask = cv.bitwise_or(mask, band)
    return mask


def get_rail_centerline(rail_binary):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
    dilated = cv.dilate(rail_binary, kernel, iterations=2)
    return skeletonize(dilated), dilated


def segment_skeleton_at_junctions(skeleton):
    kernel = np.ones((3,3), np.uint8)
    kernel[1,1] = 0
    neighbor_count = cv.filter2D((skeleton > 0).astype(np.uint8), -1, kernel)
    junctions = (neighbor_count >= 3) & (skeleton > 0)
    junction_mask = cv.dilate(junctions.astype(np.uint8) * 255, np.ones((5,5), np.uint8))
    segments = skeleton.copy()
    segments[junction_mask > 0] = 0
    num_labels, labels = cv.connectedComponents(segments)
    return segments, labels, num_labels - 1


def get_branch_tf(labels, label_id, min_points=20, linearity_thresh=0.85):
    ys, xs = np.where(labels == label_id)
    if len(xs) < min_points:
        return None
    cx, cy = np.mean(xs), np.mean(ys)
    points = np.column_stack((xs - cx, ys - cy))
    cov = np.cov(points.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    sorted_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_idx]
    eigenvectors = eigenvectors[:, sorted_idx]
    linearity = eigenvalues[0] / (eigenvalues[0] + eigenvalues[1] + 1e-6)
    if linearity < linearity_thresh:
        return None
    principal = eigenvectors[:, 0]
    theta = np.arctan2(principal[1], principal[0])
    return (cx, cy, theta, linearity)


def process_centerline_to_tfs(centerline_mask):
    segments, labels, num_segments = segment_skeleton_at_junctions(centerline_mask)
    tfs = []
    for label_id in range(1, num_segments + 1):
        tf = get_branch_tf(labels, label_id)
        if tf is not None:
            tfs.append(tf)
    return tfs, segments, labels


class BranchTracker:
    def __init__(self, alpha=0.2, min_observations=3):
        self.branches = {}  # branch_id -> {cx, cy, theta, observations, confirmed}
        self.alpha = alpha
        self.min_observations = min_observations
        self.next_id = 0
        self.match_threshold = 150
        self.frame_count = 0
    
    def update(self, raw_tfs, segment_labels):
        self.frame_count += 1
        matched_branches = set()
        
        for tf in raw_tfs:
            x, y, theta, linearity = tf
            
            # Find closest existing branch
            best_id = None
            best_dist = self.match_threshold
            for bid, branch in self.branches.items():
                dist = np.sqrt((x - branch['cx'])**2 + (y - branch['cy'])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_id = bid
            
            if best_id is not None:
                branch = self.branches[best_id]
                branch['observations'] += 1
                branch['last_seen'] = self.frame_count
                
                if branch['confirmed']:
                    # Update with moving average
                    branch['cx'] = self.alpha * x + (1 - self.alpha) * branch['cx']
                    branch['cy'] = self.alpha * y + (1 - self.alpha) * branch['cy']
                    branch['theta'] = np.arctan2(
                        self.alpha * np.sin(theta) + (1 - self.alpha) * np.sin(branch['theta']),
                        self.alpha * np.cos(theta) + (1 - self.alpha) * np.cos(branch['theta'])
                    )
                else:
                    # Accumulate until confirmed
                    branch['cx'] = (branch['cx'] * (branch['observations'] - 1) + x) / branch['observations']
                    branch['cy'] = (branch['cy'] * (branch['observations'] - 1) + y) / branch['observations']
                    branch['theta'] = np.arctan2(
                        np.sin(branch['theta']) * (branch['observations'] - 1) + np.sin(theta),
                        np.cos(branch['theta']) * (branch['observations'] - 1) + np.cos(theta)
                    ) 
                    if branch['observations'] >= self.min_observations:
                        branch['confirmed'] = True
                
                matched_branches.add(best_id)
            else:
                # New branch
                self.branches[self.next_id] = {
                    'cx': x, 'cy': y, 'theta': theta,
                    'observations': 1, 'confirmed': False,
                    'last_seen': self.frame_count
                }
                self.next_id += 1
        
        # Remove stale branches
        stale = [bid for bid, b in self.branches.items() if self.frame_count - b['last_seen'] > 60]
        for bid in stale:
            del self.branches[bid]
        
        # Return only confirmed branches
        return [(bid, b['cx'], b['cy'], b['theta'], b['observations']) 
                for bid, b in self.branches.items() if b['confirmed']]


def create_tf_visualization(img_shape, tracked_branches):
    vis = np.zeros((img_shape[0], img_shape[1], 3), dtype=np.uint8)
    for bid, x, y, theta, obs in tracked_branches:
        x, y = int(x), int(y)
        cv.circle(vis, (x, y), 10, (255, 0, 255), -1)
        angle_deg = np.degrees(theta) % 360
        cv.putText(vis, f"B{bid}", (x + 15, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv.putText(vis, f"{angle_deg:.0f}deg", (x + 15, y + 15), cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Add summary box showing top/bottom track angles
    confirmed = [(bid, cy, theta) for bid, cx, cy, theta, obs in tracked_branches]
    if confirmed:
        sorted_by_y = sorted(confirmed, key=lambda x: x[1])
        box_h = 30 + 22 * len(sorted_by_y)
        cv.rectangle(vis, (5, 5), (220, box_h), (50, 50, 50), -1)
        cv.rectangle(vis, (5, 5), (220, box_h), (255, 255, 255), 1)
        y_pos = 25
        for i, (bid, cy, theta) in enumerate(sorted_by_y):
            label = "Top" if i == 0 else ("Bottom" if i == len(sorted_by_y) - 1 else f"Mid{i}")
            angle_deg = np.degrees(theta) % 360
            cv.putText(vis, f"{label} Track: {angle_deg:.1f} deg", (10, y_pos), 
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y_pos += 22
    
    return vis


def add_label(img, text):
    if len(img.shape) == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    labeled = img.copy()
    cv.rectangle(labeled, (0, 0), (labeled.shape[1], 30), (255, 255, 255), -1)
    cv.putText(labeled, text, (10, 22), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return labeled


def stack_images_grid(images, labels, cols=6):
    labeled_images = []
    h, w = images[0].shape[:2]
    for img, label in zip(images, labels):
        if img.shape[0] != h or img.shape[1] != w:
            img = cv.resize(img, (w, h))
        if len(img.shape) == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        labeled_images.append(add_label(img, label))
    while len(labeled_images) % cols != 0:
        labeled_images.append(np.zeros_like(labeled_images[0]))
    rows = [np.hstack(labeled_images[i:i+cols]) for i in range(0, len(labeled_images), cols)]
    return np.vstack(rows)


branch_tracker = BranchTracker(alpha=0.2, min_observations=3)

while True:
    for msg_data in read_ros2_messages(str(bag_path)):
        if msg_data.channel.topic == "/camera/camera/color/image_raw":
            cv_img = bridge.imgmsg_to_cv2(msg_data.ros_msg, desired_encoding="bgr8")
            
            branch_tracker.alpha = cv.getTrackbarPos("Alpha", "Track Detection") / 100.0
            
            skeleton, dark_mask = get_track_skeleton(cv_img)
            raw_rails = get_bright_rails_mask(cv_img)
            filtered_rails, skel_dist = filter_by_skeleton_distance(raw_rails, skeleton)
            final_rails = filter_contours_by_area(filtered_rails)
            
            num_labels, labels, stats, _ = cv.connectedComponentsWithStats(final_rails, connectivity=8)
            component_offsets = []
            for label_id in range(1, num_labels):
                coords = np.where(labels == label_id)
                if len(coords[0]) > 0:
                    component_offsets.append((label_id, np.mean(skel_dist[coords[0], coords[1]])))
            
            rail_binary = create_rail_binary_mask(skel_dist, component_offsets)
            rail_centerline, rail_dilated = get_rail_centerline(rail_binary)
            
            raw_tfs, segments, seg_labels = process_centerline_to_tfs(rail_centerline)
            tracked_branches = branch_tracker.update(raw_tfs, seg_labels)
            tf_vis = create_tf_visualization(cv_img.shape, tracked_branches)
            
            final_overlay = cv_img.copy()
            final_overlay[rail_binary > 0] = (0, 255, 0)
            final_overlay[cv.dilate(rail_centerline, np.ones((3,3), np.uint8)) > 0] = (255, 0, 255)
            
            # TF overlay with dots and summary box
            tf_overlay = cv_img.copy()
            for bid, x, y, theta, obs in tracked_branches:
                x, y = int(x), int(y)
                cv.circle(tf_overlay, (x, y), 10, (255, 0, 255), -1)
            
            # Draw summary box with top/bottom angles
            confirmed = [(bid, cy, theta) for bid, cx, cy, theta, obs in tracked_branches]
            if confirmed:
                sorted_by_y = sorted(confirmed, key=lambda x: x[1])
                box_h = 30 + 22 * len(sorted_by_y)
                cv.rectangle(tf_overlay, (5, 5), (220, box_h), (50, 50, 50), -1)
                cv.rectangle(tf_overlay, (5, 5), (220, box_h), (255, 255, 255), 1)
                y_pos = 25
                for i, (bid, cy, theta) in enumerate(sorted_by_y):
                    label = "Top" if i == 0 else ("Bottom" if i == len(sorted_by_y) - 1 else f"Mid{i}")
                    angle_deg = np.degrees(theta) % 360
                    cv.putText(tf_overlay, f"{label} Track: {angle_deg:.1f} deg", (10, y_pos), 
                               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    y_pos += 22
            
            images = [cv_img, dark_mask, skeleton, raw_rails, filtered_rails, final_rails,
                      rail_binary, rail_dilated, rail_centerline, final_overlay, tf_vis, tf_overlay]
            labels = ["Original", "Dark Mask", "Skeleton", "Raw Rails", "Filtered", "Final Rails",
                      "Rail Binary", "Dilated", "Centerline", "Final", "TFs", "TF Overlay"]
            
            cv.imshow("Track Detection", stack_images_grid(images, labels, cols=6))
            
            key = cv.waitKey(33)
            if key == ord('q'):
                break
            elif key == ord(' '):
                cv.waitKey(0)
    
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
    print("Restarting bag playback...")

cv.destroyAllWindows()