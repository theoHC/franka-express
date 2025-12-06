from scipy.interpolate import splprep, splev
import numpy as np
import cv2 as cv
from mcap_ros2.reader import read_ros2_messages
from cv_bridge import CvBridge
from pathlib import Path

pkg_dir = Path(__file__).resolve().parent
ws_dir = pkg_dir.parents[3]
bag_path = ws_dir / "data/track_data_real/track_data/trackscan/trackscan/trackscan_0.mcap"

bridge = CvBridge()
cv.namedWindow("Track Detection", cv.WINDOW_NORMAL)
cv.createTrackbar("Marker Step", "Track Detection", 30, 100, lambda x: None)

DARK_THRESH = 70
RIDGE_THRESH = 50
BRIGHT_LOW = 155
BRIGHT_HIGH = 250
BAND_MIN = 8
BAND_MAX = 29
MIN_AREA = 100


def skeletonize(img):
    """"Extract skeleton outline."""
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
    """"Extract skeleton from track"""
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
    """Clean up rails and brighten them"""
    bright = cv.convertScaleAbs(img, alpha=2.6, beta=0)
    lab = cv.cvtColor(bright, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    l = clahe.apply(l)
    enhanced = cv.cvtColor(cv.merge([l, a, b]), cv.COLOR_LAB2BGR)
    blurred = cv.GaussianBlur(enhanced, (5, 5), 0)
    return cv.inRange(blurred, np.array([0, 0, BRIGHT_LOW]), np.array([255, 255, BRIGHT_HIGH]))


def filter_by_skeleton_distance(rail_mask, skeleton):
    """"Filter points to only within valid band of skeleton"""
    skeleton_inv = cv.bitwise_not(skeleton)
    skel_dist = cv.distanceTransform(skeleton_inv, cv.DIST_L2, 5)
    valid_band = ((skel_dist >= BAND_MIN) & (skel_dist <= BAND_MAX)).astype(np.uint8) * 255
    return cv.bitwise_and(rail_mask, valid_band), skel_dist


def filter_contours_by_area(mask):
    """"Clean up contours, rejects small countours"""
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(mask)
    for cnt in contours:
        if cv.contourArea(cnt) > MIN_AREA:
            cv.drawContours(clean_mask, [cnt], -1, 255, thickness=cv.FILLED)
    return clean_mask


def create_rail_binary_mask(skel_dist, component_offsets):
    """"Mask rail and detected band area"""
    mask = np.zeros(skel_dist.shape, dtype=np.uint8)
    for _, avg_dist in component_offsets:
        band = (np.abs(skel_dist - avg_dist) <= 1).astype(np.uint8) * 255
        mask = cv.bitwise_or(mask, band)
    return mask


def get_rail_centerline(rail_binary):
    """Get center line of masked rail"""
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
    dilated = cv.dilate(rail_binary, kernel, iterations=2)
    return skeletonize(dilated), dilated


#### Citation AI
def segment_skeleton_at_junctions(skeleton):
    """"Break up skeleton into segments recognizing junctions"""
    kernel = np.ones((3,3), np.uint8)
    kernel[1,1] = 0
    neighbor_count = cv.filter2D((skeleton > 0).astype(np.uint8), -1, kernel)
    junctions = (neighbor_count >= 3) & (skeleton > 0)
    junction_mask = cv.dilate(junctions.astype(np.uint8) * 255, np.ones((3,3), np.uint8))
    segments = skeleton.copy()
    segments[junction_mask > 0] = 0
    num_labels, labels = cv.connectedComponents(segments)
    return segments, labels, num_labels - 1
####


### Citation AI
def order_segment_points(labels, label_id):
    """"Order points on segment."""
    ys, xs = np.where(labels == label_id)
    if len(xs) < 5:
        return None
    points = np.column_stack((xs, ys))
    start_idx = np.argmin(xs)
    ordered = [points[start_idx]]
    remaining = set(range(len(points))) - {start_idx}
    while remaining:
        last = ordered[-1]
        remaining_list = list(remaining)
        dists = np.sqrt((points[remaining_list, 0] - last[0])**2 + (points[remaining_list, 1] - last[1])**2)
        min_idx = np.argmin(dists)
        if dists[min_idx] > 10:
            break
        nearest = remaining_list[min_idx]
        ordered.append(points[nearest])
        remaining.remove(nearest)
    return np.array(ordered) if len(ordered) > 10 else None


def fit_spline_to_segment(points, smoothing=None):
    """"Fit a spline to each segment"""
    if points is None or len(points) < 10:
        return None
    try:
        # Downsample to reduce noise
        step = max(1, len(points) // 50)
        points = points[::step]
        if len(points) < 5:
            return None
        x, y = points[:, 0], points[:, 1]
        # Auto smoothing based on number of points
        if smoothing is None:
            smoothing = len(points) * 2
        tck, u = splprep([x, y], s=smoothing, k=3)
        return tck
    except:
        return None

def sample_spline_equidistant(tck, step_distance, num_samples=1000):
    """"Sample spline at equidistant points."""
    if tck is None:
        return [], []
    u_fine = np.linspace(0, 1, num_samples)
    x_fine, y_fine = splev(u_fine, tck)
    dx = np.diff(x_fine)
    dy = np.diff(y_fine)
    distances = np.sqrt(dx**2 + dy**2)
    cumulative = np.concatenate([[0], np.cumsum(distances)])
    total_length = cumulative[-1]
    
    sampled_points = []
    sampled_angles = []
    target_dist = 0
    while target_dist <= total_length:
        idx = np.searchsorted(cumulative, target_dist)
        idx = min(idx, len(x_fine) - 2)
        sampled_points.append((x_fine[idx], y_fine[idx]))
        angle = np.arctan2(dy[min(idx, len(dy)-1)], dx[min(idx, len(dx)-1)])
        sampled_angles.append(angle)
        target_dist += step_distance
    return sampled_points, sampled_angles


def process_centerline_to_tfs(centerline_mask, step_distance):
    """Take center line and generate tfs for tf tree"""
    # Extract the segments and labels 
    segments, labels, num_segments = segment_skeleton_at_junctions(centerline_mask)

    all_tfs = []
    all_spline_curves = []
    # for every branch of the tree and each segement order the points fit a spline between and sample the spline
    for label_id in range(1, num_segments + 1):
        # order points on each segment
        points = order_segment_points(labels, label_id)
        # fit a spline to each segment
        tck = fit_spline_to_segment(points)
        if tck is not None:
            curve_points = get_spline_curve(tck)
            all_spline_curves.append(curve_points)
        # sample points along the spline
        tf_points, tf_angles = sample_spline_equidistant(tck, step_distance)
        for (x, y), theta in zip(tf_points, tf_angles):
            all_tfs.append((x, y, theta))
    return all_tfs, segments, all_spline_curves


def create_tf_visualization(img_shape, tfs, arrow_length=15):
    vis = np.zeros((img_shape[0], img_shape[1], 3), dtype=np.uint8)
    for x, y, theta in tfs:
        x, y = int(x), int(y)
        cv.circle(vis, (x, y), 4, (255, 0, 255), -1)
        x2 = int(x + arrow_length * np.cos(theta))
        y2 = int(y + arrow_length * np.sin(theta))
        cv.arrowedLine(vis, (x, y), (x2, y2), (0, 255, 255), 2, tipLength=0.3)
    return vis

def get_spline_curve(tck, num_samples=200):
    """Generate dense (x,y) points from tck for visualization."""
    if tck is None:
        return None
    
    # Create a dense range from 0 to 1
    u_fine = np.linspace(0, 1, num_samples)
    
    # Evaluate the spline at these points
    x_fine, y_fine = splev(u_fine, tck)
    
    # Stack and convert to integer format for cv.polylines
    curve_points = np.vstack((x_fine, y_fine)).T.astype(np.int32)
    
    # Reshape to (-1, 1, 2) which cv.polylines requires
    return curve_points.reshape((-1, 1, 2))

##### Citation AI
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


def sort_tracks_by_height(tfs):
    """
    Splits TFs into Top and Bottom rails and sorts them Left-to-Right.
    """
    if not tfs:
        return [], []

    # Convert list of tuples to numpy array for easy filtering
    data = np.array(tfs)

    # Find the separating line (Average Y)
    # In OpenCV: Smaller Y is Higher up, Larger Y is Lower down
    y_values = data[:, 1]
    threshold = np.mean(y_values)

    # Split into two groups
    top_group = data[y_values < threshold]
    bottom_group = data[y_values >= threshold]

    # Sort each group by X coordinate (Column 0) for clean pathing
    if len(top_group) > 0:
        top_group = top_group[top_group[:, 0].argsort()]
    
    if len(bottom_group) > 0:
        bottom_group = bottom_group[bottom_group[:, 0].argsort()]

    # Convert back to standard lists (tuples)
    return top_group.tolist(), bottom_group.tolist()


while True:
    for msg_data in read_ros2_messages(str(bag_path)):
        if msg_data.channel.topic == "/camera/camera/color/image_raw":
            cv_img = bridge.imgmsg_to_cv2(msg_data.ros_msg, desired_encoding="bgr8")

            cv_img = cv.flip(cv_img,0)
            
            marker_step = 50
            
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
            
            tfs, segments, spline_curves = process_centerline_to_tfs(rail_centerline, marker_step)

            top, bottom = sort_tracks_by_height(tfs)

            
            if len(tfs) > 0:
                tfs_np = np.array(tfs)
                
                # Get the count
                num_points = tfs_np.shape[0]

                mean_x = np.mean(tfs_np[:, 0]) 
                mean_y = np.mean(tfs_np[:, 1])

                thetas = tfs_np[:, 2]
                sum_sin = np.sum(np.sin(thetas))
                sum_cos = np.sum(np.cos(thetas))
                mean_rot = np.arctan2(sum_sin, sum_cos)

                # Print the count
                print(f"Averaged {num_points} points: X={mean_x:.2f}, Y={mean_y:.2f}, Rot={mean_rot:.3f}")
     
            tf_vis = create_tf_visualization(cv_img.shape, tfs)

            spline_vis = cv_img.copy()

            # Draw the raw skeleton pixels in white for comparison
            spline_vis[rail_centerline > 0] = (255, 255, 255) 

            # Draw the smooth splines on top
            for curve in spline_curves:
                # Color: Cyan (255, 255, 0), Thickness: 2
                cv.polylines(spline_vis, [curve], isClosed=False, color=(255, 255, 0), thickness=5)
            
            final_overlay = cv_img.copy()
            final_overlay[rail_binary > 0] = (0, 255, 0)
            final_overlay[cv.dilate(rail_centerline, np.ones((3,3), np.uint8)) > 0] = (255, 0, 255)
            
            tf_overlay = cv_img.copy()
            tf_mask = np.any(tf_vis > 0, axis=2)
            tf_overlay[tf_mask] = tf_vis[tf_mask]
            
            images = [cv_img, dark_mask, skeleton, raw_rails, filtered_rails, final_rails,
                      rail_binary, rail_dilated, rail_centerline, final_overlay, spline_vis, tf_vis, tf_overlay]
            labels = ["Original", "Dark Mask", "Skeleton", "Raw Rails", "Filtered", "Final Rails",
                      "Rail Binary", "Dilated", "Centerline", "Final", "Spline", "TFs", "TF Overlay"]
            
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

def detect_track(img):

    
    poses = None
    
    return poses