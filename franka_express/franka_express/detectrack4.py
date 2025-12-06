import os
import numpy as np
import cv2 as cv 
from cv2 import RETR_CCOMP, CHAIN_APPROX_NONE, NORM_L2
from mcap_ros2.reader import read_ros2_messages
from cv_bridge import CvBridge
from pathlib import Path
import time

pkg_dir = Path(__file__).resolve().parent
ws_dir = pkg_dir.parents[3]
bag_path = ws_dir / "recordings_part2" / "track_top_full_scene_two"/ "track_top_full_scene_two_0.mcap"
bag_path = ws_dir / "recordings_part2" / "track_top_full_scene_one"/ "track_top_full_scene_one_0.mcap"
bag_path = ws_dir / "data/track" / "track_top_one"/ "track_top_one_0.mcap"
bag_path = ws_dir / "data/track_data_real/track_data/track_data1" / "track_data1_0.mcap"

bridge = CvBridge()

# Create windows
cv.namedWindow("Processing Pipeline", cv.WINDOW_NORMAL)
cv.namedWindow("Controls", cv.WINDOW_NORMAL)

# Global parameters dictionary
params = {
    'brighten_alpha': 20,      # 2.0 * 10 (slider 0-50, divide by 10)
    'brighten_beta': 0,        # 0-100
    'clahe_clip': 30,          # 3.0 * 10 (slider 0-100, divide by 10)
    'clahe_grid': 8,           # 1-16
    'inrange_lower_v': 60,     # 0-255
    'inrange_upper_v': 250,    # 0-255
    'contour_min_area': 10,    # 0-1000
    'contour_max_area': 3000,  # 100-10000
    'contour_min_len': 0,      # 0-5000
    'contour_max_len': 5000,   # 100-10000
    'epsilon_factor': 5,       # 0.005 * 1000 (slider 0-50, divide by 1000)
    'morph_kernel': 3,         # 1-15 (odd only)
    'morph_iterations': 2,     # 0-10
    'show_original': 1,        # 0 or 1
    'show_brightened': 1,      # 0 or 1
    'show_normalized': 1,      # 0 or 1
    'show_enhanced': 1,        # 0 or 1
    'show_mask': 1,            # 0 or 1
    'show_contours': 1,        # 0 or 1
    'show_final': 1            # 0 or 1
}

def nothing(x):
    """Callback for trackbars"""
    pass

# Create trackbars
cv.createTrackbar('Brighten Alpha x10', 'Controls', params['brighten_alpha'], 50, nothing)
cv.createTrackbar('Brighten Beta', 'Controls', params['brighten_beta'], 100, nothing)
cv.createTrackbar('CLAHE Clip x10', 'Controls', params['clahe_clip'], 100, nothing)
cv.createTrackbar('CLAHE Grid Size', 'Controls', params['clahe_grid'], 16, nothing)
cv.createTrackbar('InRange Lower V', 'Controls', params['inrange_lower_v'], 255, nothing)
cv.createTrackbar('InRange Upper V', 'Controls', params['inrange_upper_v'], 255, nothing)
cv.createTrackbar('Min Contour Area', 'Controls', params['contour_min_area'], 1000, nothing)
cv.createTrackbar('Max Contour Area', 'Controls', params['contour_max_area'], 10000, nothing)
cv.createTrackbar('Min Contour Len', 'Controls', params['contour_min_len'], 5000, nothing)
cv.createTrackbar('Max Contour Len', 'Controls', params['contour_max_len'], 10000, nothing)
cv.createTrackbar('Epsilon x1000', 'Controls', params['epsilon_factor'], 50, nothing)
cv.createTrackbar('Morph Kernel', 'Controls', params['morph_kernel'], 15, nothing)
cv.createTrackbar('Morph Iterations', 'Controls', params['morph_iterations'], 10, nothing)

# Display toggles
cv.createTrackbar('Show Original', 'Controls', params['show_original'], 1, nothing)
cv.createTrackbar('Show Brightened', 'Controls', params['show_brightened'], 1, nothing)
cv.createTrackbar('Show Normalized', 'Controls', params['show_normalized'], 1, nothing)
cv.createTrackbar('Show Enhanced', 'Controls', params['show_enhanced'], 1, nothing)
cv.createTrackbar('Show Mask', 'Controls', params['show_mask'], 1, nothing)
cv.createTrackbar('Show Contours', 'Controls', params['show_contours'], 1, nothing)
cv.createTrackbar('Show Final', 'Controls', params['show_final'], 1, nothing)


def get_params():
    """Read current values from trackbars"""
    p = {}
    p['brighten_alpha'] = cv.getTrackbarPos('Brighten Alpha x10', 'Controls') / 10.0
    p['brighten_beta'] = cv.getTrackbarPos('Brighten Beta', 'Controls')
    p['clahe_clip'] = max(0.1, cv.getTrackbarPos('CLAHE Clip x10', 'Controls') / 10.0)
    p['clahe_grid'] = max(1, cv.getTrackbarPos('CLAHE Grid Size', 'Controls'))
    p['inrange_lower_v'] = cv.getTrackbarPos('InRange Lower V', 'Controls')
    p['inrange_upper_v'] = cv.getTrackbarPos('InRange Upper V', 'Controls')
    p['contour_min_area'] = cv.getTrackbarPos('Min Contour Area', 'Controls')
    p['contour_max_area'] = cv.getTrackbarPos('Max Contour Area', 'Controls')
    p['contour_min_len'] = cv.getTrackbarPos('Min Contour Len', 'Controls')
    p['contour_max_len'] = cv.getTrackbarPos('Max Contour Len', 'Controls')
    p['epsilon_factor'] = cv.getTrackbarPos('Epsilon x1000', 'Controls') / 1000.0
    
    kernel_size = cv.getTrackbarPos('Morph Kernel', 'Controls')
    p['morph_kernel'] = kernel_size if kernel_size % 2 == 1 else kernel_size + 1  # Ensure odd
    p['morph_iterations'] = cv.getTrackbarPos('Morph Iterations', 'Controls')
    
    # Display toggles
    p['show_original'] = cv.getTrackbarPos('Show Original', 'Controls')
    p['show_brightened'] = cv.getTrackbarPos('Show Brightened', 'Controls')
    p['show_normalized'] = cv.getTrackbarPos('Show Normalized', 'Controls')
    p['show_enhanced'] = cv.getTrackbarPos('Show Enhanced', 'Controls')
    p['show_mask'] = cv.getTrackbarPos('Show Mask', 'Controls')
    p['show_contours'] = cv.getTrackbarPos('Show Contours', 'Controls')
    p['show_final'] = cv.getTrackbarPos('Show Final', 'Controls')
    
    return p


def add_label(img, text):
    """Add a label to the top of an image"""
    labeled = img.copy()
    if len(labeled.shape) == 2:
        labeled = cv.cvtColor(labeled, cv.COLOR_GRAY2BGR)
    
    # Add white background for text
    cv.rectangle(labeled, (0, 0), (labeled.shape[1], 30), (255, 255, 255), -1)
    cv.putText(labeled, text, (10, 20), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 1)
    
    return labeled


def stack_images(images, labels):
    """Stack images horizontally with labels"""
    if not images:
        return None
        
    labeled_images = []
    target_height = images[0].shape[0]
    
    for img, label in zip(images, labels):
        if img.shape[0] != target_height:
            aspect = img.shape[1] / img.shape[0]
            new_width = int(target_height * aspect)
            img = cv.resize(img, (new_width, target_height))
        
        if len(img.shape) == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        
        labeled = add_label(img, label)
        labeled_images.append(labeled)
    
    return np.hstack(labeled_images)


def brightenImage(img, alpha=2.0, beta=0):
    return cv.convertScaleAbs(img, alpha=alpha, beta=beta)


def enhanceRails(img, clip_limit=3.0, grid_size=8):
    """Enhanced version with configurable parameters"""
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    
    clahe = cv.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_clahe = clahe.apply(l)
    
    lab_clahe = cv.merge([l_clahe, a, b])
    enhanced = cv.cvtColor(lab_clahe, cv.COLOR_LAB2BGR)
    
    return enhanced


def inRangeFilter(img, lower_v=60, upper_v=250):
    """Configurable inRange filter"""
    lower_bound = np.array([0, 0, lower_v])
    upper_bound = np.array([255, 255, upper_v])
    
    return cv.inRange(img, lower_bound, upper_bound)


print("Controls:")
print("  q - Quit")
print("  Space - Pause/Resume")
print("  p - Print current parameters")
print()

while True:
    for msg_data in read_ros2_messages(str(bag_path)):
        topic = msg_data.channel.topic
        msg = msg_data.ros_msg
        timestamp = msg_data.log_time_ns
        
        if topic == "/camera/camera/color/image_raw":
            # Get current parameters
            p = get_params()
            
            cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            # Process with current parameters
            bright_img = brightenImage(cv_img, alpha=p['brighten_alpha'], beta=p['brighten_beta'])
            normalize = cv.normalize(bright_img, dst=None, alpha=0, beta=255, norm_type=cv.NORM_MINMAX)
            enhanceTrack = enhanceRails(normalize, clip_limit=p['clahe_clip'], grid_size=p['clahe_grid'])
            mask = inRangeFilter(enhanceTrack, lower_v=p['inrange_lower_v'], upper_v=p['inrange_upper_v'])

            # Find contours
            contours, hierarchy = cv.findContours(
                mask,
                mode=cv.RETR_CCOMP,
                method=cv.CHAIN_APPROX_NONE
            )

            # Draw contours with current parameters
            contour_img = cv_img.copy()
            contour_count = 0
            for ct in contours:
                ct_len = len(ct)
                ct_area = cv.contourArea(ct)
                
                if (p['contour_min_len'] < ct_len < p['contour_max_len'] and 
                    p['contour_min_area'] < ct_area < p['contour_max_area']):
                    
                    epsilon = p['epsilon_factor'] * cv.arcLength(ct, True)
                    approx = cv.approxPolyDP(ct, epsilon=epsilon, closed=True)
                    cv.polylines(contour_img, [approx], isClosed=True, color=(0, 0, 255), thickness=2)
                    contour_count += 1

            # Apply morphology if kernel size > 1
            if p['morph_kernel'] > 1 and p['morph_iterations'] > 0:
                kernel = cv.getStructuringElement(cv.MORPH_RECT, (p['morph_kernel'], p['morph_kernel']))
                thick_lines = cv.dilate(contour_img, kernel, iterations=p['morph_iterations'])
            else:
                thick_lines = contour_img.copy()

            # Brighten final result
            bright_lines = cv.convertScaleAbs(thick_lines, alpha=1.5, beta=50)

            # Prepare images for display based on toggles
            images = []
            labels = []
            
            if p['show_original']:
                images.append(cv_img)
                labels.append("Original")
            if p['show_brightened']:
                images.append(bright_img)
                labels.append("Bright Img")
            if p['show_normalized']:
                images.append(normalize)
                labels.append("Normalized")
            if p['show_enhanced']:
                images.append(enhanceTrack)
                labels.append("Enhanced")
            if p['show_mask']:
                images.append(mask)
                labels.append(f"Mask")
            if p['show_contours']:
                images.append(contour_img)
                labels.append(f"Contours({contour_count})")
            if p['show_final']:
                images.append(bright_lines)
                labels.append("Final")
            
            # Stack and display
            if images:
                combined = stack_images(images, labels)
                cv.imshow("Processing Pipeline", combined)
            
            # Handle key presses
            key = cv.waitKey(33)
            if key & 0xFF == ord('q'):
                break
            elif key & 0xFF == ord(' '):
                cv.waitKey(0)
            elif key & 0xFF == ord('p'):
                print("\n=== Current Parameters ===")
                for k, v in p.items():
                    print(f"{k}: {v}")
                print("========================\n")
        
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
    
    print("Restarting bag playback...")

cv.destroyAllWindows()