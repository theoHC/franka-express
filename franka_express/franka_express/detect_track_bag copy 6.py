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
bag_path = ws_dir / "data/track_data_real/track_data/track_data1" / "track_data1_0.mcap"

bridge = CvBridge()

cv.namedWindow("Processing Pipeline", cv.WINDOW_NORMAL)


def brightenImage(img, alpha=26, beta=0):
    return cv.convertScaleAbs(img, alpha=alpha/10, beta=beta)


def enhanceRails(img):
    # Convert to LAB color space
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    
    # Apply Contrast Limited Adaptive Histogram Equalization
    clahe = cv.createCLAHE(clipLimit=0.0, tileGridSize=(16, 16))
    l_clahe = clahe.apply(l)
    
    # Merge back and convert to BGR
    lab_clahe = cv.merge([l_clahe, a, b])
    enhanced = cv.cvtColor(lab_clahe, cv.COLOR_LAB2BGR)
    
    return enhanced


def inRangeFilter(img):
    lower_bound = np.array([0, 0, 155])
    upper_bound = np.array([255, 255, 250])
    
    return cv.inRange(img, lower_bound, upper_bound)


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
    labeled_images = []
    
    # Ensure all images are same height and convert grayscale to BGR
    target_height = images[0].shape[0]
    
    for img, label in zip(images, labels):
        # Resize to same height
        if img.shape[0] != target_height:
            aspect = img.shape[1] / img.shape[0]
            new_width = int(target_height * aspect)
            img = cv.resize(img, (new_width, target_height))
        
        # Convert grayscale to BGR for consistency
        if len(img.shape) == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        
        # Add label
        labeled = add_label(img, label)
        labeled_images.append(labeled)
    
    # Stack horizontally
    return np.hstack(labeled_images)


def cleanTrackLines(mask):
    """
    Clean up track line mask using morphological operations
    """
    # First close small gaps in lines
    kernel_h = cv.getStructuringElement(cv.MORPH_RECT, (20, 1))  # Horizontal kernel
    closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel_h)
    
    # Close vertical gaps with smaller kernel
    kernel_v = cv.getStructuringElement(cv.MORPH_RECT, (1, 4))
    closed = cv.morphologyEx(closed, cv.MORPH_CLOSE, kernel_v)
    
    # Remove noise
    kernel_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (6, 6))
    opened = cv.morphologyEx(closed, cv.MORPH_OPEN, kernel_open)
    
    # Light smoothing
    smoothed = cv.medianBlur(opened, 3)
    
    return smoothed


def extractTrackLines():
    pass
  

def thickenLines(img, thickness=2):
    """
    Thicken lines for better visibility
    """
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (thickness, thickness))
    return cv.dilate(img, kernel, iterations=1)


def createOverlay(original_img, mask, color=(0, 0, 255)):
    """
    Create overlay of mask on original image
    """
    overlay = original_img.copy()
    overlay[mask > 0] = color
    return overlay

while True: 
    for msg_data in read_ros2_messages(str(bag_path)):
        topic = msg_data.channel.topic
        msg = msg_data.ros_msg
        timestamp = msg_data.log_time_ns
        
        if topic == "/camera/camera/color/image_raw":
            cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            # Brighten image
            bright_img = brightenImage(cv_img)

            # Normalize
            normalize = cv.normalize(bright_img, dst=None, alpha=0, beta=255, norm_type=cv.NORM_MINMAX)

            # Enhance contrast
            enhanceTrack = enhanceRails(normalize)

            # Apply inRange mask to isolate white lines
            mask = inRangeFilter(enhanceTrack)

            # Thicken lines =
            thick_lines = thickenLines(mask, thickness=2)

            # Create overlay on original image
            overlay = createOverlay(cv_img, thick_lines, color=(0, 0, 255))

            # Prepare images for display
            images = [
                cv_img, 
                bright_img, 
                enhanceTrack, 
                mask, 
                thick_lines, 
                overlay
            ]
            labels = [
                "Original", 
                "Brightened", 
                "Enhanced", 
                "Mask", 
                "Thickened", 
                "Overlay"
            ]
            
            # Stack all images horizontally
            combined = stack_images(images, labels)
            
            # Display combined view
            cv.imshow("Processing Pipeline", combined)
            
            # Make close to 30fps
            key = cv.waitKey(33)  
            if key & 0xFF == ord('q'):
                break
            elif key & 0xFF == ord(' '):
                cv.waitKey(0)
        
        # Check if user pressed 'q' to exit outer loop
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Check if user pressed 'q' to exit outer loop
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
    
    print("Restarting bag playback...")  

cv.destroyAllWindows()