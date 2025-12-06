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


def applyDialation(img):
    # Parameters from your GUI
    element_type = 0            # 0 = RECT, 1 = CROSS, 2 = ELLIPSE
    n = 0                       # kernel slider position
    kernel_size = 2*n + 1       # size = 1

    # Map element id to OpenCV shape
    shape_map = {
        0: cv.MORPH_RECT,
        1: cv.MORPH_CROSS,
        2: cv.MORPH_ELLIPSE
    }

    # Create structuring element
    element = cv.getStructuringElement(
        shape_map[element_type],
        (kernel_size, kernel_size),
        (n, n)
    )

    # Perform dilation
    return cv.dilate(img, element)


def applyErosion(img, n=0, element_type=0, iterations=1):
    # kernel size controlled by slider "n"
    kernel_size = 2*n + 1

    shape_map = {
        0: cv.MORPH_RECT,
        1: cv.MORPH_CROSS,
        2: cv.MORPH_ELLIPSE
    }

    element = cv.getStructuringElement(
        shape_map[element_type],
        (kernel_size, kernel_size),
        (n, n)
    )

    # Apply erosion repeatedly
    return cv.erode(img, element, iterations=iterations)



def boxFilter(img):
    # Kernel size from your screenshot
    ksize = (1, 3)

    # Box filter 
    return cv.boxFilter(
        img,
        ddepth=-1,        
        ksize=ksize,
        anchor=(-1, -1),   
        normalize=True,  
        borderType=cv.BORDER_DEFAULT
    )


def cannyFilter(img):
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    else:
        gray = img
    return cv.Canny(gray, threshold1=244, threshold2=0, L2gradient=True)


def inRangeFilter(img):
    lower_bound = np.array([0, 0, 155])
    upper_bound = np.array([255, 255, 250])
    
    return cv.inRange(img, lower_bound, upper_bound)

#### Citation AI
def add_label(img, text):
    """Add a label to the top of an image"""
    labeled = img.copy()
    if len(labeled.shape) == 2:
        labeled = cv.cvtColor(labeled, cv.COLOR_GRAY2BGR)
    
    # Add white background for text
    cv.rectangle(labeled, (0, 0), (labeled.shape[1], 30), (255, 255, 255), -1)
    cv.putText(labeled, text, (10, 20), cv.FONT_HERSHEY_DUPLEX, 1, (0, 0, 0), 1)
    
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


def brightenImage(img, alpha=26, beta=0):
    return cv.convertScaleAbs(img, alpha=alpha/10, beta=beta)


def enhanceRails(img):
    # Convert to LAB color space
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    l, a, b = cv.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
    clahe = cv.createCLAHE(clipLimit=0.0, tileGridSize=(16, 16))  # Clip is 000/100 = 0.0
    l_clahe = clahe.apply(l)
    
    # Merge back and convert to BGR
    lab_clahe = cv.merge([l_clahe, a, b])
    enhanced = cv.cvtColor(lab_clahe, cv.COLOR_LAB2BGR)
    
    return enhanced
###### End Citation


while True:  # Loop forever
    for msg_data in read_ros2_messages(str(bag_path)):
        topic = msg_data.channel.topic
        msg = msg_data.ros_msg
        timestamp = msg_data.log_time_ns
        
        if topic == "/camera/camera/color/image_raw":
            cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            bright_img = brightenImage(cv_img)

            # Normalize
            normalize = cv.normalize(bright_img, dst=None, alpha=0, beta=255, norm_type=cv.NORM_MINMAX)


            enhanceTrack = enhanceRails(normalize)

            # # Apply Canny filter
           # mask = cannyFilter(normalize)

            # # Apply inRange mask
            mask = inRangeFilter(enhanceTrack)

            # Find contours and draw
            contours, hierarchy = cv.findContours(
                mask,
                mode=cv.RETR_CCOMP,
                method=cv.CHAIN_APPROX_NONE
            )

            # Create output image for contours
            contour_img = cv_img.copy()
            for ct in contours:
                if 0 < len(ct) < 10000 and 0 < cv.contourArea(ct) < 10000:  # Min area=0, Max area=10000
                    epsilon = 0.04 * cv.arcLength(ct, True)  # Correct: 04/50 = 0.04
                    approx = cv.approxPolyDP(ct, epsilon=epsilon, closed=True)
                    cv.polylines(contour_img, [approx], isClosed=True, color=(0, 0, 255), thickness=2)

            gray = cv.cvtColor(contour_img, cv.COLOR_BGR2GRAY)

            denoised = cv.medianBlur(gray, 5)

            bilateral = cv.bilateralFilter(denoised, 9, 75, 75)

            # Threshold
            _, clean = cv.threshold(bilateral, 127, 255, cv.THRESH_BINARY)


            # Thicken lines
            thick_lines = cv.dilate(contour_img, cv.getStructuringElement(cv.MORPH_RECT, (1, 1)), iterations=6)

            # Brighten lines
            bright_lines = cv.convertScaleAbs(thick_lines, alpha=1.5, beta=50)
            
            # Prepare images for display
            images = [cv_img, bright_img, normalize, enhanceTrack, mask, contour_img, clean, bright_lines]
            labels = ["Original", "Bright Img", "Normalized", "enhanceTrack" "InRange Mask", "Contours", "clean", "brightlines"]
            
            # Stack all images horizontally
            combined = stack_images(images, labels)
            
            # Display combined view
            cv.imshow("Processing Pipeline", combined)
            
            # Added delay around 30fps
            key = cv.waitKey(33)  
            if key & 0xFF == ord('q'):
                break
            elif key & 0xFF == ord(' '):  # Space to pause
                cv.waitKey(0)
        
        # Check if user pressed 'q' to exit outer loop
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Check if user pressed 'q' to exit outer loop
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
    
    print("Restarting bag playback...")  

cv.destroyAllWindows()