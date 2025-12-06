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

cv.namedWindow("RGB", cv.WINDOW_NORMAL)
cv.namedWindow("Track Detection", cv.WINDOW_NORMAL)

def canny_edge(image):
    """Apply Canny edge detection"""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    edges = cv.Canny(blur, 50, 150)
    return edges

def region_of_interest(image):
    """Define region of interest for railroad tracks"""
    height = image.shape[0]
    width = image.shape[1]
    # Adjust polygon for railroad tracks (typically centered)
    polygons = np.array([
        [(int(width*0.1), height), (int(width*0.9), height), 
         (int(width*0.7), int(height*0.4)), (int(width*0.3), int(height*0.4))]
    ], dtype=np.int32)
    mask = np.zeros_like(image)
    cv.fillPoly(mask, polygons, 255)
    masked_image = cv.bitwise_and(image, mask)
    return masked_image

def detect_parallel_tracks(image, lines):
    """Separate left and right rails"""
    if lines is None:
        return None, None
    
    height = image.shape[0]
    width = image.shape[1]
    center_x = width // 2
    
    left_lines = []
    right_lines = []
    
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        # Calculate the average x position
        avg_x = (x1 + x2) / 2
        
        if avg_x < center_x:
            left_lines.append(line)
        else:
            right_lines.append(line)
    
    return left_lines, right_lines

def fit_polynomial_line(image, lines, degree=2):
    """Fit a polynomial curve to the detected lines"""
    if not lines or len(lines) == 0:
        return None
    
    # Extract all points from the lines
    x_points = []
    y_points = []
    
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        x_points.extend([x1, x2])
        y_points.extend([y1, y2])
    
    if len(x_points) < 3:
        return None
    
    # Fit polynomial (x as function of y for vertical-ish lines)
    try:
        coefficients = np.polyfit(y_points, x_points, degree)
        
        # Generate smooth curve points
        height = image.shape[0]
        y_range = np.linspace(min(y_points), height, 100)
        x_range = np.polyval(coefficients, y_range)
        
        # Create line segments from the curve
        curve_points = np.column_stack((x_range, y_range)).astype(np.int32)
        return curve_points
    except:
        return None

def calculate_center_line(left_curve, right_curve):
    """Calculate the center line between two parallel curves"""
    if left_curve is None or right_curve is None:
        return None
    
    # Interpolate to ensure same number of points
    min_len = min(len(left_curve), len(right_curve))
    left_curve = left_curve[:min_len]
    right_curve = right_curve[:min_len]
    
    # Calculate midpoint for each pair of points
    center_curve = ((left_curve + right_curve) / 2).astype(np.int32)
    return center_curve

def draw_curved_line(image, curve_points, color=(0, 255, 0), thickness=3):
    """Draw a smooth curved line"""
    line_image = np.zeros_like(image)
    if curve_points is not None and len(curve_points) > 1:
        cv.polylines(line_image, [curve_points], False, color, thickness)
    return line_image

# Main processing loop
for msg_data in read_ros2_messages(str(bag_path)):
    topic = msg_data.channel.topic
    msg = msg_data.ros_msg
    timestamp = msg_data.log_time_ns
    
    if topic == "/camera/camera/color/image_raw":
        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        
        track_img = np.copy(cv_img)
        
        # Edge detection
        canny_image = canny_edge(track_img)
        cropped_image = region_of_interest(canny_image)
        
        # Detect lines using Hough transform
        lines = cv.HoughLinesP(cropped_image, 2, np.pi/180, 100, 
                               np.array([]), minLineLength=40, maxLineGap=5)
        
        # Create output image
        output_image = track_img.copy()
        
        if lines is not None:
            # Separate left and right rails
            left_lines, right_lines = detect_parallel_tracks(track_img, lines)
            
            # Fit polynomial curves to each rail
            left_curve = fit_polynomial_line(track_img, left_lines, degree=2)
            right_curve = fit_polynomial_line(track_img, right_lines, degree=2)
            
            # Calculate center line
            center_curve = calculate_center_line(left_curve, right_curve)
            
            # Draw the rails and center line
            line_image = np.zeros_like(track_img)
            
            # Draw left rail (blue)
            if left_curve is not None:
                left_img = draw_curved_line(track_img, left_curve, (255, 0, 0), 2)
                line_image = cv.addWeighted(line_image, 1, left_img, 1, 0)
            
            # Draw right rail (blue)
            if right_curve is not None:
                right_img = draw_curved_line(track_img, right_curve, (255, 0, 0), 2)
                line_image = cv.addWeighted(line_image, 1, right_img, 1, 0)
            
            # Draw center line (green, thicker)
            if center_curve is not None:
                center_img = draw_curved_line(track_img, center_curve, (0, 255, 0), 4)
                line_image = cv.addWeighted(line_image, 1, center_img, 1, 0)
            
            # Combine with original frame
            output_image = cv.addWeighted(track_img, 0.8, line_image, 1, 1)
        
        # Show original and processed images
        cv.imshow("RGB", cv_img)
        cv.imshow("Track Detection", output_image)
        
        # Added delay around 30fps
        key = cv.waitKey(33)
        
        if key & 0xFF == ord('q'):
            break
        elif key & 0xFF == ord(' '):  # Space to pause
            cv.waitKey(0)

cv.destroyAllWindows()