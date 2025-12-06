import numpy as np
import cv2 as cv
from cv_bridge import CvBridge
from mcap_ros2.reader import read_ros2_messages
from pathlib import Path

pkg_dir = Path(__file__).resolve().parent
ws_dir = pkg_dir.parents[3]
bag_path = ws_dir / "data/track_data_real/track_data/track_data1" / "track_data1_0.mcap"

bridge = CvBridge()
cv.namedWindow("Track Detection", cv.WINDOW_NORMAL)

cv.createTrackbar("Dark Thresh", "Track Detection", 100, 150, lambda x: None)


def skeletonize(img):
    """Pure OpenCV skeletonization - Zhang-Suen algorithm."""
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


def get_track_skeleton(img, dark_thresh):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray, (5, 5), 0)
    
    _, dark_mask = cv.threshold(blurred, dark_thresh, 255, cv.THRESH_BINARY_INV)
    
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
    dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_CLOSE, kernel)
    dark_mask = cv.morphologyEx(dark_mask, cv.MORPH_OPEN, kernel)
    
    dist = cv.distanceTransform(dark_mask, cv.DIST_L2, 5)
    dist_norm = cv.normalize(dist, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    
    _, ridge = cv.threshold(dist_norm, 0.5 * dist_norm.max(), 255, cv.THRESH_BINARY)
    
    skeleton = skeletonize(ridge)
    
    return dark_mask, dist_norm, skeleton


def add_label(img, text):
    if len(img.shape) == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    labeled = img.copy()
    cv.rectangle(labeled, (0, 0), (labeled.shape[1], 30), (255, 255, 255), -1)
    cv.putText(labeled, text, (10, 22), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return labeled


for msg_data in read_ros2_messages(str(bag_path)):
    if msg_data.channel.topic == "/camera/camera/color/image_raw":
        cv_img = bridge.imgmsg_to_cv2(msg_data.ros_msg, desired_encoding="bgr8")
        
        dark_thresh = cv.getTrackbarPos("Dark Thresh", "Track Detection")
        dark_mask, dist, skeleton = get_track_skeleton(cv_img, dark_thresh)
        
        imgs = [
            add_label(cv_img, "Original"),
            add_label(dark_mask, "Dark Mask"),
            add_label(dist, "Distance"),
            add_label(skeleton, "Skeleton")
        ]
        combined = np.hstack(imgs)
        
        cv.imshow("Track Detection", combined)
        
        key = cv.waitKey(33)
        if key == ord('q'):
            break
        elif key == ord(' '):
            cv.waitKey(0)

cv.destroyAllWindows()