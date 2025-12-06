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



def line(p1, p2):
    A = (p1[1] - p2[1])
    B = (p2[0] - p1[0])
    C = (p1[0]*p2[1] - p2[0]*p1[1])
    return A, B, -C

def intersection(L1, L2):
    D  = L1[0] * L2[1] - L1[1] * L2[0]
    Dx = L1[2] * L2[1] - L1[1] * L2[2]
    Dy = L1[0] * L2[2] - L1[2] * L2[0]
    if D != 0:
        x = Dx / D
        y = Dy / D
        return int(x), int(y)
    
def skeletonize(img):
    """Return morphological skeleton of a binary image.
       Works on all OpenCV versions."""
    img = img.copy()
    img = cv.threshold(img, 127, 255, cv.THRESH_BINARY)[1]

    skeleton = np.zeros_like(img)
    kernel = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))

    while True:
        eroded = cv.erode(img, kernel)
        opened = cv.dilate(eroded, kernel)
        temp = cv.subtract(img, opened)
        skeleton = cv.bitwise_or(skeleton, temp)
        img = eroded.copy()

        if cv.countNonZero(img) == 0:
            break

    return skeleton

def detect(image):

    img = cv.normalize(image, None, 0, 255, cv.NORM_MINMAX)

    lower = np.array([0, 0, 0])
    upper = np.array([101, 124, 67])
    mask = cv.inRange(img, lower, upper)

    # Smooth, then threshold ---
    thin = cv.blur(mask, (7, 7))
    _, thin = cv.threshold(thin, 200, 255, cv.THRESH_BINARY)

    # Skeletonize 
    thin = skeletonize(thin)

    cv.imshow("Output", thin)

    # -Contours
    cnts = cv.findContours(thin, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    if len(cnts) == 0:
        return image

    c = max(cnts, key=cv.contourArea)

    # Extreme points ---
    left   = tuple(c[c[:, :, 0].argmin()][0])
    right  = tuple(c[c[:, :, 0].argmax()][0])
    top    = tuple(c[c[:, :, 1].argmin()][0])
    bottom = tuple(c[c[:, :, 1].argmax()][0])

    # Draw line left->right
    cv.line(image, left, right, (0, 0, 255), 2)

    # Intersection logic
    l1 = line(left, right)
    l2 = line((bottom[0], top[1]), bottom)
    inter = intersection(l1, l2)

    if inter is not None:
        cv.line(image, inter, bottom, (255, 255, 0), 2)

    # Draw contour
    cv.drawContours(image, [c], -1, (36, 255, 12), 2)

    return image

for msg_data in read_ros2_messages(str(bag_path)):
    topic = msg_data.channel.topic
    msg = msg_data.ros_msg
    timestamp = msg_data.log_time_ns
    
    if topic == "/camera/camera/color/image_raw":
        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")


        output = detect(cv_img)



        cv.imshow("Output", output)


        # show correct images
        cv.imshow("RGB", cv_img)


        # cv.imshow("edges", edges)
        cv.waitKey(1)

        
        # Added delay around 30fps
        key = cv.waitKey(33)  
        if key & 0xFF == ord('q'):
            break
        elif key & 0xFF == ord(' '):  # Space to pause
            cv.waitKey(0)  

cv.destroyAllWindows()