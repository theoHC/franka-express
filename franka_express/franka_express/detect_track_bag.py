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


# ----- Kernel X (size = 6) -----
kernelX = np.array([
    0.0, 0.0, 2.2, 0.0, 1.0, 0.0
], dtype=np.float32)

# ----- Kernel Y (size = 38) -----
kernelY = np.array([
    1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
], dtype=np.float32)

# Anchor = -1 means center automatically chosen
anchor = -1

# Delta shown in UI: -201
delta = -201

# Border type
border = cv.BORDER_REPLICATE


for msg_data in read_ros2_messages(str(bag_path)):
    topic = msg_data.channel.topic
    msg = msg_data.ros_msg
    timestamp = msg_data.log_time_ns
    
    if topic == "/camera/camera/color/image_raw":
        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")


        normalize = cv.normalize(cv_img, dst=None, alpha=244500, norm_type=NORM_L2)

        hsv_lower_bound = np.array([0, 0, 0])
        hsv_upper_bound = np.array([101, 124, 67])
        #mask = cv.inRangeHSV(denoise, hsv_lower_bound, hsv_upper_bound,)

        # --- 1. DENOISE FIRST ---
        denoise = cv.fastNlMeansDenoisingColored(
            normalize, None, h=20, hColor=25,
            templateWindowSize=15,
            searchWindowSize=2
        )

        # --- 2. THRESHOLD / MASK ---
        lower_bound = np.array([0, 0, 0])
        upper_bound = np.array([101, 124, 67])
        mask = cv.inRange(denoise, lower_bound, upper_bound)

        # OPTIONAL: visualize mask
        # cv.imshow("mask", mask)

        # --- 3. FIND CONTOURS ON MASK (NOT on color image!) ---
        contours, hierarchy = cv.findContours(
            mask,
            mode=cv.RETR_CCOMP,
            method=cv.CHAIN_APPROX_NONE
        )
        for ct in contours:
            if len(ct) > 0 and len(ct) < 3000:
               cv.drawContours(cv_img, ct, -1, (0, 255, 0), 2)




        # cv.approxPolyDP(curve, epsilon, closed[, approxCurve])

        # gray = cv.cvtColor(cv_img, cv.COLOR_BGR2GRAY)
        # blur = cv.GaussianBlur(gray, (5,5), 0)

        # edges = cv.Canny(blur, 50, 150)

        # kernel = np.ones((3,3), np.uint8)
        # edges = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

        # contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        

        # clean = np.zeros_like(edges)

        # accepted = cv.cvtColor(clean, cv.COLOR_GRAY2BGR)

        # for cnt in contours:
        #     if cv.contourArea(cnt) > 1500:
        #         M = cv.moments(cnt)
        #         # Calculate centroid (cx, cy)
        #         if M['m00'] != 0: # Avoid division by zero
        #             cx = int(M['m10'] / M['m00'])
        #             cy = int(M['m01'] / M['m00'])

        #         cv.circle(accepted, (cx, cy), 5, (0, 0, 255), -1) # Red circle
        #         cv.drawContours(accepted, [cnt], -1, (0,255,0), 2)


        cv.imshow("In Range", normalize)

        # cv.imshow("In Range", mask)

        # show correct images
        cv.imshow("RGB", cv_img)


        # cv.imshow("edges", edges)
        cv.waitKey(1)




        
        # frame_count += 1
        # print(f"Frame {frame_count}")
        
        # Added delay around 30fps
        key = cv.waitKey(33)  
        if key & 0xFF == ord('q'):
            break
        elif key & 0xFF == ord(' '):  # Space to pause
            cv.waitKey(0)  

cv.destroyAllWindows()