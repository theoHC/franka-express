import os
import numpy as np
import cv2 as cv
from mcap_ros2.reader import read_ros2_messages
from cv_bridge import CvBridge
from pathlib import Path
import time

pkg_dir = Path(__file__).resolve().parent
ws_dir = pkg_dir.parents[3]
bag_path = ws_dir / "recordings_part2" / "track_top_full_scene_two"/ "track_top_full_scene_two_0.mcap"
bag_path = ws_dir / "recordings_part2" / "track_top_full_scene_one"/ "track_top_full_scene_one_0.mcap"
bag_path = ws_dir / "recordings_part2" / "track_top_one"/ "track_top_one_0.mcap"

bridge = CvBridge()

cv.namedWindow("RGB", cv.WINDOW_NORMAL)
cv.namedWindow("Canny", cv.WINDOW_NORMAL)

last_timestamp = None
frame_count = 0

for msg_data in read_ros2_messages(str(bag_path)):
    topic = msg_data.channel.topic
    msg = msg_data.ros_msg
    timestamp = msg_data.log_time_ns
    
    if topic == "/camera/camera/color/image_raw":
        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        gray = cv.cvtColor(cv_img, cv.COLOR_BGR2GRAY)
        edges = cv.Canny(gray, 100, 200)
        
        # Show windows
        cv.imshow("RGB", cv_img)
        cv.imshow("Canny", edges)
        
        frame_count += 1
        print(f"Frame {frame_count}")
        
        # Added delay around 30fps
        key = cv.waitKey(33)  
        if key & 0xFF == ord('q'):
            break
        elif key & 0xFF == ord(' '):  # Space to pause
            cv.waitKey(0)  

print(f"Processed {frame_count} frames")
cv.destroyAllWindows()