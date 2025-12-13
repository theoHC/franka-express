"""Process bags Class."""

import cv2

from cv_bridge import CvBridge

from mcap_ros2.reader import read_ros2_messages

bridge = CvBridge()
bag_path = 'my_bag.mcap'
output_dir = 'images/'

i = 0
for topic, msg, timestamp in read_ros2_messages(bag_path):
    if topic == '/camera/color/image_raw':
        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        cv2.imwrite(f'{output_dir}/{i:06d}.jpg', cv_img)
        i += 1

print('Done')
