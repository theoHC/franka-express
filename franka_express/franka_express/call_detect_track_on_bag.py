"""Call detect track."""
from pathlib import Path

import cv2 as cv

from cv_bridge import CvBridge

from mcap_ros2.reader import read_ros2_messages

import numpy as np

from track_detector import TrackDetector


def main():
    """Run the main loop."""
    # Setup Paths
    pkg_dir = Path(__file__).resolve().parent
    ws_dir = pkg_dir.parents[3]
    bag_path = ws_dir (
        / 'data/track_data_real/track_data/trackscan/trackscan/trackscan_0.mcap'
    )

    # Initialize
    bridge = CvBridge()
    detector = TrackDetector()

    print(f'Reading from: {bag_path}')

    # Main Loop
    while True:
        reader = read_ros2_messages(str(bag_path))
        for msg_data in reader:
            if msg_data.channel.topic == '/camera/camera/color/image_raw':
                # Decode Ima
                cv_img = bridge.imgmsg_to_cv2(
                    msg_data.ros_msg, desired_encoding='bgr8'
                )
                poses = detector.detect_track(cv_img)

                detector.visualize(cv_img)

                # Print poses
                if len(poses) > 0:
                    avg_pos = np.mean(np.array(poses)[:, :2], axis=0)
                    print(f'Detected {len(poses)} poses. Avg Center: {avg_pos}')

                key = cv.waitKey(1)
                if key == ord('q'):
                    return


if __name__ == '__main__':
    main()
