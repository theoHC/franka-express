import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2 as cv
import os
from pathlib import Path
from ultralytics import YOLO
from scipy.spatial.transform import Rotation as R
from tf2_ros import Buffer, TransformListener
from franka_express import mapper
import math
from motion_planning.motionplanninginterface import MotionPlanningInterface


class TrainDetector(Node):
    def __init__(self):
        super().__init__('live_yolo_node')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.interface = MotionPlanningInterface(
            node=self,
            eename='fer_hand_tcp',
            groupname='fer_arm',
            basename='base',
            accel_factor=0.1,
            vel_factor=0.065,
            max_cart_speed=0.2,
        )
        
        # Find current folder
        pkg_dir = Path(__file__).resolve().parent
        
        model_path = pkg_dir / "models" / "trains_and_controller.pt"

        self.mapper = mapper.Mapper(self, self.interface)
        
        self.get_logger().info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(str(model_path))
        self.bridge = CvBridge()

        # Subscribe to camera topic
        self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.image_callback,
            10
        )

        self.confidence = 0.4


    def image_callback(self, msg):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            # Only show detections with over 50% confidence
            results = self.model(cv_img, conf=self.confidence, verbose=False)

            # Check if there are any detections first
            if results[0].obb is None or len(results[0].obb) == 0:
                annotated_frame = results[0].plot()
                cv.imshow("Train Detector", annotated_frame)
                cv.waitKey(1)
                return

            centerslist = self.mapper.QuatFromLongEdge(results)

            if not centerslist:  # Empty list check
                return

            # centerslist is a list of [center_x, center_y, quat] for each detection
            # Get the first detection's data
            center_x, center_y, quat = centerslist[0]
     
            # Draw Bounding Boxes
            annotated_frame = results[0].plot()
            Id_list = results[0].obb.cls  # Ids of the cars in the image

            print(f'result is {Id_list[0]}')

            print(f'center x: {center_x}, and center y: {center_y}')


            cv.imshow("Train Detector", annotated_frame)
            cv.waitKey(1)

        except Exception as e:
            self.get_logger().error(f"Error processing frame: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = TrainDetector()
    
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv.destroyAllWindows()

if __name__ == '__main__':
    main()