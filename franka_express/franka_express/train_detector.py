import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2 as cv
import os
from pathlib import Path
from ultralytics import YOLO

class TrainDetector(Node):
    def __init__(self):
        super().__init__('live_yolo_node')
        
        # Find current folder
        pkg_dir = Path(__file__).resolve().parent
        
        model_path = pkg_dir / "models" / "trains_obb_augmented.pt"
        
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

        # Declare a ROS parameter for confidence threshold
        self.declare_parameter('confidence', 0.3)  # default 0.3
        self.confidence = self.get_parameter('confidence').get_parameter_value().double_value
        

    def image_callback(self, msg):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            
            # Only show detections with over 50% confidence
            results = self.model(cv_img, conf=self.confidence, verbose=False)
            print()
            # Draw Bounding Boxes
            annotated_frame = results[0].plot()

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