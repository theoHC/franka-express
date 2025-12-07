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
        
        model_path = pkg_dir / "models" / "trains_and_controller.pt"
        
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
            # print(f'results 0 is {results[0]}')

            # Draw Bounding Boxes
            annotated_frame = results[0].plot()
            Id_list = results[0].obb.cls # Ids of the cars in the image
            

            print(f'result is {Id_list[0]}')
            # print(f'annotated frame: {annotated_frame}')
            names = results[0].names
            # print(f'Names are {names}')

            corners = results[0].obb.xyxyxyxy # Grabs a tensor of pixel coordinate positions
                                              # for the corners of the bounding box

            u = int(corners[:,0].mean())  # average x of 4 corners
            v = int(corners[:,1].mean())  # average y of 4 corners

            # print(f'center x: {u}, and center y: {v}')
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            # d_raw = depth[v, u]
            # if d_raw != 0:
            #     Z = d_raw / 1000
            #     print(f'depth is {Z}')
            #print(f'corners are {corners}')
            # print(f'annotated frames are {annotated_frame}')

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