import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2 as cv
import os
from pathlib import Path
from ultralytics import YOLO
import numpy as np
from message_filters import ApproximateTimeSynchronizer, Subscriber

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
        self.depth_sub = Subscriber(
            self,
            Image,
            '/camera/camera/aligned_depth_to_color/image_raw',
        )
        self.image_sub = Subscriber(
            self,
            Image,
            '/camera/camera/color/image_raw',
        )
        # Sync the topics
        self.ts = ApproximateTimeSynchronizer([self.depth_sub, self.image_sub],
                                              10,
                                              slop=.05)
        self.ts.registerCallback(self.image_callback)

        # Declare a ROS parameter for confidence threshold
        self.declare_parameter('confidence', 0.3)  # default 0.3
        self.confidence = self.get_parameter('confidence').get_parameter_value().double_value
        

    def image_callback(self, depth_img, color_img):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(color_img, desired_encoding="bgr8")
            # Only show detections with over 50% confidence
            results = self.model(cv_img, conf=self.confidence, verbose=False)
            # print(f'results 0 is {results[0]}')

            # Draw Bounding Boxes
            annotated_frame = results[0].plot()

            corners = results[0].obb.xyxyxyxy      # numpy array [4,2]

            Id_list = results[0].obb.cls # Ids of the cars in the image
            

            print(f'result is {Id_list[0]}')
            # print(f'annotated frame: {annotated_frame}')
            # names = results[0].names
            # print(f'Names are {names}')

            u = int(corners[:,0].mean())  # average x of 4 corners
            v = int(corners[:,1].mean())  # average y of 4 corners

            # print(f'center x: {u}, and center y: {v}')
            depth = self.bridge.imgmsg_to_cv2(depth_img, desired_encoding='passthrough')

            realcorners = results[0].obb.xyxyxyxy[0].cpu().numpy()       # numpy array [4,2]

            masked_depth = self.mask_depth_outside_box(depth, realcorners)

            depth_m = masked_depth.astype(np.float32) * 0.001  # mm → meters

            min_z = 0.1   # meters
            max_z = 0.60   # meters

            depth_clipped = np.clip(depth_m, min_z, max_z)

            depth_gray = cv.normalize(
            depth_clipped,
            None,
            alpha=0,
            beta=255,
            norm_type=cv.NORM_MINMAX
            )

            depth_gray = depth_gray.astype(np.uint8)

            # d_raw = depth[v, u]
            # if d_raw != 0:
            #     Z = d_raw / 1000
            #     print(f'depth is {Z}')
            #print(f'corners are {corners}')
            # print(f'annotated frames are {annotated_frame}')

            cv.imshow("Train Detector", annotated_frame)
            cv.imshow("Train Depth", depth_gray)
            cv.waitKey(1)
            
        except Exception as e:
            self.get_logger().error(f"Error processing frame: {e}")

    def mask_depth_outside_box(self, depth_img, corners, fill_value=0):
        """
        Masks everything outside a quadrilateral bounding box in a depth image.

        Parameters
        ----------
        depth_img : np.ndarray
            HxW depth image
        corners : list or np.ndarray
            Four (x, y) pixel coordinates defining the box
        fill_value : numeric
            Value to assign outside the box (default: 0)

        Returns
        -------
        masked_depth : np.ndarray
            Depth image with everything outside the box masked
        """

        # Ensure corners are int32 and correct shape for OpenCV
        pts = np.array(corners, dtype=np.int32).reshape((-1, 1, 2))

        # Create binary mask
        mask = np.zeros(depth_img.shape[:2], dtype=np.uint8)

        cv.fillPoly(mask, [pts], 255)

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (20, 20))
        dilated = cv.dilate(mask, kernel)

        # Apply mask
        masked_depth = depth_img.copy()
        masked_depth[dilated == 0] = fill_value

        return masked_depth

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