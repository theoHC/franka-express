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
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

class TrainDetector(Node):
    def __init__(self):
        super().__init__('live_yolo_node')
        
        # Find current folder
        pkg_dir = Path(__file__).resolve().parent
        
        model_path = pkg_dir / "models" / "trains_and_controller.pt"
        
        self.get_logger().info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(str(model_path))
        self.bridge = CvBridge()

        # QoS for color (BEST_EFFORT)
        color_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # QoS for aligned depth (RELIABLE + TRANSIENT_LOCAL)
        depth_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )


        # Subscribe to camera topic
        self.depth_sub = Subscriber(
            self,
            Image,
            '/camera/camera/aligned_depth_to_color/image_raw',
            qos_profile=depth_qos
        )
        self.image_sub = Subscriber(
            self,
            Image,
            '/camera/camera/color/image_raw',
            qos_profile=color_qos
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

            masked_depth, edge , center = self.mask_depth_outside_box(depth, realcorners)

            # Overlay green edges onto annotated frame
            # thicken edges by dilation
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))  # increase size for thicker line
            thick_edge = cv.dilate(edge, kernel, iterations=3)             # increase iterations for more thickness
            annotated_frame[thick_edge > 0] = [0, 255, 0]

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

        # Increased dilation
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (90, 90))
        dilated = cv.dilate(mask, kernel)

        # Keep RAW depth INSIDE dilated area, zero outside
        masked_depth = depth_img.copy()
        masked_depth[dilated == 0] = fill_value

        hsv_filter = cv.inRange(masked_depth, 200, 240)

        # Compute center of box from corners
        corners_xy = pts.reshape(-1, 2)
        cx = int(corners_xy[:, 0].mean())
        cy = int(corners_xy[:, 1].mean())

        # find a non-zero center depth: median in a growing neighborhood
        h, w = masked_depth.shape[:2]
        center_depth = 0
        for r in (3, 7, 15, 25):  # try increasing radii until we find non-zero depths
            x1 = max(cx - r, 0); x2 = min(cx + r + 1, w)
            y1 = max(cy - r, 0); y2 = min(cy + r + 1, h)
            window = masked_depth[y1:y2, x1:x2].astype(np.int64).ravel()
            nonzero = window[window > 0]
            if nonzero.size > 0:
                center_depth = int(np.median(nonzero))
            break
        else:
            # fallback: use the direct center pixel if within bounds
            if 0 <= cy < h and 0 <= cx < w:
                center_depth = int(masked_depth[cy, cx])
            else:
                center_depth = 0

        # Define min/max as 20 units below/above the center depth (assumes same units as depth_img, e.g., mm)
        min_d = max(center_depth - 20, 0)
        max_d = center_depth + 20

        # Create binary mask of pixels inside the depth range and keep only those
        range_mask = (masked_depth >= min_d) & (masked_depth <= max_d)
        hsv_filter = (range_mask.astype(np.uint8) * 255)
        masked_depth[hsv_filter == 0] = 0

        # Convert RAW depth (within boundary) to uint8 for Canny
        depth_uint8 = cv.normalize(masked_depth, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        edge = cv.Canny(depth_uint8, 50, 150)  # Lower thresholds to catch more edges
        
        # Only keep edges within the dilated boundary
        edge[dilated == 0] = 0

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))  # increase size for thicker line
        thick_edge = cv.dilate(edge, kernel, iterations=3)       
        
        # Colorize edges (green)
        edge_colored = cv.cvtColor(thick_edge, cv.COLOR_GRAY2BGR)
        edge_colored[edge > 0] = [0, 255, 0]

        contours = cv.findContours(thick_edge, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]

        sortedContours = sorted(contours, key=lambda c: cv.boundingRect(c)[0], reverse=True)

        for cnt in sortedContours:
            if cv.contourArea(cnt) < 1000:
                continue
            else:
                cv.drawContours(edge_colored, [cnt], -1, (0, 0, 255), 2)  # Red contours

                # fill and mark the largest contour, draw its centroid
                largest_cnt = max(sortedContours, key=cv.contourArea)
                if np.array_equal(cnt, largest_cnt):
                    # semi-transparent fill (green)
                    overlay = edge_colored.copy()
                    cv.drawContours(overlay, [cnt], -1, (0, 255, 0), thickness=cv.FILLED)
                    cv.addWeighted(overlay, 0.4, edge_colored, 0.6, 0, edge_colored)

                    # compute centroid
                    M = cv.moments(cnt)
                    if M.get('m00', 0) != 0:
                        cx = int(M['m10'] / M['m00'])
                        cy = int(M['m01'] / M['m00'])

                        # draw centroid marker and a small circle
                        cv.drawMarker(edge_colored, (cx, cy), (255, 255, 255), markerType=cv.MARKER_CROSS, markerSize=18, thickness=2)
                        cv.circle(edge_colored, (cx, cy), 6, (255, 0, 0), -1)

                        # label coordinates
                        cv.putText(edge_colored, f"{cx},{cy}", (cx + 10, cy - 10),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv.LINE_AA)


        cv.imshow("Depth Mask Edges", edge_colored)

        return masked_depth, edge, (cx,cy)
    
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