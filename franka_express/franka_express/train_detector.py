"""Train detection class file."""

from pathlib import Path

import cv2 as cv

from cv_bridge import CvBridge

from message_filters import ApproximateTimeSynchronizer, Subscriber

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)

from sensor_msgs.msg import Image

from ultralytics import YOLO


class TrainDetector(Node):
    """Python class for the Train Detector."""

    def __init__(self):
        """Initialize variables, services, and callbacks."""
        super().__init__('live_yolo_node')

        # Find current folder
        pkg_dir = Path(__file__).resolve().parent

        model_path = pkg_dir / 'models' / 'trains_and_controller.pt'

        self.get_logger().info(f'Loading YOLO model: {model_path}')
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
        self.confidence = self.get_parameter(
            'confidence'
        ).get_parameter_value().double_value

    def image_callback(self, depth_img, color_img):
        """Get the image and depth pixels from the realsense camera."""
        try:
            cv_img = self.bridge.imgmsg_to_cv2(
                color_img, desired_encoding='bgr8')
            # Only show detections with over 50% confidence
            results = self.model(cv_img, conf=self.confidence, verbose=False)
            # print(f'results 0 is {results[0]}')

            # Draw Bounding Boxes
            annotated_frame = results[0].plot()

            corners = results[0].obb.xyxyxyxy      # numpy array [4,2]

            Id_list = results[0].obb.cls  # Ids of the cars in the image

            print(f'result is {Id_list[0]}')
            # print(f'annotated frame: {annotated_frame}')
            # names = results[0].names
            # print(f'Names are {names}')

            u = int(corners[:, 0].mean())  # average x of 4 corners
            v = int(corners[:, 1].mean())  # average y of 4 corners

            # print(f'center x: {u}, and center y: {v}')
            depth = self.bridge.imgmsg_to_cv2(
                depth_img, desired_encoding='passthrough')

            realcorners = results[0].obb.xyxyxyxy[0].cpu().numpy()

            # CHANGE 1: Add self. to call class method
            masked_depth, edge, center_coords, rgb_with_center = (
                get_depth_center(depth, realcorners, cv_img)
            )
            # CHANGE 2: Extract the center coordinates
            car_cx, car_cy = center_coords

            # Overlay green edges onto annotated frame
            # thicken edges by dilation
            # increase size for thicker line
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
            # increase iterations for more thickness
            thick_edge = cv.dilate(edge, kernel, iterations=3)
            annotated_frame[thick_edge > 0] = [0, 255, 0]

            # CHANGE 3: Draw car top centroid on annotated frame
            if car_cx > 0 and car_cy > 0:
                cv.circle(
                    annotated_frame, (car_cx, car_cy), 8, (0, 0, 255), -1
                )
                cv.circle(
                    annotated_frame, (car_cx, car_cy), 10, (255, 255, 255), 2
                )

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
            # print(f'corners are {corners}')
            # print(f'annotated frames are {annotated_frame}')

            cv.imshow('Train Detector', annotated_frame)
            cv.imshow('Train Depth', depth_gray)
            cv.waitKey(1)
        except ValueError as e:
            self.get_logger().error(f'Error processing frame: {e}')


def get_depth_center(depth_img, corners, color_img=None, fill_value=0):
    """Mask everything outside a quadrilateral bounding box in a depth image.

    Parameters
    ----------
    depth_img : np.ndarray
        HxW depth image
    corners : list or np.ndarray
        Four (x, y) pixel coordinates defining the box
    color_img : np.ndarray, optional
        RGB image to draw center dot on
    fill_value : numeric
        Value to assign outside the box (default: 0)

    Returns
    -------
    masked_depth : np.ndarray
        Depth image with everything outside the box masked
    edge : np.ndarray
        Edge detection result
    center_coords : tuple
        (x, y) centroid coordinates of the car top contour
    color_img_with_center : np.ndarray
        RGB image with center dot drawn (if color_img provided)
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

    # Compute center of box from corners for initial depth calculation
    corners_xy = pts.reshape(-1, 2)
    cx = int(corners_xy[:, 0].mean())
    cy = int(corners_xy[:, 1].mean())

    # Find initial depth near the center
    h, w = masked_depth.shape[:2]
    center_depth = 0
    for r in (3, 7, 15, 25):
        x1 = max(cx - r, 0)
        x2 = min(cx + r + 1, w)
        y1 = max(cy - r, 0)
        y2 = min(cy + r + 1, h)
        window = masked_depth[y1:y2, x1:x2].astype(np.int64).ravel()
        nonzero = window[window > 0]
        if nonzero.size > 0:
            center_depth = int(np.median(nonzero))
            break
    else:
        if 0 <= cy < h and 0 <= cx < w:
            center_depth = int(masked_depth[cy, cx])
        else:
            center_depth = 0

    # Filter depth to focus on car top (narrow range)
    min_d = max(center_depth - 40, 0)  # Narrower range for car top
    max_d = center_depth + 20
    
    range_mask = (masked_depth >= min_d) & (masked_depth <= max_d)
    hsv_filter = (range_mask.astype(np.uint8) * 255)
    masked_depth[hsv_filter == 0] = 0

    # Convert to uint8 for Canny
    depth_uint8 = cv.normalize(
        masked_depth, None, 0, 255, cv.NORM_MINMAX
    ).astype(np.uint8)
    edge = cv.Canny(depth_uint8, 50, 150)
    edge[dilated == 0] = 0

    # Dilate edges to connect nearby features
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    thick_edge = cv.dilate(edge, kernel, iterations=2)

    # Find contours in the depth-filtered area
    contours, _ = cv.findContours(
        thick_edge, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    # Initialize variables
    car_centroid_x, car_centroid_y = 0, 0
    car_top_mask = np.zeros_like(depth_img, dtype=np.uint8)

    if len(contours) > 0:
        # Find the largest contour (likely the car top)
        largest_contour = max(contours, key=cv.contourArea)

        # Filter by contour area to avoid small noise
        if cv.contourArea(largest_contour) > 400:
            # Calculate centroid of the car top contour
            M = cv.moments(largest_contour)
            if M['m00'] != 0:
                car_centroid_x = int(M['m10'] / M['m00'])
                car_centroid_y = int(M['m01'] / M['m00'])

            # Create a mask of just the car top
            cv.drawContours(
                car_top_mask, [largest_contour], -1, 255, cv.FILLED
            )

            # Apply the car top mask to the depth image
            masked_depth = np.where(car_top_mask == 255, depth_img, 0)

    # Prepare visualization image (without bounding box)
    if len(contours) > 0:
        # Create a clean visualization with just the car top
        viz_image = np.zeros((h, w, 3), dtype=np.uint8)

        # Draw filled contour of car top
        cv.drawContours(viz_image,
                        [largest_contour],
                        -1, (0, 255, 0), cv.FILLED)

        # Draw contour outline
        cv.drawContours(viz_image, [largest_contour], -1, (0, 0, 255), 2)

        # Draw centroid point
        if car_centroid_x > 0 and car_centroid_y > 0:
            cv.circle(
                viz_image,
                (car_centroid_x, car_centroid_y),
                10,
                (255, 0, 0),
                -1
            )
            cv.circle(
                viz_image,
                (car_centroid_x, car_centroid_y), 12, (255, 255, 255), 2
            )

            # Label coordinates
            cv.putText(viz_image,
                       f'({car_centroid_x}, {car_centroid_y})',
                       (car_centroid_x + 15, car_centroid_y - 15),
                       cv.FONT_HERSHEY_SIMPLEX,
                       0.6,
                       (255, 255, 255),
                       2,
                       cv.LINE_AA)

        cv.imshow('Car Top Only', viz_image)

    # Draw center dot on RGB image if provided
    if color_img is not None and car_centroid_x > 0 and car_centroid_y > 0:
        # Create a copy to avoid modifying original
        color_with_center = color_img.copy()

        # Draw a prominent center dot
        cv.circle(
            color_with_center,
            (car_centroid_x, car_centroid_y),
            12,
            (0, 0, 255),
            -1
        )  # Red center
        cv.circle(
            color_with_center,
            (car_centroid_x, car_centroid_y),
            14,
            (255, 255, 255),
            2
        )  # White outline

        # Add coordinate label
        cv.putText(color_with_center,
                   f'({car_centroid_x}, {car_centroid_y})',
                   (car_centroid_x + 20, car_centroid_y - 20),
                   cv.FONT_HERSHEY_SIMPLEX,
                   0.7,
                   (255, 255, 255),
                   2,
                   cv.LINE_AA)

        # Show the RGB image with center
        cv.imshow('RGB with Center', color_with_center)

        return (masked_depth,
                edge,
                (car_centroid_x, car_centroid_y), color_with_center)

    return masked_depth, edge, (car_centroid_x, car_centroid_y), None


def main(args=None):
    """Start the main loop."""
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
