#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
import threading
from scipy.spatial.transform import Rotation

class WebcamArucoNode(Node):
    def __init__(self):
        super().__init__('webcam_aruco')
        
        self.get_logger().info("Starting webcam ArUco detector for marker 0")
        
        # ArUco setup 
        self.aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_1000)
        self.aruco_params = cv2.aruco.DetectorParameters_create()
        
        self.marker_length = 0.1  # 10cm
        self.marker_id = 0
        
        self.tf_broadcaster = TransformBroadcaster(self)
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Camera intrinsics (adjust for your webcam)
        self.camera_matrix = np.array([
            [500, 0, 320],
            [0, 500, 240],
            [0, 0, 1]
        ], dtype=np.float32)
        self.dist_coeffs = np.zeros((4, 1))
        
        self.running = True
        self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
        self.detection_thread.start()

    def detection_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # Detect markers (OLDER API)
            corners, ids, rejected = cv2.aruco.detectMarkers(
                frame, self.aruco_dict, parameters=self.aruco_params)
            
            output_image = frame.copy()
            
            if ids is not None and self.marker_id in ids:
                index = np.where(ids == self.marker_id)[0][0]
                
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    [corners[index]],
                    self.marker_length,
                    self.camera_matrix,
                    self.dist_coeffs
                )
                
                # Create 4x4 transformation matrix
                T = np.eye(4)
                R, _ = cv2.Rodrigues(rvecs[0][0])
                T[0:3, 0:3] = R
                T[0:3, 3] = tvecs[0][0]
                
                # Publish TF
                transform = self._matrix_to_transform(T, self.marker_id)
                self.tf_broadcaster.sendTransform(transform)
                
                self.get_logger().info(f"Detected marker {self.marker_id}")
                
                # Draw on image
                cv2.aruco.drawDetectedMarkers(output_image, corners, ids)
                cv2.drawFrameAxes(output_image,
                                 self.camera_matrix,
                                 self.dist_coeffs,
                                 rvecs[0],
                                 tvecs[0],
                                 self.marker_length * 0.5)
            else:
                self.get_logger().debug("Marker 0 not detected")
            
            cv2.imshow('Webcam ArUco Detector - Marker 0', output_image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

    def _matrix_to_transform(self, T, marker_id):
        """Convert 4x4 transformation matrix to TransformStamped"""
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = "camera"
        transform.child_frame_id = f"aruco_marker_{marker_id}"
        
        # Translation
        transform.transform.translation.x = float(T[0, 3])
        transform.transform.translation.y = float(T[1, 3])
        transform.transform.translation.z = float(T[2, 3])
        
        # Rotation (extract from 4x4 matrix)
        rot = Rotation.from_matrix(T[0:3, 0:3])
        quat = rot.as_quat()  # [x, y, z, w]
        
        transform.transform.rotation.x = float(quat[0])
        transform.transform.rotation.y = float(quat[1])
        transform.transform.rotation.z = float(quat[2])
        transform.transform.rotation.w = float(quat[3])
        
        return transform

def main():
    rclpy.init()
    node = WebcamArucoNode()
    rclpy.spin(node)
    node.running = False
    rclpy.shutdown()

if __name__ == '__main__':
    main()