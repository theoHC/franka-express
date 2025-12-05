"""Handle mapping stage."""
from enum import Enum, auto
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from tf2_geometry_msgs import do_transform_point
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from tf2_ros.transform_broadcaster import (
    TransformBroadcaster,
    TransformStamped,
)
from rclpy import spin_once
from geometry_msgs.msg import Point, Quaternion, Transform, Pose, PoseStamped, PointStamped
import numpy as np
from cv_bridge import CvBridge
import cv2 as cv
import os
from pathlib import Path
from ultralytics import YOLO
from sensor_msgs.msg import Image, CameraInfo
from message_filters import TimeSynchronizer, ApproximateTimeSynchronizer, Subscriber
import math
from tf_transformations import quaternion_from_euler
class State(Enum):
    Idle = auto(),
    Scan = auto(),
    Car = auto()

class Mapper:
    """Object for determining contents and arrangement of scene."""

    def __init__(self, node: Node, interface):
        """Initialize mapper."""
        self.node = node
        self.interface = interface
        self.tf_buffer = self.node.tf_buffer
        self.tf_broadcaster = TransformBroadcaster(node)
        # self.callback = MutuallyExclusiveCallbackGroup()
        # Load planning scene for the table
        self.node.declare_parameter('scene', '')
        self.delay_scene = self.node.create_timer(6.0, self.set_scene)
        self.bridge = CvBridge()

        self.detecting_trains = False # Set to true when we want to use the image pipeline
        self.train_cars_dict = {} # What will be sent to railer
        self.results_for_averaging = []
        # Declare a ROS parameter for confidence threshold
        self.node.declare_parameter('confidence', 0.75)  # default 0.3
        self.confidence = self.node.get_parameter('confidence').get_parameter_value().double_value

        # Find current folder
        pkg_dir = Path(__file__).resolve().parent
        
        model_path = pkg_dir / "models" / "trains_obb_augmented.pt"
        
        self.node.get_logger().info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(str(model_path))

        # self.node.create_subscription(
        #     Image,
        #     '/camera/camera/color/image_raw',
        #     self.image_callback,
        #     10
        # )
        # Create subs that will be piped into TimeSync
        self.depth_sub = Subscriber(
            node,
            Image,
            '/camera/camera/aligned_depth_to_color/image_raw',
        )
        self.image_sub = Subscriber(
            node,
            Image,
            '/camera/camera/color/image_raw',
        )
        self.color_sub = self.node.create_subscription(
            CameraInfo,
            '/camera/camera/color/camera_info',
            self.info_callback,
            10
        )
        # Sync the topics
        self.ts = ApproximateTimeSynchronizer([self.depth_sub, self.image_sub],
                                              10,
                                              slop=.05)
        self.ts.registerCallback(self.scan_scene)


        self.state = State.Idle
        #Dict from class to points in the Base frame
        self.objpointsbuffer = {}


    def set_scene(self):
        '''Delays creating the initial planning scene.'''
        self.scene_file = (
            self.node.get_parameter('scene').get_parameter_value().string_value
        )
        self.node.get_logger().info("Setting planning scene")
        self.interface.scene.LoadScene(scene=self.scene_file)
        self.delay_scene.cancel()

    async def arucomap(self, markerframes):
        """
        Find aruco-tagged train cars and track section.

        Track and train information will be pre-measured and assigned based on
        tag ID.

        Returns
        -------
        List of car info dicts:
        list car dicts
        String name of track frame
        Float length of track

        """
        # Testing
        # Command robot to move where it can see the entire scene
        # self.interface.planPathToPose()  # Need location
        # Aruco marker 6 is the track and 4 is the car
        car_dict_list = []
        
        tracklen = 0.22  # Meters

        for marker in markerframes:  # string in a list of strings
            track_frame = f'{markerframes[-1]}_frozen'
            self.node.get_logger().info(f'track frame is {track_frame}')
            # if marker != markerframes[-1]: # Last marker frame is a track frame, dont want that
            #     car_dict = self.node.genCarInfo(marker, 0.1, 0.017, 0.045, False)
            #     car_dict_list.append(car_dict)
            transformFound = False
            while transformFound is not True:
                try:
                    t: TransformStamped = self.tf_buffer.lookup_transform(
                        'fer_link0',
                        track_frame,
                        rclpy.time.Time(),
                        # timeout=rclpy.duration.Duration(seconds=1)
                    )

                    self.node.get_logger().info(f'x_pos is {t.transform.translation.x}')
                    self.node.get_logger().info(f'y_pos is {t.transform.translation.y}')
                    self.node.get_logger().info(f'z_pos is {t.transform.translation.z}')
                    self.node.get_logger().info(f'pitch is {t.transform.rotation.x}')
                    self.node.get_logger().info(f'roll is {t.transform.rotation.y}')
                    self.node.get_logger().info(f'yaw is {t.transform.rotation.z}')
                    t.header.frame_id = 'base'
                    t.header.stamp = self.node.get_clock().now().to_msg()
                    t.child_frame_id = f'{track_frame}_frozen'

                    # count += 1
                    self.tf_broadcaster.sendTransform(t)
                    transformFound = True
                except (LookupException, ConnectivityException, ExtrapolationException) as e:
                    self.node.get_logger().warn(f'TF wait: {e}')

                # self.tf_broadcaster.sendTransform(tf)
        return track_frame, tracklen
    
    async def Yolo_Scan_Scene(self):
        self.state = State.Scan

        self.objpointsbuffer = {}

        #Spin till we have 50 candidates for at least one class
        while self.getLenOfOPB() < 50:
            spin_once(self.node)
            # self.node.get_logger().info('still looking for scans')
            # self.node.get_logger().info(f'obj points buffer is {self.getLenOfOPB()}')

        outDict = {}
        self.node.get_logger().info(f'output dict is {self.objpointsbuffer}')
        for key, plist in self.objpointsbuffer.items():
            self.node.get_logger().info('Looping through dict')
            #If we have less than 10 of a class, presume them to be incidental false IDs
            if len(plist) < 10 :
                self.objpointsbuffer.pop(key, None)
            else:
                avgp = np.mean(plist, axis=0)

                outDict[key] = avgp

        self.state = State.Idle

        return outDict

    def getLenOfOPB(self):
        '''
        Return the length of the longest list of points in the object point buffer.
        '''
        maxLen = 0
        for plist in self.objpointsbuffer.values():
            maxLen = max(maxLen, len(plist))
        
        return maxLen

    def Yolo_Scan_Car(self, car):
        '''
        Docstring for Yolo_Scan_Car
        
        :param self: Description
        :param car: Class of the car to use

        Returns a pose at the center of the car, with z facing down, rotated s.t. x is along the axis of the car
        '''
        self.state = State.Car
        self.objpointsbuffer = {}
        self.objorientbuffer = {}

        #Spin till we have 50 candidates for at least one class
        while self.getLenOfOPB() < 50:
            spin_once(self.node)
            # self.node.get_logger().info('still looking for scans')
            # self.node.get_logger().info(f'obj points buffer is {self.getLenOfOPB()}')

        outDict = {}
        self.node.get_logger().info(f'output dict is {self.objpointsbuffer}')
        for key, plist in self.objpointsbuffer.items():
            # Pick the first quaternion and use that in pose
            self.node.get_logger().info('Looping through dict')
            #If we have less than 10 of a class, presume them to be incidental false IDs
            if len(plist) < 10 :
                self.objpointsbuffer.pop(key, None)
            else:
                pose = self.carloc_averager(plist)
                # avgp = np.mean(plist, axis=0)

                # outDict[key] = avgp
        # for key, olist in self.objorientbuffer.items():
        #     outorientDict = olist
        # pose = Pose()
        # pose.position.x = outDict[car][0]
        # pose.position.y = outDict[car][1]
        # pose.position.z = outDict[car][2]
        # pose.orientation.x = outDict[car][3]
        # pose.orientation.y = outDict[car][4]
        # pose.orientation.z = outDict[car][5]
        # pose.orientation.w = outDict[car][6]
        self.state = State.Idle
        # Still need to rotate the axis
        return pose

        

    def carloc_averager(self, carlocs):

        posarr = []
        A = np.zeros((4, 4))

        for carloc in carlocs:
            posarr.append([carloc[0], carloc[1], carloc[2]])

            q = np.array([carloc[3], carloc[4], carloc[5], carloc[6]])
            A += np.outer(q, q)

        A /= len(carlocs)
        _, _, Vt = np.linalg.svd(A)
        avgq = Vt[0]

        posarr = np.array(posarr)
        avgtrans = np.mean(posarr, axis=0)

        outPose = Pose()
        outPose.position = Point(x=avgtrans[0], y=avgtrans[1], z=avgtrans[2])

        outPose.orientation = Quaternion(x=avgq[0], y=avgq[1], z=avgq[2], w=avgq[3])

        return outPose


    def tf_publisher(self, pose, frame_id, name, Id):
        '''
        Docstring for tf_publisher.
        
        :param pose: 6 Vector of pose
        :param frame_id: Parent frame, usually base
        :param name: Name of class
        :param Id: class ID
        '''
        transform = TransformStamped()
        transform.header.stamp = self.node.get_clock().now()
        transform.header.frame_id = frame_id
        transform.child_frame_id = f"{name}_{int(Id)}"
        transform.transform.translation.x = pose.position.x
        transform.transform.translation.y = pose.position.y
        transform.transform.translation.z = pose.position.z
        transform.transform.rotation.x = pose.orientation.x
        transform.transform.rotation.y = pose.orientation.y
        transform.transform.rotation.z = pose.orientation.z
        transform.transform.rotation.w = pose.orientation.w
        self.tf_broadcaster.sendTransform(transform)

    def train_detector(self, image):
        '''
        Docstring for train_detector
        
        :param image: image of the frames from cv2
        Returns a list of tf frames with the class id
        '''
        # Find current folder
        pkg_dir = Path(__file__).resolve().parent
        
        model_path = pkg_dir / "models" / "trains_obb_augmented.pt"
        
        self.get_logger().info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(str(model_path))
        self.bridge = CvBridge()
        # Only show detections with over 50% confidence
        results = self.model(image, conf=self.confidence, verbose=False)
        print(results)
        # Results is a 9 vector with the train class ID and the x,y of the corners
        # Draw Bounding Boxes
        # if self.detecting_trains:
        #     self.results_for_averaging.append(results)
        return results

    def track_detector(self, image):
        # Andnet working on this
        pass

    def scan_scene(self, depth, img):
        '''Is called constantly, gets depth image from'''
        

        # self.detecting_trains = True

        
        # while len(self.results_for_averaging) < 50:
        #     rclpy.spin_once(self.node)
        # self.tf_averager(self.results_for_averaging)
        if self.state == State.Scan:
            try:
                t_base: TransformStamped = self.tf_buffer.lookup_transform(
                    'fer_link0',
                    'camera_color_optical_frame',
                    rclpy.time.Time(),
                    # timeout=rclpy.duration.Duration(seconds=1)
                )
            except (LookupException, ConnectivityException, ExtrapolationException) as e:
                self.node.get_logger().warn(f'TF wait: {e}')
            try:
                cv_img_rgb = self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
                cv_img_depth = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
                results = self.model(cv_img_rgb, conf=self.confidence, verbose=False)
                centers = self.QuatFromBoundingBox(results)
                Id_list = results[0].obb.cls # doesnt change
                Id_list = [int(x) for x in Id_list.tolist()] # its [3]
                # self.node.get_logger().info(f'Id list is {Id_list}')
                i = 0
                for cx, cy, quat in centers:
                    depth = cv_img_depth[int(cy), int(cx)] / 1000.0
                    X = (cx - self.cx) * depth/ self.fx
                    Y = (cy - self.cy) * depth/ self.fy
                    car_point = PointStamped()
                    car_point.header.stamp = self.node.get_clock().now
                    car_point.point.x = X
                    car_point.point.y = Y
                    car_point.point.z = depth
                    car_point_base = do_transform_point(car_point, t_base)
                    car_point_frame = TransformStamped()
                    car_point_frame.header.stamp = self.node.get_clock().now().to_msg()
                    car_point_frame.header.frame_id = 'fer_link0'
                    car_point_frame.child_frame_id = f'car_frame_{Id_list[i]}'
                    car_point_frame.transform.translation.x = car_point_base.point.x
                    car_point_frame.transform.translation.y = car_point_base.point.y
                    car_point_frame.transform.translation.z = car_point_base.point.z
                    car_point_frame.transform.rotation.x = quat[0]
                    car_point_frame.transform.rotation.y = quat[1]
                    car_point_frame.transform.rotation.z = quat[2]
                    car_point_frame.transform.rotation.w = quat[3]
                    car_point_list = np.array([[car_point_base.point.x,
                                                car_point_base.point.y,
                                                car_point_base.point.z]])
                    # create a dict for each car
                    if Id_list[i] in self.objpointsbuffer:
                        self.objpointsbuffer[Id_list[i]] = np.vstack((self.objpointsbuffer[Id_list[i]], car_point_list))
                    else:
                        self.objpointsbuffer[Id_list[i]] = car_point_list

                # self.node.get_logger().info(f"names are {results[0].names}")
                corners = results[0].obb.xyxyxyxy # Grabs a tensor of pixel coordinate positions
                
                Id = Id_list[0]

                annotated_frame = results[0].plot()
                cv.imshow("Train Detector", annotated_frame)
                cv.waitKey(1)
                
            except Exception as e:
                self.node.get_logger().error(f"Error processing frame: {e}")
            self.detecting_trains = False
        elif self.state == State.Car:
            try:
                t_base: TransformStamped = self.tf_buffer.lookup_transform(
                    'fer_link0',
                    'camera_color_optical_frame',
                    rclpy.time.Time(),
                    # timeout=rclpy.duration.Duration(seconds=1)
                )
            except (LookupException, ConnectivityException, ExtrapolationException) as e:
                self.node.get_logger().warn(f'TF wait: {e}')
            try:
                cv_img_rgb = self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
                cv_img_depth = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
                results = self.model(cv_img_rgb, conf=self.confidence, verbose=False)
                center = self.QuatFromBoundingBox(results)
                Id = results[0].obb.cls # doesnt change
                Id = [int(x) for x in Id.tolist()] # its [3]
                for cx, cy, quat in center:
                    depth = cv_img_depth[int(cy), int(cx)] / 1000.0
                    X = (cx - self.cx) * depth/ self.fx
                    Y = (cy - self.cy) * depth/ self.fy
                    car_point = PointStamped()
                    car_point.header.stamp = self.node.get_clock().now
                    car_point.point.x = X
                    car_point.point.y = Y
                    car_point.point.z = depth
                    car_point_base = do_transform_point(car_point, t_base)
                    car_pose = Pose()
                    car_pose.position.x = car_point_base.point.x
                    car_pose.position.y = car_point_base.point.y
                    car_pose.position.z = car_point_base.point.z
                    car_pose.orientation.x = quat[0]
                    car_pose.orientation.y = quat[1]
                    car_pose.orientation.z = quat[2]
                    car_pose.orientation.w = quat[3]
                    car_pose_list = np.array([[car_pose.position.x,
                                                car_pose.position.y,
                                                car_pose.position.z,
                                                car_pose.orientation.x,
                                                car_pose.orientation.y,
                                                car_pose.orientation.z,
                                                car_pose.orientation.w
                                                ]])
                    # car_pose_orient_list = np.array([
                    #     car_pose.orientation.x,
                    #     car_pose.orientation.y,
                    #     car_pose.orientation.z,
                    #     car_pose.orientation.w
                    # ])
                    # create a dict for each car
                    if Id[0] in self.objpointsbuffer:
                        self.objpointsbuffer[Id[0]] = np.vstack((self.objpointsbuffer[Id[0]], car_pose_list))
                    else:
                        self.objpointsbuffer[Id[0]] = car_pose_list
                        # self.objorientbuffer[Id[0]] = car_pose_orient_list
                annotated_frame = results[0].plot()
                cv.imshow("Train Detector", annotated_frame)
                cv.waitKey(1)
            except Exception as e:
                self.node.get_logger().error(f"Error processing frame: {e}")


    def scan_train(self):
        pass

    def center_from_bounding_box(self, vector):
        '''Takes in an 8 vector of the x,y of the four corners.'''
        # Assume the x,ys are in the order of top right, top left, bottom right, bottom left
        tr = vector[0]
        tl = vector[1]
        br = vector[2]
        bl = vector[3]

        cx = (tr[0] + tl[0] + br[0] + bl[0]) / 4.0
        cy = (tr[1] + tl[1] + br[1] + bl[1]) / 4.0
        return cx,cy
    def info_callback(self, info_msg):
        '''
        Docstring for image_callback
        
        :param msg: image from the cv2 pipeline
        Gets all the trains in the image and outputs a dict of train classes and transforms
        '''
        self.info_msg = info_msg
        self.intrinsic_mat = np.reshape(np.array(self.info_msg.k), (3, 3))
        self.distortion = np.array(self.info_msg.d)

        self.fx = self.intrinsic_mat[0, 0]
        self.fy = self.intrinsic_mat[1, 1]
        self.cx = self.intrinsic_mat[0, 2]
        self.cy = self.intrinsic_mat[1, 2]

    def QuatFromBoundingBox(self, result):
        """
        Given the corners of a bounding box, return the orientation
        of the gripper needed to grab the car.

        Args:
            result (_type_): YOLO result
        """
        center_quat_list = []
        #&&&&&&& Citation $$$$$$$$$
        #  https://www.robotexchange.io/t/how-to-use-orientated-bounding-boxes-obb-using-yolo/3049
        obb = result[0].obb
        # self.node.get_logger().info(f'obb is {obb}')

        result_xywhr = obb.xywhr
        num_objects = result_xywhr.shape[0]
        for i in range(num_objects):
            X_middle = int(result_xywhr[i][0].item())
            Y_middle = int(result_xywhr[i][1].item())
            # self.node.get_logger().info(f'X and Y are {X_middle} {Y_middle}')

            rotation = result_xywhr[i][4].item()
            self.node.get_logger().info(f'rotation is {rotation}')
            rotation = float(rotation * 90 / math.pi)
            self.node.get_logger().info(f'rotation(degrees) is {rotation}')
            # self.node.get_logger().info(f'rotation is {rotation}')
            quat = quaternion_from_euler(0, 0, rotation)
            center_quat_list.append((X_middle, Y_middle, quat))

        return center_quat_list



