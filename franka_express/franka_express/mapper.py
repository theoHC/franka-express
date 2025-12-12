"""Handle mapping stage."""
from enum import Enum, auto
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from tf2_geometry_msgs import do_transform_pose
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from tf2_ros.transform_broadcaster import (
    TransformBroadcaster,
    TransformStamped,
)
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from rclpy import spin_once
from geometry_msgs.msg import Point, Quaternion, Transform, Pose, PoseStamped, PointStamped
import numpy as np
from cv_bridge import CvBridge
import cv2 as cv
import os
from pathlib import Path
from ultralytics import YOLO
from sensor_msgs.msg import Image, CameraInfo
from message_filters import ApproximateTimeSynchronizer, Subscriber

from franka_express.track_detector import TrackDetector

import math
from scipy.spatial.transform import Rotation as R

from time import sleep

class State(Enum):
    Idle = auto(),
    Scan = auto(),
    Track = auto()
    Car = auto()

class Mapper:
    """Object for determining contents and arrangement of scene."""

    def __init__(self, node: Node, interface):
        """Initialize mapper."""
        self.node = node
        self.interface = interface
        self.tf_buffer = self.node.tf_buffer
        self.tf_broadcaster = TransformBroadcaster(node)
        self.static_broadcaster = StaticTransformBroadcaster(node)
        # self.callback = MutuallyExclusiveCallbackGroup()
        # Load planning scene for the table
        self.node.declare_parameter('scene', '')
        self.delay_scene = self.node.create_timer(6.0, self.set_scene)
        self.bridge = CvBridge()

        self.train_cars_dict = {} # What will be sent to railer
        self.results_for_averaging = []
        # Declare a ROS parameter for confidence threshold
        self.node.declare_parameter('confidence', 0.6)  # default 0.7
        self.confidence = self.node.get_parameter('confidence').get_parameter_value().double_value

        # Find current folder
        pkg_dir = Path(__file__).resolve().parent
        
        model_path = pkg_dir / "models" / "trains_and_controller.pt"
        
        self.node.get_logger().info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(str(model_path))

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
        self.ts.registerCallback(self.image_callback)

        self.trackdetector = TrackDetector()

        self.state = State.Idle
        #Dict from class to points in the Base frame
        self.objpointsbuffer = {}

        self.dobuffer = True

        self.staticcaster = StaticTransformBroadcaster(self.node, 10)

        self.trackBaseRot = 0

    async def scan_box(self):
        '''Functions similarly to scan_car_area,
        Moves the end effector to the switch areaand scans until it grabs 50 poses and averages them.
        Returns: dict of 1 with box id and xyz + quaternon'''
        # Move to the approx pose of the box, hardcoded.
        self.state = State.Scan
        box_approx_pose = Pose()
        box_approx_pose.position.x = 0.075
        box_approx_pose.position.y = .43
        box_approx_pose.position.z = 0.275 # Same as ready
        box_approx_pose.orientation.x = 1.0
        box_approx_pose.orientation.y = 0.0
        box_approx_pose.orientation.z = 0.0
        box_approx_pose.orientation.w = 0.0
        await self.interface.Planner.planPathToPoseMsg(
            box_approx_pose,
            execImmediately=True,
            vel_factor=0.13
        )
        
        self.objpointsbuffer = {} # Reinitialize since this is the final step
        self.node.get_logger().info(f'Beginning box scan')
        while self.getLenOfOPB() < 50:
            spin_once(self.node, timeout_sec=2)
        outDict = {}
        toRemove = []
        for key, plist in self.objpointsbuffer.items():
            self.node.get_logger().info('Looping through dict')
            #If we have less than 10 of a class, presume them to be incidental false IDs
            
            if len(plist) < 10:
                toRemove.append(key)
            else:
                avgp = np.mean(plist, axis=0)
                outDict[key] = avgp
        for thing in toRemove:
            self.objpointsbuffer.pop(key, None)
        self.node.get_logger().info('setting to Idle now')
        self.state = State.Idle
        return outDict

    def set_scene(self):
        '''Creates the planning scene from a yaml file.'''
        self.scene_file = (
            self.node.get_parameter('scene').get_parameter_value().string_value
        )
        self.node.get_logger().info("Setting planning scene")
        self.interface.scene.LoadScene(scene=self.scene_file)
        self.delay_scene.cancel()
        

    async def scan_car_area(self):
        '''Moves to the car staging area and scans for cars.
        Returns: outDict - dictionary of cars with key as car_id and 
        value as 7 vector containing xyz and qx,qy,qz,qw
        '''
        # SCAN CAR SHOULD NOW MOVE TO THE CAR LOADING AREA, TO THE LEFT OF THE BASE
        # Move to car staging area pose
        car_staging_pose = Pose()
        car_staging_pose.position.x = 0.0
        car_staging_pose.position.y = -0.4 # this is a guess
        car_staging_pose.position.z = 0.44 # Same height as ready
        car_staging_pose.orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)
        await self.interface.Planner.planPathToPoseMsg(
            car_staging_pose,
            execImmediately=True,
            vel_factor=0.13
        )
        self.state = State.Scan

        self.objpointsbuffer = {}

        self.node.get_logger().info(f'Beginning scan spin')

        #Spin till we have 50 candidates for at least one class
        while self.getLenOfOPB() < 50:
            spin_once(self.node, timeout_sec=2)

        outDict = {}
        self.node.get_logger().info(f'Car Staging Area Scan')

        toRemove = []

        for key, plist in self.objpointsbuffer.items():
            self.node.get_logger().info('Looping through dict')
            #If we have less than 10 of a class, presume them to be incidental false IDs
            
            if len(plist) < 10:
                toRemove.append(key)
            else:
                avgp = np.mean(plist, axis=0)
                outDict[key] = avgp
        
        outDict.pop(0, None) #Remove the loco + controls
        outDict.pop(3, None)
        outDict.pop(4, None)

        self.state = State.Idle

        return outDict
    
    async def Yolo_Scan_Scene(self, newTrackflow = True):
        '''Scans the locomotive and then the track.
        Returns: Track Pose and track length'''
        Joint = self.interface.Planner.readyConfig
        await self.interface.Planner.planPathToConfig(
            Joint,
            execImmediately=True,
            vel_factor=0.13
        )
        self.state = State.Scan

        self.objpointsbuffer = {}

        self.node.get_logger().info('Beginning scan spin')

        #Spin till we have 20 candidates for at least one class
        while self.getLenOfOPB() < 20:
            spin_once(self.node, timeout_sec=2)

        outDict = {}
        self.node.get_logger().info('Initial scene scan')

        toRemove = []

        for key, plist in self.objpointsbuffer.items():
            self.node.get_logger().info('Looping through dict')
            #If we have less than 10 of a class, presume them to be incidental false IDs
            
            if len(plist) < 10:
                toRemove.append(key)
            else:
                avgp = np.mean(plist, axis=0)
                outDict[key] = avgp

        for thing in toRemove:
            self.objpointsbuffer.pop(thing, None)

        #TRACK DETECTION

        self.state = State.Idle
        #compute the track pose from the loco pose
        LocoScanPose = Pose()
        LocoScanPose.position.x = outDict[0][0] - 0.1
        LocoScanPose.position.y = outDict[0][1]
        LocoScanPose.position.z = .42
        LocoScanPose.orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)

        await self.node.interface.Planner.planPathToPoseMsg(LocoScanPose, execImmediately=True)

        LocoPose = self.Yolo_Scan_Car(0)

        BaseFrameTrackPose = await self.goToPointRelToPose(LocoPose, 'loco', .4, -.075, .4)

        self.trackBaseRot = -1 * R.from_quat([BaseFrameTrackPose.pose.orientation.x,
                                BaseFrameTrackPose.pose.orientation.y,
                                BaseFrameTrackPose.pose.orientation.z,
                                BaseFrameTrackPose.pose.orientation.w]
                                ).as_euler('zxy', degrees=False)[0]

        trackPose, _ = await self.scanTrack(isFinal=True)

        BaseFrameTrackPose = await self.goToPointRelToPose(LocoPose, 'loco', .4, -.05, .4)

        self.trackBaseRot = -1 * R.from_quat([BaseFrameTrackPose.pose.orientation.x,
                                BaseFrameTrackPose.pose.orientation.y,
                                BaseFrameTrackPose.pose.orientation.z,
                                BaseFrameTrackPose.pose.orientation.w]
                                ).as_euler('zxy', degrees=False)[0]

        trackPose, _ = await self.scanTrack(isFinal=True)

        outDict.pop(0, None)
        
        self.state = State.Idle

        return outDict, trackPose
    
    async def goToPointRelToPose(self, inpose, framename, x_offset, y_offset, z_height):
        '''
        Generates a transform in the tf tree in the base frame.
        
        :param inpose: Pose to be transformed
        :param framename: frame name
        :param x_offset: x position relative to base
        :param y_offset: y position relative to base
        :param z_height: z position relative to base
        :return: PoseStamped in the base frame
        '''
        newTF = pose_to_transform(inpose)

        newTFStamped = TransformStamped()

        newTFStamped.transform = newTF
        newTFStamped.header.stamp = self.node.get_clock().now().to_msg()
        newTFStamped.child_frame_id = framename
        newTFStamped.header.frame_id = 'base'

        self.tf_broadcaster.sendTransform(newTFStamped)

        while True:
            try:
                self.tf_buffer.lookup_transform(framename, 'base', rclpy.time.Time())
                break
            except:
                rclpy.spin_once(self.node, timeout_sec=2)

        newSpacePose = PoseStamped()
        newSpacePose.pose.position.x = x_offset
        newSpacePose.pose.position.y = y_offset
        newSpacePose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.707, w=0.707)
        newSpacePose.header.stamp = rclpy.time.Time().to_msg()
        newSpacePose.header.frame_id = framename
        BaseFrameTargetPose: PoseStamped = self.tf_buffer.transform(newSpacePose,
                                                                        'base',
                                                                        timeout=rclpy.duration.Duration(seconds=0))

        BaseFrameTargetPose.pose.position.z = z_height

        await self.node.interface.Planner.planPathToPoseMsg(BaseFrameTargetPose, execImmediately=True)

        return BaseFrameTargetPose

    async def scanTrack(self, isFinal = True):
        '''
        Scan the track until 50 points have been collected.
        After which publishes the average transform to the tf tree
        :param isFinal: Description
        :returns: Track Pose, Track Length, and the angle of rotation of the track
        '''
        # TODO Not sure what isFinal does
        self.state = State.Track

        self.objpointsbuffer = {}

        #we care only about the track
        numpoints = 20
        if isFinal:
            numpoints = 20

        outTicker = 0
        while (not (-1 in self.objpointsbuffer)) or len(self.objpointsbuffer[-1]) < numpoints:
            outTicker += 1
            spin_once(self.node)
            if outTicker > 100: #Progress reporter that prints every 100 loops
                outTicker = 0
                if -1 in self.objpointsbuffer:
                    self.node.get_logger().info(f'Points: {len(self.objpointsbuffer[-1])}')
                else:
                    self.node.get_logger().info('NO TRACK POSES')
        
        trackPose = self.carloc_averager(self.objpointsbuffer[-1])

        meanpoints = np.mean(np.array(self.objpointsbuffer[-1]), axis=0)

        trackRot = meanpoints[-2]

        if isFinal:
            trackFrame = TransformStamped()

            trackFrame.header.frame_id = 'base'
            trackFrame.child_frame_id = 'track'
            trackFrame.transform.translation.x = trackPose.position.x
            trackFrame.transform.translation.y = trackPose.position.y
            trackFrame.transform.translation.z = trackPose.position.z

            trackFrame.transform.rotation.x = trackPose.orientation.x
            trackFrame.transform.rotation.y = trackPose.orientation.y
            trackFrame.transform.rotation.z = trackPose.orientation.z
            trackFrame.transform.rotation.w = trackPose.orientation.w

            self.staticcaster.sendTransform(trackFrame)

        self.state = State.Idle

        if isFinal:
            return 'track', trackRot
        else:
            return trackPose, trackRot

    def Yolo_Scan_Car(self, car):
        '''
        :param car: Class id of the car

        Returns a pose at the center of the car, with z facing down, rotated s.t. x is along the axis of the car
        '''
        self.state = State.Car
        self.objpointsbuffer = {}

        #Spin till we have 50 candidates for at least one class
        while self.getLenOfOPB() < 50:
            spin_once(self.node)
            # self.node.get_logger().info('still looking for scans')
            # self.node.get_logger().info(f'obj points buffer is {self.getLenOfOPB()}')

        keysToPop = []

        self.node.get_logger().info(f'output dict is {self.objpointsbuffer}')
        for key, plist in self.objpointsbuffer.items():
            # Pick the first quaternion and use that in pose
            self.node.get_logger().info('Looping through dict')
            #Ignore everything that isn't the car we want
            if key != car :
                keysToPop.append(key)
            else:
                pose = self.carloc_averager(plist)
        
        for key in keysToPop:
            self.objpointsbuffer.pop(key, None)

        reportedTransform = TransformStamped()
        reportedTransform.header.stamp = self.node.get_clock().now().to_msg()
        reportedTransform.header.frame_id = 'base'
        reportedTransform.child_frame_id = f'averaged car {car}'
        reportedTransform.transform.translation.x = pose.position.x
        reportedTransform.transform.translation.y = pose.position.y
        reportedTransform.transform.translation.z = pose.position.z
        reportedTransform.transform.rotation.x = pose.orientation.x
        reportedTransform.transform.rotation.y = pose.orientation.y
        reportedTransform.transform.rotation.z = pose.orientation.z
        reportedTransform.transform.rotation.w = pose.orientation.w
        self.tf_broadcaster.sendTransform(reportedTransform)

        self.state = State.Idle
        # Still need to rotate the axis
        return pose

    def getLenOfOPB(self):
        '''
        Return the length of the longest list of points in the object point buffer.
        '''
        maxLen = 0
        for plist in self.objpointsbuffer.values():
            maxLen = max(maxLen, len(plist))
        
        return maxLen

    def carloc_averager(self, carlocs):
        '''Outputs an averaged pose given a list of poses.
        returns: The averaged pose'''
        posarr = []
        ###### Begin_Citation: Sayantony ######
        A = np.zeros((4, 4))

        for carloc in carlocs:
            posarr.append([carloc[0], carloc[1], carloc[2]])

            q = np.array([carloc[3], carloc[4], carloc[5], carloc[6]])
            q = q / np.linalg.norm(q)
            A += np.outer(q, q)

        A /= len(carlocs)
        _,_,Vt = np.linalg.svd(A)
        avgq = Vt[0]

        posarr = np.array(posarr)
        avgtrans = np.mean(posarr, axis=0)

        outPose = Pose()
        outPose.position = Point(x=avgtrans[0], y=avgtrans[1], z=avgtrans[2])

        outPose.orientation = Quaternion(x=avgq[0], y=avgq[1], z=avgq[2], w=avgq[3])

        return outPose


    def tf_publisher(self, pose, frame_id, name, Id):
        '''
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

    def image_callback(self, depth, img):
        '''Gets the image and depth pixels from the realsense camera.'''
        t_base = TransformStamped()
        
        if self.state != State.Idle:
            try:
                t_base: TransformStamped = self.tf_buffer.lookup_transform(
                    'fer_link0',
                    'camera_color_optical_frame',
                    rclpy.time.Time(),
                    # timeout=rclpy.duration.Duration(seconds=1)
                )
            except (LookupException, ConnectivityException, ExtrapolationException) as e:
                self.node.get_logger().warn(f'TF wait: {e}')

        if self.state == State.Scan or self.state == State.Car:
            # try:
                cv_img_rgb = self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
                cv_img_depth = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
                results = self.model(cv_img_rgb, conf=self.confidence, verbose=False)
                centers = self.QuatFromLongEdge(results)
                Id_list = results[0].obb.cls # doesnt change
                Id_list = [int(x) for x in Id_list.tolist()] # its [3]
                # self.node.get_logger().info(f'Id list is {Id_list}')

                for i, center in enumerate(centers):
                    self.buffer_carpose(center, Id_list[i], cv_img_depth, t_base)

                annotated_frame = results[0].plot()
                cv.imshow("Train Detector", annotated_frame)
                cv.waitKey(1)

            # except Exception as e:
            #     self.node.get_logger().error(f"Error processing frame: {e}")
        elif self.state == State.Track:
            cv_img_rgb = self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
            cv_img_depth = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
            self.track_detector(cv_img_rgb, cv_img_depth, t_base)
            

    def image_to_base_pose(self, imx, imy, depthimg, t_base):
        '''
        Converts a pixel image to a point in base frame.
        :param imx: X coordinate of the pixel
        :param imy: Y coordinate of the pixel
        :param depthimg: depth image of the pixel
        :param t_base: Transform to the base frame
        Returns: Point in the base frame
        '''
        if imx < 0 or imy < 0 or imx >= depthimg.shape[1] or imy >= depthimg.shape[0]:
            self.node.get_logger().warn(f'Invalid image coordinates: ({imx}, {imy})')
            return None
        depth = depthimg[int(imy), int(imx)] / 1000.0

        if depth <= 0 or depth > 5.0:
            # self.node.get_logger().warn(f'Invalid depth value: {depth}m')
            return None
        else:
            # self.node.get_logger().info(f'depth value: {depth}m')
            pass

        X = (imx - self.cx) * depth/ self.fx
        Y = (imy - self.cy) * depth/ self.fy

        pointpose = Pose()
        pointpose.position.x = X
        pointpose.position.y = Y
        pointpose.position.z = depth

        point_base = do_transform_pose(pointpose, t_base)

        return point_base

    def track_detector(self, colorimg, depthimg, t_base):
        '''Populates dictionary with poses of the track and publishes the resulting transforms to the tf tree.
        :param colorimg: The color image from the camera
        :param depthimg: The depth image from the camera
        :param t_base: Transform to the base frame
        '''
        points = self.trackdetector.detect_track(colorimg)

        self.trackdetector.visualize(colorimg)

        points = np.array(points)

        if points.shape[0] < 2:
            return

        # Validate points are within image bounds
        h, w = depthimg.shape[:2]
        valid_mask = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
        points = points[valid_mask]
        
        if points.shape[0] < 2:
            self.node.get_logger().warn('Not enough valid track points after filtering')
            return

        idx = np.argsort(points[:, 0])
        points = points[idx]

        x = points[:, 0]
        y = points[:, 1]

        x_avg = np.mean(x)
        y_avg = np.mean(y)

        self.node.get_logger().info(f"\nRAW TRACK X_avg {x_avg} Y_avg {y_avg}")

        # Fit y = m*x + b
        m, b = np.polyfit(x, y, 1)

        # angle from horizontal
        theta_h = np.arctan(m) - np.pi/2

        theta_h = (theta_h % math.pi)

        quat = R.from_euler('zxy', [theta_h - self.trackBaseRot, math.pi, 0]).as_quat()

        #Now, find the first and last points on the track
        
        midpointx = w/2

        trackMidpoint = np.array([midpointx, m * midpointx + b])

        self.node.get_logger().info(f"\nMIDPOINT X {trackMidpoint[0]} Y {trackMidpoint[1]}")

        if points[-1, 0] >= w:
            points[-1, 0] = .9 * w

        TrackPose = self.image_to_base_pose(x_avg, y_avg, depthimg, t_base)

        if TrackPose is None:
            return

        track_pose_list = np.array([[TrackPose.position.x,
                            TrackPose.position.y,
                            TrackPose.position.z,
                            quat[0],
                            quat[1],
                            quat[2],
                            quat[3],
                            theta_h,
                            ]])

        #Publish the detected position on the tf tree
        track_frame = TransformStamped()
        track_frame.header.stamp = self.node.get_clock().now().to_msg()
        track_frame.header.frame_id = 'base'
        track_frame.child_frame_id = 'track'
        track_frame.transform.translation.x = TrackPose.position.x
        track_frame.transform.translation.y = TrackPose.position.y
        track_frame.transform.translation.z = TrackPose.position.z
        track_frame.transform.rotation.x = quat[0]
        track_frame.transform.rotation.y = quat[1]
        track_frame.transform.rotation.z = quat[2]
        track_frame.transform.rotation.w = quat[3]
        self.tf_broadcaster.sendTransform(track_frame)

        if self.dobuffer :
            if -1 in self.objpointsbuffer:
                self.objpointsbuffer[-1] = np.vstack((self.objpointsbuffer[-1], track_pose_list))
            else:
                self.objpointsbuffer[-1] = track_pose_list

    def getCarposeInTrackFrame(self):
        pass

    def buffer_carpose(self, center, cartype, cv_img_depth, t_base):
        '''Populates a dict of each detected object with its pose.
        :param center: A list containing the x and y coords of the center of the object and a four vect of its quaternion.
        :param cartype: Class Id of the object
        :param cv_img_depth: Depth pixel of the object
        :param t_base: Transform to the base frame
        '''
        cx, cy, quat = center

        car_pose_base = self.image_to_base_pose(cx, cy, cv_img_depth, t_base)

        if car_pose_base is None:
            return

        #Publish the detected position on the tf tree
        car_point_frame = TransformStamped()
        car_point_frame.header.stamp = self.node.get_clock().now().to_msg()
        car_point_frame.header.frame_id = 'fer_link0'
        # Need to add an if statement to set the frame id to switch/box if its not a car
        car_point_frame.child_frame_id = f'car_frame_{cartype}'
        car_point_frame.transform.translation.x = car_pose_base.position.x
        car_point_frame.transform.translation.y = car_pose_base.position.y
        car_point_frame.transform.translation.z = car_pose_base.position.z
        car_point_frame.transform.rotation.x = quat[0]
        car_point_frame.transform.rotation.y = quat[1]
        car_point_frame.transform.rotation.z = quat[2]
        car_point_frame.transform.rotation.w = quat[3]
        self.tf_broadcaster.sendTransform(car_point_frame)

        # self.node.get_logger().info(f'Buffered rot: {R.to_euler(orig)[2]}')


        car_pose_list = np.array([[car_pose_base.position.x,
                                    car_pose_base.position.y,
                                    car_pose_base.position.z,
                                    quat[0],
                                    quat[1],
                                    quat[2],
                                    quat[3]
                                    ]])
        # create a dict for each car
        if self.dobuffer :
            if cartype in self.objpointsbuffer:
                self.objpointsbuffer[cartype] = np.vstack((self.objpointsbuffer[cartype], car_pose_list))
            else:
                self.objpointsbuffer[cartype] = car_pose_list

    def center_from_bounding_box(self, vector):
        '''Will likely be removed'''
        # TODO get rid of this?
        # Assume the x,ys are in the order of top right, top left, bottom right, bottom left
        tr = vector[0]
        tl = vector[1]
        br = vector[2]
        bl = vector[3]

        cx = (tr[0] + tl[0] + br[0] + bl[0]) / 4.0
        cy = (tr[1] + tl[1] + br[1] + bl[1]) / 4.0
        return cx,cy

    def info_callback(self, info_msg):
        '''Gets the camera intrisics from the cameraInfo topic
        :param info_msg: image from the cv2 pipeline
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
        # TODO get rid of this?
        center_quat_list = []
        #&&&&&&& Citation $$$$$$$$$
        #  https://www.robotexchange.io/t/how-to-use-orientated-bounding-boxes-obb-using-yolo/3049
        obb = result[0].obb

        result_xywhr = obb.xywhr
        num_objects = result_xywhr.shape[0]
        for i in range(num_objects):
            X_middle = int(result_xywhr[i][0].item())
            Y_middle = int(result_xywhr[i][1].item())

            rotation = result_xywhr[i][4].item()
            rotation = float(rotation * 90 / math.pi)
            self.node.get_logger().info(f'rotation(degrees) is {rotation}')

            l = result_xywhr[i][1].item() # Need this for the collision object
            w = result_xywhr[i][2].item()
            h = result_xywhr[i][3].item()

            # avoids the rolover in rotations
            if w > h :
                rotation -= 90.
                pass

            self.node.get_logger().info(f'rotation: {rotation}')

            quat = R.from_euler('zxy', [rotation, 180, 0], degrees=True).as_quat()
            center_quat_list.append((X_middle, Y_middle, quat))
            

        return center_quat_list
    
    def QuatFromLongEdge(self, result):
        """
        Given the corners of a bounding box, calculate the centerx, centery, and quaternion.
        Returns: A list of the centerx, centery, and a list of the quaternion.
        Args:
            result (_type_): YOLO result
        """
        # Get corners from the bounding box, will be a tensor object
        centerslist = []
        self.car_collision_list = []
        obb = result[0].obb

        logged = False

        for corners_tensor in result[0].obb.xyxyxyxy:

            corners = corners_tensor.cpu().numpy()      # numpy array [4,2]

            p1, p2, p3, p4 = corners

            # --- Compute center of the OBB ---
            center_x = float(corners[:, 0].mean())
            center_y = float(corners[:, 1].mean())

            # --- Determine car orientation from the longest edge ---
            len12 = np.linalg.norm(p2 - p1)
            len23 = np.linalg.norm(p3 - p2)

            if len12 > len23:
                A, B = p1, p2
                length = len12
                width = len23 # height we will get from car dict
            else:
                A, B = p2, p3
                length = len23
                width = len12

            # --- Compute yaw angle ---
            dx = B[0] - A[0]
            dy = B[1] - A[1]

            yaw = math.atan2(dy, dx) + math.pi/2  # Add 90 degrees to align with car's forward direction
            self.node.get_logger().info(f'Calculated yaw (radians) ATAN2: {yaw}')

            # Normalize to range 0..π (0..180 degrees)
            yaw = (yaw % math.pi)
            self.node.get_logger().info(f'Normalized yaw (degrees 0-180): {math.degrees(yaw):.2f}')

            # --- Convert yaw to quaternion ---
            quat = R.from_euler('zxy', [yaw + math.pi, math.pi, 0]).as_quat()

            centerslist.append([center_x, center_y, quat])
            self.car_collision_list.append(length)
            self.car_collision_list.append(width)
            self.car_collision_list.append(center_x)
            self.car_collision_list.append(center_y) # Z we will also get from 

        return centerslist

# Citation: Chatgpt
def pose_to_transform(pose: Pose) -> Transform:
    """
    Convert a ROS2 Pose message to a Transform message.

    Args:
        pose (Pose): geometry_msgs/msg/Pose input

    Returns:
        Transform: geometry_msgs/msg/Transform with the same translation and rotation
    """
    tf = Transform()

    # Position → Translation
    tf.translation.x = pose.position.x
    tf.translation.y = pose.position.y
    tf.translation.z = pose.position.z

    # Orientation → Rotation
    tf.rotation.x = pose.orientation.x
    tf.rotation.y = pose.orientation.y
    tf.rotation.z = pose.orientation.z
    tf.rotation.w = pose.orientation.w

    return tf
