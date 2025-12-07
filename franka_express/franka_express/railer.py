"""Handle railing of cars."""

from geometry_msgs.msg import (
    TransformStamped, Point, Pose, PoseStamped, Quaternion)

import numpy as np

import rclpy

import tf2_ros
import transforms3d
from tf2_ros.transform_broadcaster import (
    TransformBroadcaster)

from copy import deepcopy

from time import sleep

from motion_planning.motionplanninginterface import MotionPlanningInterface

from rclpy.node import Node

# {0: '2_bay_hopper', 1: '3_axle_tank_car', 2: '40_ft_boxcar',
# 3: '40_ft_reefer', 4: '50_ft_t_boxcar', 5: '50ft_box_car', 6: 'control_knob',
#  7: 'covered_hopper', 8: 'db_class191', 9: 'hydrogen_gas_car', 
# 10: 'nyc_caboose', 11: 'three_bay_hopper', 12: 'two_axle_low_wall_gondola'}

class Railer:
    """Rails cars based on track location and car info."""

    def __init__(self, conductor: Node, interface):
        """Initialize railer."""
        self.conductor: Node = conductor
        self.interface = interface

        # {0: '2_bay_hopper', 1: '3_axle_tank_car', 2: '40_ft_boxcar',
        # 3: '40_ft_reefer', 4: '50_ft_t_boxcar', 5: '50ft_box_car', 6: 'control_knob',
        #  7: 'covered_hopper', 8: 'db_class191', 9: 'hydrogen_gas_car', 
        # 10: 'nyc_caboose', 11: 'three_bay_hopper', 12: 'two_axle_low_wall_gondola'}
        # hard coding bogie height and bogie length since they are consistent across cars
        self.carMeasurements = {
            1: self.genCarInfo(.0315, .045, .02, .0182, 0.048, True, 0.011, 0.03), # 40 ft reefer
            2: self.genCarInfo(.033, .0504, .01, .0191, 0.055, True, 0.011, 0.03), # nyc caboose
            # Need to impliment the rest of these
        }
        self.gripper_offset = .0345 #Custom EE offset


    async def rail(self, cars, trackFrame: str, trackLen: float):
        """
        Rail cars onto track.

        Args:
        ----
        cars: list of dicts of car info
        trackframe: name of track frame
        tracklen: length of track in meters

        """
        # Get the transform from the track to the base

        # For loop over the cars in the dict
        # form is {3: array([    0.47703,    -0.11677,    0.060085])}
        # Makes more sense to have a list of dicts
        for car, point in cars.items():
            carinfo = self.carMeasurements[car]
            approxCarLoc = point

            ScanHeight = .5 #Scan the cars from 60 cm above the table

            ScanPose = Pose()

            downQuat = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)

            ScanPose.orientation = downQuat
            ScanPose.position = Point(x=approxCarLoc[0], y=approxCarLoc[1], z=ScanHeight)
            self.conductor.get_logger().info(f'Scan Pose x is {ScanPose.position.x}')
            self.conductor.get_logger().info(f'Scan Pose orientation is {ScanPose.orientation.x}')
            self.conductor.get_logger().info('Moving to scan pose')
            await self.interface.Planner.planPathToPoseMsg(
                ScanPose,
                execImmediately=True
            )
             
            # Second: Grab the car  

            reportedCarPose = self.conductor.mapper.Yolo_Scan_Car(car) # pose
            reportedCarPose: Pose
            reportedCarPose.position.z += self.gripper_offset
            self.conductor.get_logger().info(f'reported car pose is {reportedCarPose.orientation}')
            reportedCarPose.position.z += 0.0345

            # PLAN PATH TO ABOVE THE CAR
            carPrePickupPose = deepcopy(reportedCarPose)

            carPrePickupPose.position.z += .07

            self.conductor.get_logger().info(f'pose is {carPrePickupPose}')

            await self.interface.Planner.planPathToPoseMsg(
                carPrePickupPose,
                execImmediately=True
            )
            # OPEN THE GRIPPER
            self.conductor.get_logger().info('opening gripper')
            await self.railer_gripperop(width=.06)

            carPickupPose = deepcopy(reportedCarPose)

            carPickupPose.position.z -= carinfo['grabHeight']

            self.conductor.get_logger().info(f'Pickup Height: {carPickupPose.position.z}')

            # MOVE TO GRAB THE CAR
            await self.interface.Planner.planPathToPoseMsg(
                carPickupPose,
                execImmediately=True
            )
            # GRAB THE CAR
            await self.railer_gripperop(width=carinfo['width'])

            await self.interface.Planner.planPathToPoseMsg(
                carPrePickupPose,
                execImmediately=True
            )

            # sleep(1)
            # await self.interface.Planner.planPathToPoseMsg( # TODO Should be cartesian path maybe?
            #     carPickupPose,
            #     execImmediately=True
            # )
            # await self.railer_gripperop(width=.06)

            # await self.interface.Planner.planPathToPoseMsg(
            #     carPrePickupPose,
            #     execImmediately=True
            # )

            # Third: get the target spot of the car
            trackfraction = len(cars) + 1 # TODO : FIX THIS
            self.conductor.get_logger().info(f'track fraction is {trackfraction}')
            trackoffsetlen = trackLen * 0.1 # * trackfraction, just testing
            self.conductor.get_logger().info(f'len is {trackoffsetlen}')
            try:
                t = self.conductor.tf_buffer.lookup_transform(
                    'base',
                    'track',
                    rclpy.time.Time()
                )
                self.conductor.get_logger().info(f"t is {t}")
            except Exception as e:
                self.conductor.get_logger().info(f'Could not transform base to track: {e}')
            
            trackOffsetPoseST = PoseStamped()
            trackOffsetPoseST.header.frame_id = 'track'
            trackOffsetPoseST.header.stamp = rclpy.time.Time().to_msg()
            trackOffsetPoseST.pose.position.x = trackoffsetlen
            trackOffsetPoseST.pose.position.z = carinfo['placeHeight'] # TODO Add track height
            trackOffsetPoseST.pose.orientation = Quaternion(
                x=1.0, y=0.0, z=0.0, w=0.0
            )
            self.conductor.get_logger().info(f'track offsetPoseST y is {trackOffsetPoseST.pose.position.y}')
            self.conductor.get_logger().info("Moving to track pose")
            self.conductor.get_logger().info(f'transform is {trackOffsetPoseST}')
            baseFrameTrackPoseST: PoseStamped = self.conductor.tf_buffer.transform(trackOffsetPoseST,
                                                                                   'base',
                                                                                   timeout=rclpy.duration.Duration(seconds=0))
            baseFrameTrackPoseST.pose.orientation = Quaternion( # for testing
                x = 0.70710678,
                y = 0.70710678,
                z = 0.0,
                w = 0.0,
            )
            baseFrameTrackPosePreDropoff = deepcopy(baseFrameTrackPoseST)
            baseFrameTrackPosePreDropoff.pose.position.z += 0.2

            # MOVE TO JUST ABOVE THE TRACK
            self.conductor.get_logger().info(f'Track pre dropoff orientation is {baseFrameTrackPosePreDropoff.pose.orientation}')
            #  For testing baseFrameTrackPosePreDropoff.pose.orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)

            self.conductor.get_logger().info(
                f'planning path to pos {baseFrameTrackPosePreDropoff.pose.position.x}, {baseFrameTrackPosePreDropoff.pose.position.y}, {baseFrameTrackPosePreDropoff.pose.position.z}')
            await self.interface.Planner.planPathToPoseMsg(
                baseFrameTrackPosePreDropoff.pose,
                execImmediately=True
            )
            # MOVE TO PLACE THE CAR
            self.conductor.get_logger().info(f'baseFrameTrack pos is {baseFrameTrackPoseST.pose.position}')
            self.conductor.get_logger().info(f'baseFrameTrack orientation is {baseFrameTrackPoseST.pose.orientation}')
            from scipy.spatial.transform import Rotation as R

            qx = baseFrameTrackPoseST.pose.orientation.x
            qy = baseFrameTrackPoseST.pose.orientation.y
            qz = baseFrameTrackPoseST.pose.orientation.z
            qw = baseFrameTrackPoseST.pose.orientation.w
            self.conductor.get_logger().info(f'q_old is {[qx,qy,qz,qw]}')
            q_orig = np.array([qx, qy, qz, qw])

            # Build Rotation object
            r_orig = R.from_quat(q_orig)

            # Rotation of +90 degrees about Z
            r_z90 = R.from_euler('z', -90, degrees=True)

            # Compose rotations: new = Z90 * original
            r_new = r_z90 * r_orig
            # Convert back to quaternion (x, y, z, w)
            q_new = r_new.as_quat()
            self.conductor.get_logger().info(f'q_new is {q_new}')
            # baseFrameTrackPoseST.pose.orientation.x = q_new[0]
            # baseFrameTrackPoseST.pose.orientation.y = q_new[1]
            # baseFrameTrackPoseST.pose.orientation.z = q_new[2]
            # baseFrameTrackPoseST.pose.orientation.w = q_new[3]

            baseFrameTrackPoseST.pose.position.z += 0.06
            baseFrameTrackPoseST.pose.orientation = Quaternion( # for testing
                x = 0.70710678,
                y = 0.70710678,
                z = 0.0,
                w = 0.0,
            )
            self.conductor.get_logger().info(f'baseFrameTrackPoseST orient is {baseFrameTrackPoseST.pose.orientation}')
            await self.interface.Planner.planCartesianPath(baseFrameTrackPoseST.pose, execImmediately=True)

            await self.railer_gripperop(width = 0.06)
            # self.interface.scene.Detach(car['frame'])

            # GET POSITION OF FRONT BOGIE
            OffsetBogiePoseST = await self.operate_bogie(
                trackOffsetPoseST,
                car,
                front=True)

            self.conductor.get_logger().info(f'front bogie pose is {OffsetBogiePoseST.pose}')

            # Move to the pose in the base frame
            self.conductor.get_logger().info('Moving to front bogie pose in base frame')
            # MOVE TO BOGIE LOCATION
            await self.interface.Planner.planCartesianPath([OffsetBogiePoseST.pose], execImmediately=True)

            # CLOSE GRIPPER
            await self.railer_gripperop(width=0.028) # bogie width

            # do some jiggling to get it on the track
            baseOffsetBogiePoseSTLift = deepcopy(OffsetBogiePoseST)
            baseOffsetBogiePoseSTLift.pose.position.z += 0.003 # 3 mm, slightly above the rails

            # LIFT CAR OFF THE TRACK
            await self.interface.Planner.planCartesianPath([baseOffsetBogiePoseSTLift.pose], execImmediately=True)

            # PLACE CAR BACK DOWN
            await self.interface.Planner.planCartesianPath([OffsetBogiePoseST.pose], execImmediately=True)
            
            # OPEN THE GRIPPER
            await self.railer_gripperop(width=0.06)
            
            # GET POSITION OF THE BACK OF THE BOGIE
            OffsetBogiePoseSTBack = await self.operate_bogie(
                trackOffsetPoseST,
                car,
                front=False) # Switch to return a poseStamped

            self.conductor.get_logger().info(f'front bogie pose is {OffsetBogiePoseSTBack.pose}')

            # MOVE TO THE BACK BOGIE
            self.conductor.get_logger().info('Moving to back bogie pose in base frame')
            await self.interface.Planner.planCartesianPath([OffsetBogiePoseSTBack.pose], execImmediately=True)

            # CLOSE THE GRIPPER
            await self.railer_gripperop(width=0.028)

            # LIFT CAR OFF THE TRACK
            OffsetBogiePoseSTBackLift = deepcopy(OffsetBogiePoseSTBack)
            OffsetBogiePoseSTBackLift.pose.position.z + 0.003
            await self.interface.Planner.planCartesianPath([OffsetBogiePoseSTBackLift.pose], execImmediately=True)

            # PLACE THE CAR BACK DOWN
            await self.interface.Planner.planCartesianPath([OffsetBogiePoseSTBack.pose], execImmediately=True)

    async def operate_bogie(self, poseST: PoseStamped, car, front = True):
        '''Grab the bogie in the positive x direction of the car.
        This assumes the bots current positiion is approximately in the center of the car
        
        '''
        carinfo = self.carMeasurements[car]
        if front == True:
            fx = poseST.pose.position.x + (carinfo['length'] - carinfo['bogieLength']/2)
        else: 
            fx = poseST.pose.position.x - (carinfo['length'] + carinfo['bogieLength']/2)
        fy = poseST.pose.position.y
        fz = poseST.pose.position.z - (carinfo['carHeight'] + carinfo['bogieHeight'])
        poseST.pose.position.x = fx
        poseST.pose.position.y = fy
        poseST.pose.position.z = fz
        BaseFramePose: PoseStamped = self.conductor.tf_buffer.transform(poseST, 'base')
        return BaseFramePose

    def genCarInfo(
        self,
        width: float,
        length: float,
        grabHeight: float,
        placeHeight: float,
        carHeight: float,
        hasBogies: bool,
        bogieHeight: float,
        bogieLength: float
    ):
        """Generate a dict of car info.
        
        Args:
        ----
            width: Grab width
            length: Distance from car center to bogey center
            grabHeight: Distance below the car's top we should grab from
            placeHeight: Height above the ground of the grab point. 
        """
        return {
            'width': width,
            'length': length,
            'grabHeight': grabHeight,
            'placeHeight': placeHeight,
            'carHeight': carHeight,
            'hasBogies': hasBogies,
            'bogieHeight': bogieHeight,
            'bogieLength': bogieLength
        }

    async def railer_gripperop(self, width):
        realwidth = width - .0145
        await self.interface.Planner.operate_gripper_move(width=realwidth)

