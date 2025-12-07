"""Handle railing of cars."""

from geometry_msgs.msg import (
    TransformStamped, Point, Pose, PoseStamped, Quaternion)

import numpy as np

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
            0: self.genCarInfo(.0315, .0544, .01, .0182, 0.048, True, 0.011, 0.03), # 40 ft reefer
            2: self.genCarInfo(.033, .0504, .01, .0191, 0.055, True, 0.011, 0.03), # nyc caboose
            # Need to impliment the rest of these
        }
        self.gripper_offset = .0345 #Custom EE offset


    async def rail(self, cars, trackTransform: TransformStamped, trackLen: float):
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

            # PLAN PATH TO ABOVE THE CAR
            carPrePickupPose = deepcopy(reportedCarPose)
            self.conductor.get_logger().info(f'car pre pickup pose is {carPrePickupPose.orientation}')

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
            trackoffsetlen = trackLen * trackfraction

            

            trackOffsetPose = PoseStamped()
            trackOffsetPose.header.frame_id = f'track_{trackFrame}'
            trackOffsetPose.header.stamp = self.conductor.get_clock().now().to_msg()
            trackOffsetPose.pose.position.x = trackoffsetlen
            trackOffsetPose.pose.position.z = car['grabHeight']
            trackOffsetPose.pose.orientation = Quaternion(
                x=1.0, y=0.0, z=0.0, w=0.0
            )
            self.conductor.get_logger().info("Moving to track pose")
            baseFrameTrackPoseST: PoseStamped = (
                self.conductor.tf_buffer.transform(trackOffsetPose, 'base')
            ) # Might move this
            x = baseFrameTrackPoseST.pose.position.x
            y = baseFrameTrackPoseST.pose.position.y
            z = baseFrameTrackPoseST.pose.position.z
            qx = baseFrameTrackPoseST.pose.orientation.x
            qy = baseFrameTrackPoseST.pose.orientation.y 
            qz = baseFrameTrackPoseST.pose.orientation.z
            qw = baseFrameTrackPoseST.pose.orientation.w

            baseFrameTrackPosePreDropoff = Pose()
            baseFrameTrackPosePreDropoff.position.x = x
            baseFrameTrackPosePreDropoff.position.y = y
            baseFrameTrackPosePreDropoff.position.z = z + 0.2
            baseFrameTrackPosePreDropoff.orientation.x = qx
            baseFrameTrackPosePreDropoff.orientation.y = qy
            baseFrameTrackPosePreDropoff.orientation.z = qz
            baseFrameTrackPosePreDropoff.orientation.w = qw

            # baseFrameTrackPosePreDropoff.position.z = (
            #     baseFrameTrackPoseST.pose.position.z
            # )
            # MOVE TO JUST ABOVE THE TRACK
            self.conductor.get_logger().info(
                f'planning path to pos {baseFrameTrackPosePreDropoff.position.x}, {baseFrameTrackPosePreDropoff.position.y}, {baseFrameTrackPosePreDropoff.position.z}')
            await self.interface.Planner.planPathToPoseMsg(
                baseFrameTrackPosePreDropoff,
                execImmediately=True
            )
            # MOVE TO PLACE THE CAR
            await self.interface.Planner.planCartesianPath([baseFrameTrackPoseST], execImmediately=True)

            await self.interface.Planner.open_gripper()
            # self.interface.scene.Detach(car['frame'])

            # GET POSITION OF FRONT BOGIE
            trackOffsetBogiePoseST = await self.operate_bogie(
                trackOffsetPose,
                car,
                front=True)

            self.conductor.get_logger().info(f'front bogie pose is {trackOffsetBogiePoseST.pose}')
            # GET POSE OF BOGIE IN BASE FRAME
            baseOffsetBogiePoseST: PoseStamped = (
                self.conductor.tf_buffer.transform(trackOffsetBogiePoseST, 'base')
            )
            # Move to the pose in the base frame
            self.conductor.get_logger().info('Moving to front bogie pose in base frame')
            # MOVE TO BOGIE LOCATION
            await self.interface.Planner.planCartesianPath([baseOffsetBogiePoseST.pose], execImmediately=True)

            # CLOSE GRIPPER
            await self.interface.Planner.operate_gripper(width=0.0287) # bogie width

            # do some jiggling to get it on the track
            baseOffsetBogiePoseSTLift = deepcopy(baseOffsetBogiePoseST)
            baseOffsetBogiePoseSTLift.pose.position.z += 0.003 # 3 mm, slightly above the rails

            # LIFT CAR OFF THE TRACK
            await self.interface.Planner.planCartesianPath([baseOffsetBogiePoseSTLift], execImmediately=True)

            # PLACE CAR BACK DOWN
            await self.interface.Planner.planCartesianPath([baseOffsetBogiePoseST], execImmediately=True)
            
            # OPEN THE GRIPPER
            await self.interface.Planner.operate_gripper(width=0.06)
            
            # GET POSITION OF THE BACK OF THE BOGIE
            trackOffsetBogiePoseSTBack = await self.operate_bogie(
                trackOffsetPose,
                car,
                front=False) # Switch to return a poseStamped

            self.conductor.get_logger().info(f'front bogie pose is {trackOffsetBogiePoseSTBack.pose}')

            # GET POSITION OF THE BACK OF THE BOGIE IN BASE FRAME
            baseOffsetBogiePoseSTBack: PoseStamped = (
                self.conductor.tf_buffer.transform(trackOffsetBogiePoseSTBack, 'base')
            )
            # MOVE TO THE BACK BOGIE
            self.conductor.get_logger().info('Moving to back bogie pose in base frame')
            await self.interface.Planner.planCartesianPath([baseOffsetBogiePoseSTBack], execImmediately=True)

            # CLOSE THE GRIPPER
            await self.interface.Planner.operate_gripper(width=0.0287)

            # LIFT CAR OFF THE TRACK
            baseOffsetBogiePoseSTBackLift = deepcopy(baseOffsetBogiePoseSTBack)
            baseOffsetBogiePoseSTBackLift.pose.position.z + 0.003
            await self.interface.Planner.planCartesianPath([baseOffsetBogiePoseSTBackLift], execImmediately=True)

            # PLACE THE CAR BACK DOWN
            await self.interface.Planner.planCartesianPath([baseOffsetBogiePoseSTBack], execImmediately=True)

    async def operate_bogie(self, poseST: PoseStamped, car, front = True):
        '''Grab the bogie in the positive x direction of the car.
        This assumes the bots current positiion is approximately in the center of the car
        
        '''
        carinfo = self.carMeasurements[car]
        if front == True:
            fx = poseST.pose.position.x + (carinfo['length']/2 - carinfo['bogieLength']/2)
        else: 
            fx = poseST.pose.position.x - (carinfo['length']/2 + carinfo['bogieLength']/2)
        fy = poseST.pose.position.y
        fz = poseST.pose.position.z - (carinfo['carHeight']/2 + carinfo['bogieHeight'])
        poseST.pose.position.x = fx
        poseST.pose.position.y = fy
        poseST.pose.position.z = fz
        return poseST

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
        }

    async def railer_gripperop(self, width):
        realwidth = width - .0145
        await self.interface.Planner.operate_gripper_move(width=realwidth)

