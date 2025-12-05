"""Handle railing of cars."""

from geometry_msgs.msg import (
    TransformStamped, Point, Pose, PoseStamped, Quaternion)

import numpy as np

import tf2_ros
import transforms3d
from tf2_ros.transform_broadcaster import (
    TransformBroadcaster)

from copy import deepcopy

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

        self.carMeasurements = {
            3: self.genCarInfo(.0338, .0544, .028, .0182, True),
            10: self.genCarInfo(.033, .0504, .0224, .0191, True)
        }
        self.tf_broadcaster = TransformBroadcaster(conductor)

    async def rail(self, cars, trackframe: str, tracklen: float):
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
        

        # for i in range(len(cars)):
        # car = cars[i]
        # carinfo = self.carMeasurements[car['type']]

        #     self.conductor.get_logger().info(f"car dict is {car}")

        #     # First: Get exact car position
        #     ScanHeight = .5 #Scan the cars from 60 cm above the table

        #     ScanPose = Pose()

        #     downQuat = Quaternion(x=1, y=0, z=0, w=0)

        #     Pose.orientation = downQuat

        #     approxCarLoc = car['approxpoint']
        #     Pose.position = Point(x=approxCarLoc[0], y=approxCarLoc[1], z=ScanHeight)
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

            #Pose before going in for the grab
            carPrePickupPose = deepcopy(reportedCarPose)

            carPrePickupPose.position.z += .05
            carPrePickupTranform = TransformStamped()
            carPrePickupTranform.header.stamp = self.conductor.get_clock().now().to_msg()
            carPrePickupTranform.header.frame_id = 'base'
            carPrePickupTranform.child_frame_id = 'newpose'
            carPrePickupTranform.transform.translation.x = carPrePickupPose.position.x
            carPrePickupTranform.transform.translation.y = carPrePickupPose.position.y
            carPrePickupTranform.transform.translation.z = carPrePickupPose.position.z
            carPrePickupTranform.transform.rotation.x = carPrePickupPose.orientation.x
            carPrePickupTranform.transform.rotation.y = carPrePickupPose.orientation.y
            carPrePickupTranform.transform.rotation.z = carPrePickupPose.orientation.z
            carPrePickupTranform.transform.rotation.w = carPrePickupPose.orientation.w
            self.tf_broadcaster.sendTransform(carPrePickupTranform)
            self.conductor.get_logger().info(f'pose is {carPrePickupPose}')
            # Citation Han
            # Begin appklying rotation: rotate along z axis for 180 degrees.
            from scipy.spatial.transform import Rotation as R
            # Original quaternion
            orig = R.from_quat([carPrePickupPose.orientation.x,
                                carPrePickupPose.orientation.y,
                                carPrePickupPose.orientation.z,
                                carPrePickupPose.orientation.w
                                ])
            # Rotation of +180 deg (pi rad) around y
            rot180 = R.from_euler('y', 180, degrees=True)
            # Compose: new = rot180 ∘ orig
            new_rot = rot180 * orig
            # Extract new quaternion
            qx, qy, qz, qw = new_rot.as_quat()
            # End Citation
            carPrePickupPose.orientation.x = qx
            carPrePickupPose.orientation.y = qy
            carPrePickupPose.orientation.z = qz
            carPrePickupPose.orientation.w = qw
            carPrePickupPose.position.z += 0.2


            await self.interface.Planner.planPathToPoseMsg(
                carPrePickupPose,
                execImmediately=True
            )
            self.conductor.get_logger().info('opening gripper')
            await self.interface.Planner.open_gripper()

            carPickupPose = deepcopy(reportedCarPose)

            carPickupPose.position.z -= carinfo['grabHeight']

            await self.interface.Planner.planPathToPoseMsg(
                carPickupPose,
                execImmediately=True
            )

            await self.interface.Planner.operate_gripper(width=carinfo['width'])

            await self.interface.Planner.planPathToPoseMsg(
                carPrePickupPose,
                execImmediately=True
            )
            pass
            

            # Third: get the target spot of the car
            trackfraction = i / (len(cars) + 1)

            trackoffsetlen = tracklen * trackfraction

            trackOffsetPose = PoseStamped()
            trackOffsetPose.header.frame_id = trackframe
            trackOffsetPose.header.stamp = self.node.get_clock().now().to_msg()
            trackOffsetPose.pose.position.x = trackoffsetlen
            trackOffsetPose.pose.position.z = car['grabHeight']
            trackOffsetPose.pose.orientation = Quaternion(
                x=1.0, y=0.0, z=0.0, w=0.0
            )
            self.conductor.get_logger().info("Moving to track pose")
            baseFrameTrackPoseST: PoseStamped = (
                self.conductor.tf_buffer.transform(trackOffsetPose, 'base')
            )
            x = baseFrameTrackPoseST.pose.position.x
            y = baseFrameTrackPoseST.pose.position.y
            z = baseFrameTrackPoseST.pose.position.z
            qz = baseFrameTrackPoseST.pose.orientation.x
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

            # baseFrameTrackPosePreDropoff = baseFrameTrackPoseST
            # baseFrameTrackPosePreDropoff.pose.position.z = (
            #     baseFrameTrackPoseST.pose.position.z
            # )
            self.conductor.get_logger().info(
                f'planning path to pos {baseFrameTrackPosePreDropoff.position.x}, {baseFrameTrackPosePreDropoff.position.y}, {baseFrameTrackPosePreDropoff.position.z}')
            await self.interface.Planner.planPathToPoseMsg(
                baseFrameTrackPosePreDropoff,
                execImmediately=True
            )

            await self.interface.Planner.planPathToPoseMsg(baseFrameTrackPoseST)

            await self.interface.Planner.open_gripper()
            self.interface.scene.Detach(car['frame'])

        pass

    def genCarInfo(
        self,
        width: float,
        length: float,
        grabHeight: float,
        placeHeight: float,
        hasBogies: bool,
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
            'hasBogies': hasBogies,
        }
