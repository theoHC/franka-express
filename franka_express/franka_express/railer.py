"""Handle railing of cars."""

from geometry_msgs.msg import (
    TransformStamped, Pose, PoseStamped, Quaternion)

import numpy as np

import tf2_ros
import transforms3d

from motion_planning.motionplanninginterface import MotionPlanningInterface

from rclpy.node import Node


class Railer:
    """Rails cars based on track location and car info."""

    def __init__(self, conductor: Node, interface):
        """Initialize railer."""
        self.conductor: Node = conductor
        self.interface = interface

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

        # For loop over the cars
        for i in range(len(cars)):
            car = cars[i]
            self.conductor.get_logger().info(f"car dict is {car}")
            carPickupPose = PoseStamped()
            carPickupPose.header.frame_id = car['frame']
            carPickupPose.pose.position.z = car['grabHeight']  # - (car['height'])
            carPickupPose.pose.position.x = 0.0
            carPickupPose.pose.position.y = 0.0
            carPickupPose.pose.orientation = Quaternion(
                x=1.0, y=0.0, z=0.0, w=0.0
            )
            self.conductor.get_logger().info(
                f"Planning path to above the train at {carPickupPose.pose.position.x, carPickupPose.pose.position.y, carPickupPose.pose.position.z} pos and {carPickupPose.pose.orientation.x, carPickupPose.pose.orientation.y, carPickupPose.pose.orientation.z, carPickupPose.pose.orientation.w} orientation")
            self.conductor.get_logger().info(f"car pickup z is {carPickupPose.pose.position.z}")
            # Add each car as a box in the planning scene
            
            # self.conductor.get_logger().info(f"car info is {carPickupPose}")

            baseFrameCarPoseST: PoseStamped = (
                self.conductor.tf_buffer.transform(carPickupPose, 'base')
            )
            # self.conductor.get_logger().info(f"baseFrameCarPoseST is {baseFrameCarPoseST.pose}")
            self.interface.scene.AddBox(
                baseFrameCarPoseST.pose.position.x,
                baseFrameCarPoseST.pose.position.y,
                baseFrameCarPoseST.pose.position.z,
                car['length'],  # Length
                0.03,  # Width
                car['height'],  # Height
                car['frame']
            )
            # self.interface.scene.Attach(car['frame'])
            self.conductor.get_logger().info(f'baseFrame is {baseFrameCarPoseST}')

            await self.interface.Planner.open_gripper()
            self.conductor.get_logger().info("Opening the gripper")
            # Grab the positions and orientations for baseFrameCarPoseST
            x = baseFrameCarPoseST.pose.position.x
            y = baseFrameCarPoseST.pose.position.y
            z = baseFrameCarPoseST.pose.position.z
            qx = baseFrameCarPoseST.pose.orientation.x
            qy = baseFrameCarPoseST.pose.orientation.y
            qz = baseFrameCarPoseST.pose.orientation.z
            qw = baseFrameCarPoseST.pose.orientation.w

            # Citation Han
            # Begin appklying rotation: rotate along z axis for 180 degrees.
            from scipy.spatial.transform import Rotation as R
            # Original quaternion
            orig = R.from_quat([qx, qy, qz, qw])
            # Rotation of +180 deg (pi rad) around Z
            rot180 = R.from_euler('z', 180, degrees=True)
            # Compose: new = rot180 ∘ orig
            new_rot = rot180 * orig
            # Extract new quaternion
            qx, qy, qz, qw = new_rot.as_quat()
            # End Citation

            baseFrameCarPosePrePickup = Pose()
            baseFrameCarPosePrePickup.position.x = x
            baseFrameCarPosePrePickup.position.y = y
            baseFrameCarPosePrePickup.position.z = z + 0.2
            baseFrameCarPosePrePickup.orientation.x = qx
            baseFrameCarPosePrePickup.orientation.y = qy
            baseFrameCarPosePrePickup.orientation.z = qz
            baseFrameCarPosePrePickup.orientation.w = qw
            self.conductor.get_logger().info(
                f"baseFrameCarPoseST at x: \n{baseFrameCarPoseST.pose.position.x}")

            await self.interface.Planner.planPathToPoseMsg(baseFrameCarPosePrePickup, execImmediately=True)
            self.conductor.get_logger().info(f"Planning cartesian path z height at {baseFrameCarPoseST.pose.position.z}")
        
            await self.interface.Planner.planCartesianPath([baseFrameCarPoseST.pose], execImmediately=True)
            # Attach object before moving gripper
            self.interface.scene.Attach(car['frame'])

            self.conductor.get_logger().info("Moving gripper")
            # await self.interface.Planner.operate_gripper_3(width=0.8, speed=0.1)
            self.conductor.get_logger().info("Planning path back to pre pickup")
            self.conductor.get_logger().info(f"Planning cartesian path z height is {baseFrameCarPosePrePickup.position.z}")
            await self.interface.Planner.planPathToPoseMsg(baseFrameCarPosePrePickup, execImmediately=True)

            # get the target spot of the car
            trackfraction = i / (len(cars) + 1)

            trackoffsetlen = tracklen * trackfraction

            trackOffsetPose = PoseStamped()
            trackOffsetPose.header.frame_id = trackframe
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
