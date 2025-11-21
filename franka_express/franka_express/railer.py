"""Handle railing of cars."""

from geometry_msgs.msg import (
    TransformStamped, PoseStamped, Quaternion)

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

            carPickupPose = PoseStamped()
            carPickupPose.header.frame_id = car['frame']
            carPickupPose.pose.position.z = car['grabHeight'] - car['height']
            carPickupPose.pose.orientation = Quaternion(
                x=1.0, y=0.0, z=0.0, w=0.0
            )

            baseFrameCarPoseST: PoseStamped = (
                self.conductor.tf_buffer.transform(carPickupPose, 'base')
            )

            await self.interface.motionplanner.open_gripper()

            baseFrameCarPosePrePickup = baseFrameCarPoseST
            baseFrameCarPosePrePickup.pose.position.z = (
                baseFrameCarPoseST.pose.position.z + 0.1
            )

            await self.interface.motionplanner.planPathToPoseMsg(baseFrameCarPosePrePickup)

            await self.interface.motionplanner.planPathToPoseMsg(baseFrameCarPoseST)

            await self.interface.motionplanner.operate_gripper_2(0.03, 1.0)

            await self.interface.motionplanner.planPathToPoseMsg(baseFrameCarPosePrePickup)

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

            baseFrameTrackPoseST: PoseStamped = (
                self.conductor.tf_buffer.transform(trackOffsetPose, 'base')
            )

            baseFrameTrackPosePreDropoff = baseFrameTrackPoseST
            baseFrameTrackPosePreDropoff.pose.position.z = (
                baseFrameTrackPoseST.pose.position.z + 0.1
            )

            await self.interface.planPathToPoseMsg(
                baseFrameTrackPosePreDropoff
            )

            await self.interface.motionplanner.planPathToPoseMsg(baseFrameTrackPoseST)

            await self.interface.motionplanner.open_gripper()

        pass
