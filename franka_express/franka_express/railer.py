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
        # Load planning scene for the table
        self.conductor.declare_parameter('scene', '')
        self.scene_file = (
            self.conductor.get_parameter('scene').get_parameter_value().string_value
        )
        self.interface.scene.LoadScene(scene=self.scene_file)
        # Get the transform from the track to the base

        # For loop over the cars
        for i in range(len(cars)):
            car = cars[i]
            self.conductor.get_logger().info(f"car dict is {car}")
            carPickupPose = PoseStamped()
            carPickupPose.header.frame_id = car['frame']
            carPickupPose.pose.position.z = car['grabHeight']  # - (car['height'])
            carPickupPose.pose.orientation = Quaternion(
                x=1.0, y=0.0, z=0.0, w=0.0
            )
            self.conductor.get_logger().info(f"car pickup z is {carPickupPose.pose.position.z}")
            # Add each car as a box in the planning scene
            
            self.conductor.get_logger().info(f"car info is {carPickupPose}")

            baseFrameCarPoseST: PoseStamped = (
                self.conductor.tf_buffer.transform(carPickupPose, 'base')
            )
            self.interface.scene.AddBox(
                carPickupPose.pose.position.x,
                carPickupPose.pose.position.y,
                carPickupPose.pose.position.z,
                car['length'],  # Length
                0.03,  # Width
                car['height'],  # Height
                car['frame']
            )
            # self.interface.scene.Attach(car['frame'])
            self.conductor.get_logger().info(f'baseFrame is {baseFrameCarPoseST}')

            await self.interface.Planner.open_gripper()
            self.conductor.get_logger().info("Opening the gripper")

            baseFrameCarPosePrePickup = baseFrameCarPoseST
            baseFrameCarPosePrePickup.pose.position.z += 0.2

            self.conductor.get_logger().info("Planning path to above the train")
            await self.interface.Planner.planPathToPoseMsg(baseFrameCarPosePrePickup)
            self.conductor.get_logger().info(f"Planning cartesian path z height is {baseFrameCarPosePrePickup.pose.position.z}")
            self.conductor.get_logger().info(f"Planning path to z height {baseFrameCarPoseST.pose.position.z}")
            await self.interface.Planner.planCartesianPath([baseFrameCarPoseST.pose])
            self.conductor.get_logger().info("Moving gripper")
            await self.interface.Planner.operate_gripper_3(width=0.8, speed=0.1)
            self.conductor.get_logger().info("Planning path back to pre pickup")
            self.conductor.get_logger().info(f"Planning cartesian path z height is {baseFrameCarPosePrePickup.pose.position.z}")
            await self.interface.Planner.planPathToPoseMsg(baseFrameCarPosePrePickup)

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

            baseFrameTrackPosePreDropoff = baseFrameTrackPoseST
            baseFrameTrackPosePreDropoff.pose.position.z = (
                baseFrameTrackPoseST.pose.position.z
            )

            await self.interface.Planner.planPathToPoseMsg(
                baseFrameTrackPosePreDropoff
            )

            await self.interface.Planner.planPathToPoseMsg(baseFrameTrackPoseST)

            await self.interface.Planner.open_gripper()

        pass
