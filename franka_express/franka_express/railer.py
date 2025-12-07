"""Handle railing of cars."""

from geometry_msgs.msg import (
    TransformStamped, Point, Pose, PoseStamped, Quaternion)

import numpy as np

import rclpy

import tf2_ros
import transforms3d
from tf2_ros.transform_broadcaster import TransformBroadcaster

from copy import deepcopy

from time import sleep

from motion_planning.motionplanninginterface import MotionPlanningInterface

from rclpy.node import Node
from scipy.spatial.transform import Rotation as R


class Railer:
    """Rails cars based on track location and car info."""

    DOWN_QUAT = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)
    TRACK_PLACE_QUAT = Quaternion(x=0.70710678, y=0.70710678, z=0.0, w=0.0)
    BOGIE_WIDTH = 0.028
    GRIPPER_OFFSET = 0.0345

    def __init__(self, conductor: Node, interface):
        """Initialize railer."""
        self.conductor: Node = conductor
        self.interface = interface

        self.carMeasurements = {
            1: self.genCarInfo(.0315, .045, .02, .0182, 0.048, True, 0.011, 0.03),  # 40 ft reefer
            2: self.genCarInfo(.033, .0504, .01, .0191, 0.055, True, 0.011, 0.03),  # nyc caboose
        }

    async def rail(self, cars, trackFrame: str, trackLen: float):
        """
        Rail cars onto track.

        Args:
            cars: dict mapping car_id to approximate location array
            trackFrame: name of track frame
            trackLen: length of track in meters
        """
        track_fraction = 1 / len(cars)

        for car_id, approx_location in cars.items():
            car_info = self.carMeasurements[car_id]

            # Scan and locate the car
            car_pose = await self.scan_for_car(car_id, approx_location)

            # Pick up the car
            await self.pickup_car(car_pose, car_info)

            # Move car to track position
            track_offset = trackLen * track_fraction
            track_pose_st = self.build_track_pose(track_offset, car_info)
            await self.place_car_on_track(track_pose_st)

            # Seat the bogies on the rails
            await self.seat_bogies(track_pose_st, car_id)

    # -------------------------------------------------------------------------
    # Scanning 

    async def scan_for_car(self, car_id: int, approx_location: np.ndarray) -> Pose:
        """Move to scan position and locate car with camera."""
        scan_height = 0.5

        scan_pose = Pose()
        scan_pose.orientation = self.DOWN_QUAT
        scan_pose.position = Point(
            x=approx_location[0],
            y=approx_location[1],
            z=scan_height
        )

        self.conductor.get_logger().info(f'Moving to scan pose at ({scan_pose.position.x}, {scan_pose.position.y})')
        await self.move_to_pose(scan_pose)

        # Use vision to get precise car pose
        reported_pose: Pose = self.conductor.mapper.Yolo_Scan_Car(car_id)
        reported_pose.position.z += self.GRIPPER_OFFSET + 0.0345

        self.conductor.get_logger().info(f'Car detected with orientation {reported_pose.orientation}')
        return reported_pose


    # Picking up the car

    async def pickup_car(self, car_pose: Pose, car_info: dict):
        """Execute the car pickup sequence."""
        pre_pickup_height = 0.07

        # Move above the car
        pre_pickup_pose = deepcopy(car_pose)
        pre_pickup_pose.position.z += pre_pickup_height

        self.conductor.get_logger().info('Moving to pre-pickup pose')
        await self.move_to_pose(pre_pickup_pose)

        # Open gripper
        self.conductor.get_logger().info('Opening gripper')
        await self.gripper_open()

        # Lower to grab position
        pickup_pose = deepcopy(car_pose)
        pickup_pose.position.z -= car_info['grabHeight']

        self.conductor.get_logger().info(f'Lowering to pickup height: {pickup_pose.position.z}')
        await self.move_to_pose(pickup_pose)

        # Grab the car
        await self.gripper_set(car_info['width'])

        # Lift back up
        await self.move_to_pose(pre_pickup_pose)

    # -------------------------------------------------------------------------
    # Placing car on track

    def build_track_pose(self, track_offset: float, car_info: dict) -> PoseStamped:
        """Build the target pose on the track in track frame."""
        pose_st = PoseStamped()
        pose_st.header.frame_id = 'track'
        pose_st.header.stamp = rclpy.time.Time().to_msg()
        pose_st.pose.position.x = track_offset
        pose_st.pose.position.z = -1 * car_info['placeHeight']
        pose_st.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

        self.conductor.get_logger().info(f'Built track pose with offset {track_offset}')
        return pose_st

<<<<<<< HEAD
            baseFrameTrackPoseST.pose.position.z += 0.06
            baseFrameTrackPoseST.pose.orientation = Quaternion( # for testing
                x = 0.70710678,
                y = 0.70710678,
                z = 0.0,
                w = 0.0,
            )
            self.conductor.get_logger().info(f'baseFrameTrackPoseST orient is {baseFrameTrackPoseST.pose.orientation}')
            await self.interface.Planner.planCartesianPath(baseFrameTrackPoseST.pose, execImmediately=True)
=======
    async def place_car_on_track(self, track_pose_st: PoseStamped):
        """Move car from current position to track and release."""
        # Transform to base frame
        base_pose_st: PoseStamped = self.conductor.tf_buffer.transform(
            track_pose_st,
            'base',
            timeout=rclpy.duration.Duration(seconds=0)
        )
>>>>>>> 13aaa594d65ca22d4e54794e4fdde7b3c9aaa143

        # Move to position above track first
        pre_dropoff = deepcopy(base_pose_st)
        pre_dropoff.pose.position.z += 0.2

        self.conductor.get_logger().info('Moving to pre-dropoff position above track')
        await self.move_to_pose(pre_dropoff.pose)

        # Lower to place position
        place_pose = deepcopy(base_pose_st)
        place_pose.pose.position.z += 0.06
        place_pose.pose.orientation = self.TRACK_PLACE_QUAT

        self.conductor.get_logger().info('Lowering car onto track')
        await self.move_to_pose(place_pose.pose)

        # Release car
        await self.gripper_set(0.06)

    # -------------------------------------------------------------------------
    # Seat bogies

    async def seat_bogies(self, track_pose_st: PoseStamped, car_id: int):
        """Seat both bogies on the rails with a lift-and-place motion."""
        # Front bogie
        front_bogie_pose = await self.get_bogie_pose(track_pose_st, car_id, front=True)
        self.conductor.get_logger().info(f'Seating front bogie at {front_bogie_pose.pose.position}')
        await self.seat_single_bogie(front_bogie_pose)

        # Back bogie
        back_bogie_pose = await self.get_bogie_pose(track_pose_st, car_id, front=False)
        self.conductor.get_logger().info(f'Seating back bogie at {back_bogie_pose.pose.position}')
        await self.seat_single_bogie(back_bogie_pose)

    async def seat_single_bogie(self, bogie_pose_st: PoseStamped):
        """Grab a bogie, lift slightly, and reseat it on the rails."""
        lift_height = 0.003  # 3mm lift

        # Move to bogie
        await self.cartesian_move(bogie_pose_st.pose)

        # Grab bogie
        await self.gripper_set(self.BOGIE_WIDTH)

        # Lift slightly
        lifted_pose = deepcopy(bogie_pose_st)
        lifted_pose.pose.position.z += lift_height
        await self.cartesian_move(lifted_pose.pose)

        # Set back down
        await self.cartesian_move(bogie_pose_st.pose)

        # Release
        await self.gripper_set(0.06)

    async def get_bogie_pose(self, pose_st: PoseStamped, car_id: int, front: bool) -> PoseStamped:
        """Calculate bogie position in base frame."""
        car_info = self.carMeasurements[car_id]
        bogie_pose = deepcopy(pose_st)

        # Calculate X offset based on front or back
        if front:
            x_offset = car_info['length'] - car_info['bogieLength'] / 2
        else:
            x_offset = -(car_info['length'] + car_info['bogieLength'] / 2)

        bogie_pose.pose.position.x += x_offset
        bogie_pose.pose.position.z -= (car_info['carHeight'] + car_info['bogieHeight'])

        # Transform to base frame
        return self.conductor.tf_buffer.transform(bogie_pose, 'base')

    # -------------------------------------------------------------------------
    # Motion 

    async def move_to_pose(self, pose: Pose):
        """Plan and execute motion to a pose."""
        await self.interface.Planner.planPathToPoseMsg(pose, execImmediately=True)

    async def cartesian_move(self, pose: Pose):
        """Execute a cartesian (straight-line) move."""
        await self.interface.Planner.planCartesianPath([pose], execImmediately=True)

    async def gripper_open(self):
        """Open gripper fully."""
        await self.gripper_set(0.08)

    async def gripper_set(self, width: float):
        """Set gripper to specific width."""
        real_width = width - 0.0145
        await self.interface.Planner.operate_gripper_move(width=real_width)


    # Generating Car Info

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
    ) -> dict:
        """Generate a dict of car info."""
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