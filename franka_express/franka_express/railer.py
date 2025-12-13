"""Handle railing of cars."""

from copy import deepcopy
from time import sleep

from geometry_msgs.msg import (
    Point, Pose, PoseStamped, Quaternion)

import numpy as np

import rclpy
from rclpy.node import Node

# from scipy.spatial.transform import Rotation as R


class Railer:
    """Rails cars based on track location and car info."""

    DOWN_QUAT = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)
    TRACK_PLACE_QUAT = Quaternion(x=0.70710678, y=0.70710678, z=0.0, w=0.0)
    BOGIE_WIDTH = 0.023
    GRIPPER_OFFSET = 0.0345
    CAR_PICKUP_HEIGHT = .0465 + GRIPPER_OFFSET
    TRACK_HEIGHT = .0113

    def __init__(self, conductor: Node, interface):
        """Initialize railer."""
        self.conductor: Node = conductor
        self.interface = interface

        self.carMeasurements = {
            1: self.genCarInfo(
                .029, .045, .03, .0182, 0.048, True, 0.011, 0.03, 0.0
            ),  # 40 ft reefer
            2: self.genCarInfo(
                .0305, .048/2, .01, .0191, 0.055, True, 0.011, 0.03, 0.0
            ),  # nyc caboose
        }

    async def rail(self, cars, trackFrame: str):
        """
        Rail cars onto track.

        Given the approximate location of each car, find its exact location,
        pick it up, put it on a designated spot on the track, and align bogies
        with the rails.
        """
        trackDistances = [-.1, 0.07]

        for i, info in enumerate(cars.items()):
            car_id, approx_location = info

            car_info = self.carMeasurements[car_id]

            # Scan and locate the car
            car_pose = await self.scan_for_car(car_id, approx_location)

            # Pick up the car
            await self.pickup_car(car_pose, car_info)

            # Move car to track position
            track_offset = trackDistances[i]
            track_pose_st = self.build_track_pose(track_offset, car_info)
            await self.place_car_on_track(
                car_id=car_id,
                track_pose_st=track_pose_st)
            # Seat the bogies on the rails
            await self.seat_bogies(track_pose_st, car_id)
    # -------------------------------------------------------------------------
    # Scanning

    async def scan_for_car(
            self, car_id: int, approx_location: np.ndarray
    ) -> Pose:
        """
        Move to scan position and locate car with camera.

        Move to a pose such that the car is approximately aligned with the
        center of the camera frame in order to get the most accurate
        location information possible (e.g. mimize perspective distortion).
        """
        scan_height = 0.3
        # scan2_height = 0.3

        scan_pose = Pose()
        scan_pose.orientation = self.DOWN_QUAT
        scan_pose.position = Point(
            x=approx_location[0] - .06,
            y=approx_location[1],
            z=scan_height
        )

        await self.move_to_pose(scan_pose)

        # Use vision to get precise car pose
        reported_pose: Pose = self.conductor.mapper.Yolo_Scan_Car(car_id)

        return reported_pose

    # Picking up the car

    async def pickup_car(self, car_pose: Pose, car_info: dict):
        """Execute the car pickup sequence."""
        pre_pickup_height = 0.07

        # Move above the car
        pre_pickup_pose = deepcopy(car_pose)
        pre_pickup_pose.position.z = self.CAR_PICKUP_HEIGHT + pre_pickup_height

        self.conductor.get_logger().info('Moving to pre-pickup pose')
        await self.move_to_pose(pre_pickup_pose)

        # Open gripper
        self.conductor.get_logger().info('Opening gripper')
        await self.gripper_open()

        # Lower to grab position
        pickup_pose = deepcopy(car_pose)
        pickup_pose.position.z = self.CAR_PICKUP_HEIGHT

        self.conductor.get_logger().info(
            f'Lowering to pickup height: {pickup_pose.position.z}')
        await self.cartesian_move(pickup_pose)

        # # Grab the car
        await self.gripper_set(car_info['width'])
        # Lift back up
        await self.cartesian_move(pre_pickup_pose)

    # -------------------------------------------------------------------------
    # Placing car on track

    def build_track_pose(
            self, track_offset: float, car_info: dict
    ) -> PoseStamped:
        """Build the target pose on the track in track frame."""
        pose_st = PoseStamped()
        pose_st.header.frame_id = 'track'
        pose_st.header.stamp = rclpy.time.Time().to_msg()
        pose_st.pose.position.x = track_offset
        pose_st.pose.position.z = -1 * car_info['placeHeight']
        pose_st.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

        self.conductor.get_logger().info(
            f'Built track pose with offset {track_offset}')
        return pose_st

    async def place_car_on_track(self, car_id,  track_pose_st: PoseStamped):
        """Move car from current position to track and release."""
        # Transform to base frame
        base_pose_st: PoseStamped = self.conductor.tf_buffer.transform(
            track_pose_st,
            'base',
            timeout=rclpy.duration.Duration(seconds=0)
        )

        Joint = self.interface.Planner.readyConfig
        await self.interface.Planner.planPathToConfig(
            Joint,
            execImmediately=True
        )

        # base_pose_st.pose.position.x -= .0105

        # Move to position above track first
        pre_dropoff = deepcopy(base_pose_st)
        pre_dropoff.pose.position.z += 0.2

        self.conductor.get_logger().info(
            'Moving to pre-dropoff position above track')
        await self.move_to_pose(pre_dropoff.pose)

        # Lower to place position
        place_pose = deepcopy(base_pose_st)
        place_pose.pose.position.z = self.CAR_PICKUP_HEIGHT + self.TRACK_HEIGHT
        # place_pose.pose.orientation = self.TRACK_PLACE_QUAT

        self.conductor.get_logger().info('Lowering car onto track')
        await self.cartesian_move(place_pose.pose)

        # Release car
        await self.gripper_set(0.06)

    # -------------------------------------------------------------------------
    # Seat bogies

    async def seat_bogies(self, track_pose_st: PoseStamped, car_id: int):
        """Seat both bogies on the rails with a lift-and-place motion."""
        # Front bogie
        front_bogie_pose = await self.get_bogie_pose(
            track_pose_st, car_id, front=True)

        self.conductor.get_logger().info(
            f'Seating front bogie at {front_bogie_pose.pose.position}')
        await self.seat_single_bogie(front_bogie_pose)

        # Back bogie
        back_bogie_pose = await self.get_bogie_pose(
            track_pose_st, car_id, front=False)

        self.conductor.get_logger().info(
            f'Seating back bogie at {back_bogie_pose.pose.position}')
        await self.seat_single_bogie(back_bogie_pose)

        back_bogie_pose.pose.z = 0.3

        await self.cartesian_move(back_bogie_pose.pose)


    async def seat_single_bogie(self, bogie_pose_st: PoseStamped):
        """Grab a bogie, lift slightly, and reseat it on the rails."""
        lift_height = 0.007  # small lift

        # Move to bogie
        await self.cartesian_move(bogie_pose_st.pose)

        # Grab bogie
        await self.gripper_set(self.BOGIE_WIDTH + .0042)

        # Lift slightly
        lifted_pose = deepcopy(bogie_pose_st)
        lifted_pose.pose.position.z += lift_height
        await self.cartesian_move(lifted_pose.pose, vel_factor=0.05)

        await self.gripper_set(self.BOGIE_WIDTH - .001)

        await self.gripper_set(self.BOGIE_WIDTH + .0042)

        # add pause
        # Set back down

        lifted_pose = deepcopy(bogie_pose_st)
        lifted_pose.pose.position.z += .001

        await self.cartesian_move(bogie_pose_st.pose, vel_factor=.05)
        sleep(.5)

        # add pause
        # Release
        await self.gripper_set(0.06)

    async def get_bogie_pose(
            self, pose_st: PoseStamped, car_id: int, front: bool
    ) -> PoseStamped:
        """Calculate bogie position in base frame."""
        car_info = self.carMeasurements[car_id]
        bogie_pose = deepcopy(pose_st)

        # Calculate X offset based on front or back
        if front:
            x_offset = (car_info['length'])
        else:
            x_offset = -(car_info['length'])

        bogie_pose.pose.position.x += x_offset

        # Transform to base frame
        outpose: PoseStamped = self.conductor.tf_buffer.transform(
            bogie_pose, 'base')
        outpose.pose.position.z = .0435 + self.GRIPPER_OFFSET

        return outpose


    async def get_sideshove_pose(
            self, pose_st: PoseStamped, car_id: int) -> PoseStamped:
        """Calculate bogie position in base frame."""
        car_info = self.carMeasurements[car_id]
        shove_pose = deepcopy(pose_st)
        preshove_pose = deepcopy(pose_st)

        # Calculate X offset based on front or back
        y_offset = self.conductor.get_parameter(
            'shovedistance'
        ).get_parameter_value().double_value 

        shove_pose.pose.position.y = y_offset

        preshove_pose.pose.position.y = -.1

        # bogie_pose.pose.position.z

        # Transform to base frame
        outpose: PoseStamped = self.conductor.tf_buffer.transform(
            shove_pose, 'base')
        outpose.pose.position.z = self.conductor.get_parameter(
            'railheight'
        ).get_parameter_value().double_value + self.GRIPPER_OFFSET

        preoutpose: PoseStamped = self.conductor.tf_buffer.transform(
            preshove_pose, 'base')
        preoutpose.pose.position.z = self.conductor.get_parameter(
            'railheight'
        ).get_parameter_value().double_value + self.GRIPPER_OFFSET

        return preoutpose, outpose

    async def throw_switch(self, boxdict, SwitchFWD=True):
        """
        Take in the pose of the bounding box.

        Moves the bot to the initial position of the box with a dictionary
        Moves to a pose with an offset from the switch such that moving in a
        single direction will hit the switch
        """
        # Initialize hardcoded vars
        planning_board_height = 0.0193
        switch_offset_negy = 0.038  # y distance to lower part of box
        switch_offset_posy = 0.051  # y distance to upper part of box
        switch_lower_height = 0.048 + planning_board_height
        # switch_upper_height = 0.061 + planning_board_height

        waypoints = []

        # For testing going to just have it move to just over the switch
        switch_pose = Pose()
        switch_array = boxdict[3]  # Grabs the 7 vector value, 3 is the ID
        switch_pose.position.x = switch_array[0]
        switch_pose.position.y = switch_array[1]
        self.conductor.get_logger().info(f'Y pos is {switch_array[1]}')
        # TODO Remove 0.2 offset when done with testing
        switch_pose.position.z = switch_array[2] + 0.1 + self.GRIPPER_OFFSET
        switch_pose.orientation.x = 1.0
        switch_pose.orientation.y = 0.0
        switch_pose.orientation.z = 0.0
        switch_pose.orientation.w = 0.0
        # Keep the bot oriented with end effector down for now
        # Otherwise it could pass through the gap
        # switch_pose.orientation.x = switch_array[3]
        # switch_pose.orientation.y = switch_array[4]
        # switch_pose.orientation.z = switch_array[5]
        # switch_pose.orientation.w = switch_array[6]
        await self.interface.Planner.planPathToPoseMsg(
            switch_pose,  # In base frame, I confirmed
            execImmediately=True
        )
        # Now we plan cartesian path to just below the switch if its in FWD
        z_diff = (
            switch_pose.position.y + switch_offset_posy
            - switch_pose.position.y - switch_offset_negy
        )
        # The direction will be in the y, can ensure that with placement
        y_diff = (
            switch_pose.position.y + switch_offset_posy
            - switch_pose.position.y - switch_offset_negy
        )
        # slice each into 10 points
        start_y = switch_pose.position.y - switch_offset_negy
        start_z = switch_lower_height + self.GRIPPER_OFFSET
        for i in range(1, 10):
            dy = y_diff*(i/10)
            dz = z_diff*(i/10)
            # x is the same
            # Add to a list of waypoints to pass to Cartesian path
            # Will need to be poses
            way_pose = Pose()
            way_pose.position.x = switch_pose.position.x - 0.025  # 1 cm
            way_pose.position.y = start_y + dy
            way_pose.position.z = start_z + dz
            way_pose.orientation.x = 1.0
            way_pose.orientation.y = 0.0
            way_pose.orientation.z = 0.0
            way_pose.orientation.w = 0.0
            waypoints.append(way_pose)

        if not SwitchFWD:
            waypoints_rev = []
            self.conductor.get_logger().info('Reverse')
            for pose in reversed(waypoints):
                waypoints_rev.append(pose)
            waypoints = waypoints_rev
        # self.conductor.get_logger().info('flipping the switch')
        self.conductor.get_logger().info(f'First pose is {waypoints[0]}')
        start_flippingPose = Pose()
        start_flippingPose.position.x = switch_pose.position.x - 0.025
        start_flippingPose.position.y = start_y
        start_flippingPose.position.z = start_z + self.GRIPPER_OFFSET
        start_flippingPose.orientation.x = 1.0
        start_flippingPose.orientation.y = 0.0
        start_flippingPose.orientation.z = 0.0
        start_flippingPose.orientation.w = 0.0
        # Close the grippers
        await self.gripper_set(0.0)
        self.conductor.get_logger().info('moving to flipping pose')
        await self.interface.Planner.planCartesianPath(
            [start_flippingPose],
            execImmediately=True,
            orientation=True
        )
        sleep(3)
        self.conductor.get_logger().info('Flipping the switch')
        await self.interface.Planner.planCartesianPath(
            waypoints,
            execImmediately=True,
            orientation=True
            )
        sleep(6)
        waypoints_rev = []
        self.conductor.get_logger().info('Reverse')
        for pose in reversed(waypoints):
            waypoints_rev.append(pose)
        waypoints = waypoints_rev
        await self.interface.Planner.planCartesianPath(
            waypoints,
            execImmediately=True,
            orientation=True
            )

    # -------------------------------------------------------------------------
    # Motion

    async def move_to_pose(self, pose: Pose):
        """Plan and execute motion to a pose."""
        await self.interface.Planner.planPathToPoseMsg(
            pose, execImmediately=True, vel_factor=0.13)

    async def cartesian_move(self, pose: Pose, vel_factor=0.13):
        """Execute a cartesian (straight-line) move."""
        await self.interface.Planner.planCartesianPath(
            [pose], vel_factor, execImmediately=True, orientation=True)

    async def gripper_open(self):
        """Open gripper fully."""
        await self.gripper_set(0.08)

    async def gripper_set(self, width: float):
        """Set gripper to specific width."""
        real_width = width - 0.0145
        await self.interface.Planner.operate_gripper(width=real_width)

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
        bogieLength: float,
        bias: float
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
            'bogieLength': bogieLength,
            'bias': bias
        }
