"""Handle railing of cars."""

import transforms3d
import numpy as np
from geometry_msgs.msg import TransformStamped, PoseStamped
from motion_planning.motionplanninginterface import MotionPlanningInterface
import tf2_ros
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
            # get the target spot of the car
            trackfraction = i / (len(cars) + 1)

            trackoffsetlen = tracklen * trackfraction

            trackoffsetpose = PoseStamped()
            trackoffsetpose.header.frame_id = trackframe
            trackoffsetpose.pose.position.x = trackoffsetlen
            trackoffsetpose.pose.position.z = car['grabHeight']

            baseframetrackposest = self.conductor.tf_buffer.transform(
                trackoffsetpose, 'base'
            )

            # pick up the car
            # interface.

            pass
        pass
