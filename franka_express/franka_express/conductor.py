"""Uses motion planning interface to pick up an object."""

from geometry_msgs.msg import Pose
# from MoveItPythonAPI.motion_planning.motion_planning.motionplanninginterface import MotionPlanningInterface
from motion_planning.motionplanninginterface import MotionPlanningInterface


import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

from std_srvs.srv import Empty


class Conductor(Node):
    """User node."""

    def __init__(self):
        """Set up motion planning interface and create service."""
        super().__init__('conductor')

        self.interface = MotionPlanningInterface(
            node=self,
            eename='fer_hand_tcp',
            groupname='fer_arm',
            basename='base',
            accel_factor=0.1,
            vel_factor=0.1,
            max_cart_speed=0.2,
        )
        self.callback = MutuallyExclusiveCallbackGroup()

        


def main(args=None):
    """User Node."""
    rclpy.init(args=args)
    node = Conductor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
