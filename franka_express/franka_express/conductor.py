"""Uses motion planning interface to pick up an object."""

from geometry_msgs.msg import Pose

# from MoveItPythonAPI.motion_planning.motion_planning.motionplanninginterface import MotionPlanningInterface
from motion_planning.motionplanninginterface import MotionPlanningInterface


import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

import tf2_ros
from tf2_ros import (
    ConnectivityException,
    ExtrapolationException,
    LookupException,
)

from franka_express import mapper, railer

from std_srvs.srv import Empty
from std_srvs.srv import Trigger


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
            vel_factor=0.045,
            max_cart_speed=0.2,
        )
        self.marker_frames = ['aruco_marker_8', 'aruco_marker_6']
        self.cbgroup = MutuallyExclusiveCallbackGroup()

        self.tf_buffer = tf2_ros.Buffer()

        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_service(Empty, '/choochoo', self.doTrainStuff, callback_group=self.cbgroup)

        # Create service for cleaning the scene
        self.clean_client = self.create_client(Trigger, "/clean_scene")

        self.mapper = mapper.Mapper(self, self.interface)
        self.railer = railer.Railer(self, self.interface)

        self.delay_clearing = self.create_timer(5.0, self.clear_scene)
        # self.set_scene = self.create_timer(4.0, self.load_scene)
    # Citation CHAT GPT
    def clear_scene(self):
        '''Clears the scene after a delay.'''
        self.clean_client.call_async(Trigger.Request())
        # END CITATION
        self.delay_clearing.cancel()

    # def load_scene(self):
    #     '''Calls the load scene function from planningscene.'''
    #     self.interface.scene.LoadScene()
    #     self.set_scene.cancel()


    async def doTrainStuff(self, request, response):
        """Do all the train stuff."""
        car_dict_list, track_frame, tracklen = await self.mapper.arucomap(
            self.marker_frames
        )
        await self.railer.rail(car_dict_list, track_frame, tracklen)
        return response

    def genCarInfo(
        self,
        framename: str,
        length: float,
        grabHeight: float,
        height: float,
        hasBogies: bool,
    ):
        """Generate a dict of car info."""
        return {
            'frame': framename,
            'length': length,
            'grabHeight': grabHeight,
            'height': height,
            'hasBogies': hasBogies,
        }


def main(args=None):
    """User Node."""
    rclpy.init(args=args)
    node = Conductor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
