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
from std_msgs.msg import Float64
from std_srvs.srv import Trigger


class Conductor(Node):
    """User node."""

    def __init__(self):
        """Set up motion planning interface and create service."""
        super().__init__('conductor')

        self.interface = MotionPlanningInterface(
            node=self,
            eename='custom_gripper',
            groupname='fer_arm',
            basename='base',
            accel_factor=0.1,
            vel_factor=0.055,
            max_cart_speed=0.2,
        )
        self.marker_frames = ['aruco_marker_6']
        self.cbgroup = MutuallyExclusiveCallbackGroup()

        self.tf_buffer = tf2_ros.Buffer()

        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        

        # Create service for cleaning the scene
        self.clean_client = self.create_client(Trigger, "/clean_scene")

        self.mapper = mapper.Mapper(self, self.interface)
        self.railer = railer.Railer(self, self.interface)
        self.create_service(Empty, '/choochoo', self.doTrainStuff, callback_group=self.cbgroup)
        self.delay_clearing = self.create_timer(5.0, self.clear_scene)
        
        self.create_service(Empty, '/scanscene', self.scanscene_callback, callback_group=self.cbgroup)

        self.create_service(Empty, '/scantrack', self.scantrack_callback, callback_group=self.cbgroup)

        self.create_subscription(Float64, '/carpinchtest', self.carpinchtest_callback, callback_group=self.cbgroup, qos_profile=10)
        self.pinched = False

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
        self.get_logger().info("starting to do train stuff")

        car_dict, approxTrack = await self.mapper.Yolo_Scan_Scene()

        approxTrack.position.z = 0.5
        approxTrack.orientation.x = 1.0
        approxTrack.orientation.y = 0.0
        approxTrack.orientation.z = 0.0
        approxTrack.orientation.w = 0.0

        await self.interface.Planner.planPathToPoseMsg(approxTrack, execImmediately=True)

        trackPose, trackLen = await self.mapper.scanTrack()

        self.get_logger().info(f'car dict is {car_dict}')
        await self.railer.rail(car_dict, trackPose, trackLen)
        return response

    async def scanscene_callback(self, req, res):
        """Testing function to initiate the scanning of the car"""
        if self.mapper.state == mapper.State.Idle:
            self.mapper.state = mapper.State.Scan
            self.mapper.dobuffer = False
        else :
            self.mapper.state = mapper.State.Idle
            self.mapper.dobuffer = True

        return res
    
    async def scantrack_callback(self, req, res):
        """Testing function to initiate the scanning of the car"""
        if self.mapper.state == mapper.State.Idle:
            self.mapper.state = mapper.State.Track
            self.mapper.dobuffer = False
        else :
            self.mapper.state = mapper.State.Idle
            self.mapper.dobuffer = True

        return res

    async def carpinchtest_callback(self, width: Float64):
        await self.railer.railer_gripperop(width.data)

    def genCarApproxTag(
        self,
        type,
        approxpoint
    ):
        """Generate a dict of car info."""
        return {
            'type': type,
            'approxpoint': approxpoint
        }

def main(args=None):
    """User Node."""
    rclpy.init(args=args)
    node = Conductor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
