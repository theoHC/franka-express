"""Uses motion planning interface to pick up an object."""

from geometry_msgs.msg import Pose

# from MoveItPythonAPI.motion_planning.motion_planning.motionplanninginterface import MotionPlanningInterface
from motion_planning.motionplanninginterface import MotionPlanningInterface

from geometry_msgs.msg import (
    TransformStamped, Point, Pose, PoseStamped, Quaternion)

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

import tf2_ros
from tf2_ros import (
    ConnectivityException,
    ExtrapolationException,
    LookupException,
)
from copy import deepcopy
import numpy as np

from franka_express import mapper, railer

from sensor_msgs.msg import JointState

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
            eename='fer_hand_tcp',
            groupname='fer_arm',
            basename='base',
            accel_factor=0.1,
            vel_factor=0.065,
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


        #### Testing Services 
        self.create_service(Empty, '/bogie', self.bogie_callback, callback_group=self.cbgroup)

        self.create_service(Empty, '/carheight', self.carheight_callback, callback_group=self.cbgroup)

        self.create_service(Empty, '/car_over_track', self.car_over_track_callback, callback_group=self.cbgroup)

        self.create_service(Empty, '/test_rail', self.test_rail_callback, callback_group=self.cbgroup)


    async def bogie_callback(self, req, res):
        """Bogie pose adjustment - hardcoded test."""
        bogie_pose = Pose()
        bogie_pose.position = Point(x=0.4, y=0.0, z=0.05)
        bogie_pose.orientation = self.railer.TRACK_PLACE_QUAT

        await self.railer.cartesian_move(bogie_pose)

        return res


    async def carheight_callback(self, req, res):
        """Car height adjustment - hardcoded test."""
        place_pose = Pose()
        place_pose.position = Point(x=0.4, y=0.0, z=0.1)
        place_pose.orientation = self.railer.TRACK_PLACE_QUAT

        await self.interface.Planner.planPathToPoseMsg(place_pose, execImmediately=True)

        return res

    async def car_over_track_callback(self, req, res):
        """Car over track - hardcoded test."""
        over_track_pose = Pose()
        over_track_pose.position = Point(x=0.4, y=0.0, z=0.3)
        over_track_pose.orientation = self.railer.TRACK_PLACE_QUAT

        await self.interface.Planner.planPathToPoseMsg(over_track_pose, execImmediately=True)

        return res
    
    async def test_rail_callback(self, req, res):
        """Test rail with hardcoded values."""
        cars = {
            1: np.array([0.4, 0.2, 0.0]),
        }
        track_frame = 'track'
        track_len = 0.2

        await self.railer.rail(cars, track_frame, track_len)

        return res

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

<<<<<<< HEAD
        # ready_config = JointState()
        # ready_config.name = [
        #     'fer_joint1',
        #     'fer_joint2',
        #     'fer_joint3',
        #     'fer_joint4',
        #     'fer_joint5',
        #     'fer_joint6',
        #     'fer_joint7'
        # ]
        # ready_config.position = self.interface.Planner.readyConfig
        # await self.interface.Planner.planPathToConfig(
        #     end=ready_config,
        #     execImmediately=True
        # )

=======
>>>>>>> 7b145255e1a20f34aa0a869dabd0175f411e0d5f
        car_dict, trackPose, trackLen = await self.mapper.Yolo_Scan_Scene()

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
