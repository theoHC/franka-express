"""Uses motion planning interface to pick up an object."""

# from cv_bridge import CvBridge
from franka_express import mapper, railer

from geometry_msgs.msg import Point, Pose

from motion_planning.motionplanninginterface import MotionPlanningInterface

import numpy as np

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

from scipy.spatial.transform import Rotation as R

from sensor_msgs.msg import Image

# from sensor_msgs.msg import JointState

from std_msgs.msg import Float64

from std_srvs.srv import Empty, Trigger

import time 

import tf2_ros
# from tf2_ros import (
#     ConnectivityException,
#     ExtrapolationException,
#     LookupException,
# )
# from copy import deepcopy


class Conductor(Node):
    """User node."""

    def __init__(self):
        """Set motion planning interface, create services and subscriptions."""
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

        self.declare_parameter('railheight', 0.0623)  # default 0.1
        self.railheight = self.get_parameter(
            'railheight'
        ).get_parameter_value().double_value

        self.declare_parameter('shovedistance', -0.018)
        self.shovedistance = self.get_parameter(
            'shovedistance'
        ).get_parameter_value().double_value

        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Create service for cleaning the scene
        self.clean_client = self.create_client(Trigger, '/clean_scene')

        self.mapper = mapper.Mapper(self, self.interface)
        self.railer = railer.Railer(self, self.interface)
        self.create_service(
            Empty,
            '/choochoo',
            self.doTrainStuff,
            callback_group=self.cbgroup
        )
        self.delay_clearing = self.create_timer(5.0, self.clear_scene)

        self.create_service(
            Empty,
            '/scanscene',
            self.scanscene_callback,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/scantrack',
            self.scantrack_callback,
            callback_group=self.cbgroup
        )

        self.create_subscription(
            Float64,
            '/carpinchtest',
            self.carpinchtest_callback,
            callback_group=self.cbgroup,
            qos_profile=10
        )
        self.pinched = False

        # Testing Services
        self.create_service(
            Empty,
            '/bogie',
            self.bogie_callback,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/carheight',
            self.carheight_callback,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/car_over_track',
            self.car_over_track_callback,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/test_rail',
            self.test_rail_callback,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/test_orientation',
            self.test_orientation_callback,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/pickup_car',
            self.test_pickup_car,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/test_switch',
            self.test_switch,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/test_shove',
            self.test_shove_alignment,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/test_shove_height',
            self.test_shove_height,
            callback_group=self.cbgroup
        )

        self.create_service(
            Empty,
            '/place_on_track',
            self.test_shove_height,
            callback_group=self.cbgroup
        )


        self.last_image = None

        self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.image_callback,
            qos_profile=10,
        )


    def image_callback(self, msg):
        """Get the images from the cv2 pipeline."""
        self.last_image = msg

        # Optional: compute orientation continuously here
        cv_img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        results = self.model(cv_img, conf=self.confidence, verbose=False)
        quat = self.mapper.QuatFromLongEdge(results)
        r = R.from_quat(quat)
        self.current_yaw = r.as_euler('xyz')[2]

    async def test_pickup_car(self, req, res):
        """Test car pickup."""
        carID = 2

        Joint = self.interface.Planner.readyConfig

        await self.interface.Planner.planPathToConfig(
            Joint,
            execImmediately=True,
            vel_factor=0.2
        )

        carDict = await self.mapper.scan_car_area()
        pose = await self.railer.scan_for_car(carID, carDict[carID])
        await self.railer.pickup_car(pose, self.railer.carMeasurements[carID])

        return res
    
    async def test_shove_alignment(self, req, res):
        """Test car shove alignment."""        
        carID = 1
        track_pose_st = self.railer.build_track_pose(0, self.railer.carMeasurements[carID])
        carID = 1
        trackDistances = [-.1, 0.07]
        car_info = self.railer.carMeasurements[carID]

        Joint = self.interface.Planner.readyConfig

        await self.interface.Planner.planPathToConfig(
            Joint,
            execImmediately=True,
            vel_factor=0.2
        )

        await self.mapper.Yolo_Scan_Scene()

        carDict = await self.mapper.scan_car_area()
        pose = await self.railer.scan_for_car(carID, carDict[carID])
        await self.railer.pickup_car(pose, self.railer.carMeasurements[carID])
        # track_offset = trackDistances[0]
        track_pose_st = self.railer.build_track_pose(0, car_info)
        prepose, shovepose = await self.railer.get_sideshove_pose(track_pose_st, carID)

        await self.interface.Planner.planPathToPoseMsg(prepose, execImmediately=True)

        await self.interface.Planner.planCartesianPath(
            [shovepose.pose],
            execImmediately=True,
            orientation=True
        )

        shovepose.pose.position.z = .1

        await self.interface.Planner.planCartesianPath(
            [shovepose.pose],
            execImmediately=True,
            orientation=True
        )

        return res
    
    async def test_shove_height(self, req, res):
        """Test car shove alignment."""
        carID = 1
        track_pose_st = self.railer.build_track_pose(0, self.railer.carMeasurements[carID])
        prevPose, shovePose = await self.railer.get_sideshove_pose(track_pose_st, carID)
        await self.railer.cartesian_move(prevPose.pose)
        time.sleep(2)
        await self.railer.cartesian_move(shovePose.pose)

        await self.railer.cartesian_move(prevPose.pose)

        return res
    
    async def place_on_track(self, req, res):
        carID = 1
        track_pose_st = self.railer.build_track_pose(0, self.railer.carMeasurements[carID])
        await self.railer.place_car_on_track(1, track_pose_st)

    async def test_orientation_callback(self, req, res):
        """Test orientation."""
        if self.current_yaw is None:
            self.get_logger().warn('Orientation not computed yet!')
            return res

        return res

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

        await self.interface.Planner.planPathToPoseMsg(
            place_pose, execImmediately=True
        )

        return res

    async def car_over_track_callback(self, req, res):
        """Car over track - hardcoded test."""
        over_track_pose = Pose()
        over_track_pose.position = Point(x=0.4, y=0.0, z=0.3)
        over_track_pose.orientation = self.railer.TRACK_PLACE_QUAT

        await self.interface.Planner.planPathToPoseMsg(
            over_track_pose, execImmediately=True
        )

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
        """Clear the planning scene after a delay."""
        self.clean_client.call_async(Trigger.Request())
        # END CITATION
        self.delay_clearing.cancel()

    # def load_scene(self):
    #     '''Calls the load scene function from planningscene.'''
    #     self.interface.scene.LoadScene()
    #     self.set_scene.cancel()

    async def doTrainStuff(self, req, res):
        """Service callback to run the complete activity of the project."""
        self.get_logger().info('starting to do train stuff')
        Joint = self.interface.Planner.readyConfig
        await self.interface.Planner.planPathToConfig(
            Joint,
            execImmediately=True,
            vel_factor=.5
        )

        _, trackPose = await self.mapper.Yolo_Scan_Scene()
        car_dict = await self.mapper.scan_car_area()
        self.get_logger().info(f'car dict is {car_dict}')
        await self.railer.rail(car_dict, trackPose)
        # After all the track are railed and coupled
        # Call Throw Switch in railer
        # Going to add a coupler function here
        return res

    async def scanscene_callback(self, req, res):
        """Test function to initiate the scanning of the car."""
        if self.mapper.state == mapper.State.Idle:
            self.mapper.state = mapper.State.Scan
            self.mapper.dobuffer = False
        else:
            self.mapper.state = mapper.State.Idle
            self.mapper.dobuffer = True

        return res

    async def scantrack_callback(self, req, res):
        """Test function to initiate the scanning of the car."""
        if self.mapper.state == mapper.State.Idle:
            self.mapper.state = mapper.State.Track
            self.mapper.dobuffer = False
        else:
            self.mapper.state = mapper.State.Idle
            self.mapper.dobuffer = True

        return res

    async def carpinchtest_callback(self, width: Float64):
        """Test car pinch."""
        await self.railer.railer_gripperop(width.data)

    async def test_switch(self, req, res):
        """Test throwing the switch."""
        boxdict = await self.mapper.scan_box()
        self.mapper.confidence = 0.3

        self.get_logger().info(f'Box dict is {boxdict}')
        await self.railer.throw_switch(boxdict=boxdict, SwitchFWD=True)
        return res

    def genCarApproxTag(
        self,
        car_type,
        approxpoint
    ):
        """Generate a dict of car info."""
        return {
            'type': car_type,
            'approxpoint': approxpoint
        }


def main(args=None):
    """User Node."""
    rclpy.init(args=args)
    node = Conductor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
