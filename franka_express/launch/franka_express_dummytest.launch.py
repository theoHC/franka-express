import os
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_demo_launch
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource, AnyLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node
import launch_ros
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    description = LaunchDescription()

    moveit_config = MoveItConfigsBuilder(
        'fer', package_name='franka_fer_moveit_config'
    ).to_moveit_configs()
    description = generate_demo_launch(moveit_config)

    pkgPath = launch_ros.substitutions.FindPackageShare(
        package='franka_express'
    ).find('franka_express')

    yamlPath = os.path.join(pkgPath, 'config/planning_scene.yaml')

    description.add_action(
        Node(
            package='franka_express',
            executable='trainhandler',
            parameters=[yamlPath, {'scene': yamlPath}],
        )
    )

    # description.add_action(
    #     Node(
    #         package='aruco_tracker',
    #         executable='aruco_node',
    #         name='aruco_node',
    #         parameters=[{
    #             'marker_size': 0.036,
    #             'aruco_dictionary_id': 'DICT_4X4_1000',
    #             'image_topic': '/camera/camera/color/image_raw',
    #             'camera_info_topic': '/camera/camera/color/camera_info',
    #             'camera_frame': 'camera_color_optical_frame',
    #             'publish_tf': True,
    #             'marker_ids': [6, 8],
    #         }]
    #     ))
    handeye_launch = os.path.join(pkgPath, 'launch', 'publish_calibration.launch.xml')
    description.add_action(
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(handeye_launch)
        )
    )
    # description.add_action(
    #     IncludeLaunchDescription(
    #             PythonLaunchDescriptionSource(aruco_launch),
    #             launch_arguments={
    #                 'ros_args': '--ros-args --log-level WARN',

    #             }.items()
    #         ))

    realsense_pkg = FindPackageShare('realsense2_camera').find('realsense2_camera')
    realsense_launch = os.path.join(realsense_pkg, 'launch', 'rs_launch.py')

    description.add_action(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(realsense_launch),
            launch_arguments={
                'ros_args': '--ros-args --log-level WARN',
                'align_depth.enable': 'true'
            }.items()
        )
    )#align_depth.enable <- if we need the realsense itself to align frames in time

    return description
