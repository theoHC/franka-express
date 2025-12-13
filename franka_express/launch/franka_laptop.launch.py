"""Launch file to run on just a laptop with no robot arm."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description."""
    robot_ip = LaunchConfiguration('robot_ip')

    # Package paths
    franka_express_pkg = FindPackageShare(
        'franka_express'
    ).find('franka_express')
    moveit_pkg = FindPackageShare(
        'franka_fer_moveit_config'
    ).find('franka_fer_moveit_config')
    realsense_pkg = FindPackageShare(
        'realsense2_camera'
    ).find('realsense2_camera')

    yaml_path = os.path.join(
        franka_express_pkg, 'config', 'planning_scene.yaml'
    )

    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='panda0.robot'),

        # MoveIt demo launch
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(moveit_pkg, 'launch', 'demo.launch.py')
            ),
            launch_arguments={'robot_ip': robot_ip}.items()
        ),

        # Train handler node
        Node(
            package='franka_express',
            executable='trainhandler',
            name='conductor',
            parameters=[yaml_path, {'scene': yaml_path}],
        ),

        # Aruco tracker node
        Node(
            package='aruco_tracker',
            executable='aruco_node',
            name='aruco_node',
            parameters=[{
                'marker_size': 0.036,
                'aruco_dictionary_id': 'DICT_4X4_1000',
                'image_topic': '/camera/camera/color/image_raw',
                'camera_info_topic': '/camera/camera/color/camera_info',
                'camera_frame': 'camera_color_optical_frame',
                'publish_tf': True,
                'marker_ids': [6, 8],
            }]
        ),

        # Calibration publisher node
        Node(
            package='franka_express',
            executable='calibration_publisher',
            name='calibration_publisher',
            output='screen'
        ),

        # Realsense camera launch
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(realsense_pkg, 'launch', 'rs_launch.py')
            ),
            launch_arguments={
                'align_depth.enable': 'true'
            }.items()
        ),
    ])
