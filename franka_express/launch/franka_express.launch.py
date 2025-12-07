import os
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_moveit_rviz_launch
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource, AnyLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node
import launch_ros
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder(
        'fer', package_name='franka_fer_moveit_config'
    ).to_moveit_configs()
    description = generate_moveit_rviz_launch(moveit_config)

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
    #     )
    # )
    # aruco_pkg = FindPackageShare('aruco_tracker').find('aruco_tracker')
    # aruco_launch = os.path.join(aruco_pkg, 'launch', 'aruco.launch.py')
    description.add_action(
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
        ))
    # handeye_launch = os.path.join(pkgPath, 'launch', 'publish_calibration.launch.xml')
    # description.add_action(
    #     IncludeLaunchDescription(
    #         AnyLaunchDescriptionSource(handeye_launch)
    #     )
    # )
    # description.add_action(
    #     IncludeLaunchDescription(
    #             PythonLaunchDescriptionSource(aruco_launch),
    #             launch_arguments={
    #                 'ros_args': '--ros-args --log-level WARN',

    #             }.items()
    #         ))

    realsense_pkg = FindPackageShare('realsense2_camera').find('realsense2_camera')
    realsense_launch = os.path.join(realsense_pkg, 'launch', 'rs_launch.py')
    
    # Value was 0.103 btw fer_hand_tcp and fer_hand
    # Value of custom gripper offset is 0.035
    description.add_action(
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_camera_color_optical_frame_fer_hand_tcp',
            arguments=[
                '0.06132081236833961',
                '0.0015440741788427944',
                '-0.05168100301418838',
                '-0.012635254537693045',
                '-0.7011918990817352',
                '0.003944272479216695',
                '0.7128497132772991',
                'camera_link',
                'fer_hand_tcp'
            ],
            output='screen'
        )
    )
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
