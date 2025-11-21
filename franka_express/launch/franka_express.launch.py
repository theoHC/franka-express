import os
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_moveit_rviz_launch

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

    # publish the transforms from calibration
    description.add_action(
        Node(
            package='easy_handeye2',
            executable='handeye_publisher',
        )
    )
    return description
