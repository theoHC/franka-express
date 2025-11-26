import os
import pathlib
import yaml
from easy_handeye2_msgs.msg import (
    HandeyeCalibration,
    HandeyeCalibrationParameters,
)
from rclpy.node import Node, ParameterDescriptor, ParameterType
from rosidl_runtime_py import set_message_fields, message_to_yaml
from ament_index_python.packages import get_package_share_directory
from . import CALIBRATIONS_DIRECTORY


# Get the source directory path instead of install directory
def get_save_path():
    """Get the source directory by finding the workspace root"""
    try:
        package_share_dir = get_package_share_directory('franka_express')
        # Extract workspace path by going up from install directory
        workspace_path = package_share_dir.split('/install/')[0]
        return os.path.join(workspace_path, 'src/final-project-north-western-northwestern/franka_express')
    except Exception as e:
        raise RuntimeError(f'Could not determine workspace path: {e}')


# Get the source directory path instead of install directory
def get_load_path():
    """Get the source directory by finding the workspace root"""
    try:
        package_share_dir = get_package_share_directory('franka_express')
        # Extract workspace path by going up from install directory
        workspace_path = package_share_dir.split('/install/')[0]
        return os.path.join(
            workspace_path,
            'src',
            'final-project-north-western-northwestern/franka_express',
        )
    except Exception as e:
        raise RuntimeError(f'Could not determine workspace path: {e}')


def get_load_calibration_file_path(name: str = 'franka_calib') -> str:
    """Get the calibration file path based on calibration name"""
    return os.path.join(get_load_path(), 'config', f'{name}_calibration.yaml')


def get_save_calibration_file_path(name: str = 'franka_calib') -> str:
    """Get the calibration file path based on calibration name"""
    return os.path.join(get_save_path(), 'config', f'{name}_calibration.yaml')


LOAD_CALIBRATION_FILE = get_load_calibration_file_path()

SAVE_CALIBRATION_FILE = get_load_calibration_file_path()


def filepath_for_calibration(name) -> pathlib.Path:
    return CALIBRATIONS_DIRECTORY / f'{name}.calib'


class HandeyeCalibrationParametersProvider:
    def __init__(self, node: Node):
        self.node = node
        # declare and read parameters
        self.node.declare_parameter(
            'name',
            'franka_calib',
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING
            ),
        )
        self.node.declare_parameter(
            'calibration_type',
            '',
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING
            ),
        )
        self.node.declare_parameter(
            'robot_base_frame',
            '',
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING
            ),
        )
        self.node.declare_parameter(
            'robot_effector_frame',
            '',
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING
            ),
        )
        self.node.declare_parameter(
            'tracking_base_frame',
            '',
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING
            ),
        )
        self.node.declare_parameter(
            'tracking_marker_frame',
            '',
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING
            ),
        )
        self.node.declare_parameter('freehand_robot_movement', True)

    def read(self):
        ret = HandeyeCalibrationParameters(
            name=self.node.get_parameter('name')
            .get_parameter_value()
            .string_value,
            calibration_type=self.node.get_parameter('calibration_type')
            .get_parameter_value()
            .string_value,
            robot_base_frame=self.node.get_parameter('robot_base_frame')
            .get_parameter_value()
            .string_value,
            robot_effector_frame=self.node.get_parameter(
                'robot_effector_frame'
            )
            .get_parameter_value()
            .string_value,
            tracking_base_frame=self.node.get_parameter('tracking_base_frame')
            .get_parameter_value()
            .string_value,
            tracking_marker_frame=self.node.get_parameter(
                'tracking_marker_frame'
            )
            .get_parameter_value()
            .string_value,
            freehand_robot_movement=self.node.get_parameter(
                'freehand_robot_movement'
            )
            .get_parameter_value()
            .bool_value,
        )
        return ret


def load_calibration(name: str = 'franka_calib') -> HandeyeCalibration:
    """Load calibration from config/{name}_calibration.yaml"""
    calibration_file = get_load_calibration_file_path(name)
    with open(calibration_file) as f:
        data = yaml.full_load(f.read())

    ret = HandeyeCalibration()
    # Handle nested structure with 'parameters' and 'transform' keys
    if 'parameters' in data:
        set_message_fields(ret, data)
    else:
        set_message_fields(ret, data)
    return ret


def save_calibration(
    calibration: HandeyeCalibration, name: str = 'franka_calib'
) -> pathlib.Path:
    """Save calibration to config/{name}_calibration.yaml"""
    calibration_file = get_save_calibration_file_path(name)
    config_dir = os.path.dirname(calibration_file)
    if not os.path.exists(config_dir):
        os.makedirs(config_dir)

    with open(calibration_file, 'w') as f:
        f.write(message_to_yaml(calibration))
    return calibration_file


def publish_calibration(
    node: Node,
    publisher,
    calibration: HandeyeCalibration,
    name: str = 'default',
) -> None:
    """Save calibration and publish it via the provided publisher"""
    # Save to file
    save_calibration(calibration, name)
    # Publish the calibration
    publisher.publish(calibration)
    node.get_logger().info(f"Calibration '{name}' saved and published")


def load_and_publish_calibration(
    node: Node, publisher, name: str = 'default'
) -> None:
    """Load calibration from file and publish it via the provided publisher"""
    calibration = load_calibration(name)
    publisher.publish(calibration)
    node.get_logger().info(f"Calibration '{name}' loaded and published")
