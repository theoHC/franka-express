import os
import pathlib
import yaml
from easy_handeye2_msgs.msg import HandeyeCalibration, HandeyeCalibrationParameters
from rclpy.node import Node, ParameterDescriptor, ParameterType
from rosidl_runtime_py import set_message_fields, message_to_yaml
from ament_index_python.packages import get_package_prefix

from . import CALIBRATIONS_DIRECTORY


pkg_prefix = get_package_prefix('easy_handeye2')

# Extract workspace path
workspace_path = pkg_prefix.split('/install/')[0]
config_path = (
    f'{workspace_path}'
    '/src/FrankaFinalProject'
    '/franka_express/config/calibration.yaml'
)

CALIBRATION_FILE = config_path

def filepath_for_calibration(name) -> pathlib.Path:
    return CALIBRATIONS_DIRECTORY / f'{name}.calib'

class HandeyeCalibrationParametersProvider:
    def __init__(self, node: Node):
        self.node = node
        # declare and read parameters
        self.node.declare_parameter('name', '',  descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING))
        self.node.declare_parameter('calibration_type', '', descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING))
        self.node.declare_parameter('robot_base_frame', '', descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING))
        self.node.declare_parameter('robot_effector_frame', '', descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING))
        self.node.declare_parameter('tracking_base_frame', '', descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING))
        self.node.declare_parameter('tracking_marker_frame', '', descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING))
        self.node.declare_parameter('freehand_robot_movement', True)

    def read(self):
        ret = HandeyeCalibrationParameters(
            name=self.node.get_parameter('name').get_parameter_value().string_value,
            calibration_type=self.node.get_parameter('calibration_type').get_parameter_value().string_value,
            robot_base_frame=self.node.get_parameter('robot_base_frame').get_parameter_value().string_value,
            robot_effector_frame=self.node.get_parameter('robot_effector_frame').get_parameter_value().string_value,
            tracking_base_frame=self.node.get_parameter('tracking_base_frame').get_parameter_value().string_value,
            tracking_marker_frame=self.node.get_parameter('tracking_marker_frame').get_parameter_value().string_value,
            freehand_robot_movement=self.node.get_parameter('freehand_robot_movement').get_parameter_value().bool_value,
        )
        return ret

def load_calibration() -> HandeyeCalibration:
    """Load calibration from config/calibration.yaml"""
    with open(CALIBRATION_FILE) as f:
        m = yaml.full_load(f.read())
    ret = HandeyeCalibration()
    set_message_fields(ret, m)
    return ret

def save_calibration(calibration: HandeyeCalibration) -> pathlib.Path:
    """Save calibration to config/calibration.yaml"""
    config_dir = CALIBRATION_FILE
    if not os.path.exists(config_dir):
        os.makedirs(config_dir)
    
    with open(CALIBRATION_FILE, 'w') as f:
        f.write(message_to_yaml(calibration))
    return CALIBRATION_FILE