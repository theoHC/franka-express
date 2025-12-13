"""Calibration publisher class."""
# !/usr/bin/env python3


import geometry_msgs.msg

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

import tf2_ros


class CalibrationPublisher(Node):
    """Class to publish our calibration."""

    """Class for calibration publisher."""

    def __init__(self):
        """Initialize variables, services, and callbacks."""
        """Define the translations and rotations."""
        super().__init__('static_transform_publisher_delayed')

        # Transform parameters (from your static_transform_publisher arguments)
        # Robot by MSR Room Calibration
        self.translation = {
            'x': 0.050558,
            'y': 0.018933,
            'z': -0.049196
        }
        self.rotation = {
            'x': -0.001211,
            'y': -0.694999,
            'z': 0.002439,
            'w': 0.719005
        }
        # Robot by Bathroom Calibration
        # self.translation = {
        #     'x': 0.049458,
        #     'y': 0.018737,
        #     'z': -0.047898
        # }
        # self.rotation = {
        #     'x':  0.008827,
        #     'y': -0.702255,
        #     'z': -0.006788,
        #     'w':  0.711838
        # }
        self.parent_frame = 'fer_hand_tcp'
        self.child_frame = 'camera_link'

        self.broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        self.static_transform = geometry_msgs.msg.TransformStamped()

        self.publish_count = 0

        self.get_logger().info('Wait 7 seconds before publishing transform...')
        self.start_timer = self.create_timer(7.0, self.start_publishing)
        self.timer = None

    def start_publishing(self):
        """Start the actual publishing timer after 7 seconds."""
        self.get_logger().info('Starting to publish static transform')
        self.start_timer.cancel()
        self.timer = self.create_timer(0.1, self.publish_transform)

    def publish_transform(self):
        """Publish the static transform after 100 publishes."""
        if self.publish_count >= 100:
            self.get_logger().info('Finished publishing 100 transforms')
            self.timer.cancel()
            return

        self.static_transform.header.stamp = self.get_clock().now().to_msg()
        self.static_transform.header.frame_id = self.parent_frame
        self.static_transform.child_frame_id = self.child_frame

        self.static_transform.transform.translation.x = self.translation['x']
        self.static_transform.transform.translation.y = self.translation['y']
        self.static_transform.transform.translation.z = self.translation['z']

        self.static_transform.transform.rotation.x = self.rotation['x']
        self.static_transform.transform.rotation.y = self.rotation['y']
        self.static_transform.transform.rotation.z = self.rotation['z']
        self.static_transform.transform.rotation.w = self.rotation['w']

        self.broadcaster.sendTransform(self.static_transform)
        self.publish_count += 1


def main(args=None):
    """Run the main loop."""
    rclpy.init(args=args)

    node = CalibrationPublisher()

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()


if __name__ == '__main__':
    main()
