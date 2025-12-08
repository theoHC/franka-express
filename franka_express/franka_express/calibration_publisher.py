#!/usr/bin/env python3

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
import tf2_ros
import geometry_msgs.msg


class CalibrationPublisher(Node):
    def __init__(self):
        super().__init__('static_transform_publisher_delayed')

        # Transform parameters (from your static_transform_publisher arguments)
        # Robot by MSR Room Calibration
        self.translation = {
            'x': 0.06132081236833961,
            'y': 0.0015440741788427944,
            'z': -0.05168100301418838
        }
        self.rotation = {
            'x': -0.012635254537693045,
            'y': -0.7011918990817352,
            'z': 0.003944272479216695,
            'w': 0.7128497132772991
        }
        # Robot by Bathroom Calibration
        # self.translation = {
        #     'x': 0.04758583928418859,
        #     'y': 0.02189696439737926,
        #     'z': -0.05217979784811605
        # }
        # self.rotation = {
        #     'x': 0.003745565602510937,
        #     'y': -0.7023881909923577,
        #     'z': -0.0041234190722377025,
        #     'w':  0.7117722931583915
        # }
        self.parent_frame = 'fer_hand_tcp'
        self.child_frame = 'camera_link'


        self.broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        self.static_transform = geometry_msgs.msg.TransformStamped()

        self.publish_count = 0

        self.get_logger().info('Waiting 7 seconds before publishing transform...')
        self.start_timer = self.create_timer(7.0, self.start_publishing)
        self.timer = None

    def start_publishing(self):
        """Start the actual publishing timer after 7 seconds."""
        self.get_logger().info('Starting to publish static transform')
        self.start_timer.cancel()
        self.timer = self.create_timer(0.1, self.publish_transform)

    def publish_transform(self):
        """Publish the static transform repeatedly and stop after 100 publishes."""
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