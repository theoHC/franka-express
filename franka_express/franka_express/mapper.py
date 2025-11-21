"""Handle mapping stage."""

import rclpy
from rclpy.node import Node

from tf2_ros.transform_broadcaster import TransformBroadcaster, TransformStamped


class Mapper:
    """Object for determining contents and arrangement of scene."""

    def __init__(self, node: Node, interface):
        """Initialize mapper."""
        self.node = node
        self.interface = interface
        self.tf_buffer = self.node.tf_buffer
        self.tf_listener = self.node.tf_listener
        self.tf_broadcaster = TransformBroadcaster(node)

    async def arucomap(self, markerframe):
        """
        Find aruco-tagged train cars and track section.

        Track and train information will be pre-measured and assigned based on
        tag ID.

        Returns
        -------
        List of car info dicts:
        list car dicts
        String name of track frame
        Float length of track

        """
        # Testing
        # Command robot to move where it can see the entire scene
        # Aruco marker 6 is the track and 4 is the car
        try:
            t = self.tf_buffer.lookup_transform(
                'camera_link',
                'aruco_marker_6',
                rclpy.time.Time()
            )
            x_pos = t.transform.translation.x
            self.node.get_logger().info(f'x pos {x_pos}')
        except Exception:
            self.node.get_logger().info("waiting for transform")
        track_frame = 'aruco_marker_6'
        tracklen = 0.22  # Meters
        car_dict = self.node.genCarInfo(
            markerframe,
            0.22,
            0.17,
            0.41,
            False
        )
        return car_dict, track_frame, tracklen

    async def send_frozen_transform(self, marker_frame):
        """Publishes a tf transform with the new parent as base.

        Essentially gets an existing transform copies/moves it to below base
        """
        try:
            t = self.tf_buffer.lookup_transform(
                'base',
                marker_frame,
                rclpy.time.Time()
            )
            x = t.transform.translation.x
            y = t.transform.translation.y
            z = t.transform.translation.z
            r = t.transform.rotation.x
            p = t.transform.rotation.y
            y = t.transform.rotation.z
            w = t.transform.rotation.w

            now = self.node.get_clock().now()
            t = TransformStamped()
            t.header.stamp = now.to_msg()
            t.header.frame_id = 'base'
            t.child_frame_id = f'{marker_frame}_frozen'
            t.transform.translation.x = x
            t.transform.translation.y = y
            t.transform.translation.z = z
            t.transform.rotation.x = r
            t.transform.rotation.y = p
            t.transform.rotation.z = y
            t.transform.rotation.w = w
            self.tf_broadcaster.sendTransform(t)
        except Exception:
            self.node.get_logger().info('no transform found')


def main(args=None):
    """Mapper Node."""
    rclpy.init(args=args)
