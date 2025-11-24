"""Handle mapping stage."""

import rclpy
from rclpy.node import Node
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from tf2_ros.transform_broadcaster import (
    TransformBroadcaster,
    TransformStamped,
)


class Mapper:
    """Object for determining contents and arrangement of scene."""

    def __init__(self, node: Node, interface):
        """Initialize mapper."""
        self.node = node
        self.interface = interface
        self.tf_buffer = self.node.tf_buffer
        self.tf_broadcaster = TransformBroadcaster(node)

    async def arucomap(self, markerframes):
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
        # self.interface.planPathToPose()  # Need location
        # Aruco marker 6 is the track and 4 is the car
        car_dict_list = []
        track_frame = 'aruco_marker_4_frozen'
        tracklen = 0.22  # Meters
        for marker in markerframes:  # string in a list of strings
            self.node.get_logger().info(f"marker frame is {marker}")
            car_dict = self.node.genCarInfo(marker, 0.22, 0.17, 0.41, False)
            car_dict_list.append(car_dict)
            transformFound = False
            while transformFound is not True:
                try:
                    t: TransformStamped = self.tf_buffer.lookup_transform(
                        marker,
                        'base',
                        rclpy.time.Time(),
                        timeout=rclpy.duration.Duration(seconds=1)
                        
                    )
                    self.node.get_logger().info(f'x_pos is {t.transform.translation.x}')
                    self.node.get_logger().info(f'y_pos is {t.transform.translation.y}')
                    self.node.get_logger().info(f'z_pos is {t.transform.translation.z}')
                    self.node.get_logger().info(f'pitch is {t.transform.rotation.x}')
                    self.node.get_logger().info(f'roll is {t.transform.rotation.y}')
                    self.node.get_logger().info(f'yaw is {t.transform.rotation.z}')
                    t.header.frame_id = 'base'
                    t.header.stamp = self.node.get_clock().now().to_msg()
                    t.child_frame_id = f'{marker}_frozen'
                    self.tf_broadcaster.sendTransform(t)
                    transformFound = True
                    # self.node.get_logger().info(f'x pos {x}')
                except (LookupException, ConnectivityException, ExtrapolationException) as e:
                    self.node.get_logger().warn(f'TF wait: {e}')
        return car_dict_list, track_frame, tracklen
