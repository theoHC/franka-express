"""Handle mapping stage."""

import rclpy


class Mapper:
    """Object for determining contents and arrangement of scene."""

    def __init__(self, node, interface):
        """Initialize mapper."""
        self.node = node
        self.interface = interface
        self.tf_buffer = self.node.tf_buffer
        self.tf_listener = self.node.tf_listener

    async def arucomap(self):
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
        carinfo = [6]
        track_frame = 'aruco_marker_6'
        tracklen = 0.22  # Meters
        return carinfo, track_frame, tracklen


def main(args=None):
    """Mapper Node."""
    rclpy.init(args=args)
