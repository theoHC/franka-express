"""Handle mapping stage."""

import rclpy
from rclpy.node import Node
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from tf2_ros.transform_broadcaster import (
    TransformBroadcaster,
    TransformStamped,
)
from geometry_msgs.msg import Vector3, Quaternion, Transform
import numpy as np


class Mapper:
    """Object for determining contents and arrangement of scene."""

    def __init__(self, node: Node, interface):
        """Initialize mapper."""
        self.node = node
        self.interface = interface
        self.tf_buffer = self.node.tf_buffer
        self.tf_broadcaster = TransformBroadcaster(node)
        # Load planning scene for the table
        self.node.declare_parameter('scene', '')
        self.delay_scene = self.node.create_timer(6.0, self.set_scene)

    def set_scene(self):
        '''Delays creating the initial planning scene.'''
        self.scene_file = (
            self.node.get_parameter('scene').get_parameter_value().string_value
        )
        self.node.get_logger().info("Setting planning scene")
        self.interface.scene.LoadScene(scene=self.scene_file)
        self.delay_scene.cancel()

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
        tracklen = 0.22  # Meters
        # marker_translation_dict = {}
        # marker_rotation_dict = {}
        # marker_translation_list_x = []
        # marker_translation_list_y = []
        # marker_translation_list_z = []
        # marker_rotation_list_x = []
        # marker_rotation_list_y = []
        # marker_rotation_list_z = []
        # marker_rotation_list_w = []
        # count = 0
        for marker in markerframes:  # string in a list of strings
            track_frame = f'{markerframes[-1]}_frozen'
            self.node.get_logger().info(f'track frame is {track_frame}')
            self.node.get_logger().info(f"marker frame is {marker}")
            if marker != markerframes[-1]: # Last marker frame is a track frame, dont want that
                car_dict = self.node.genCarInfo(marker, 0.1, 0.017, 0.045, False)
                car_dict_list.append(car_dict)
            transformFound = False
            while transformFound is not True:
                try:
                    t: TransformStamped = self.tf_buffer.lookup_transform(
                        'fer_link0',
                        marker,
                        rclpy.time.Time(),
                        # timeout=rclpy.duration.Duration(seconds=1)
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
                    # marker_translation_list_x.append(t.transform.translation.x)
                    # marker_translation_list_y.append(t.transform.translation.y)
                    # marker_translation_list_z.append(t.transform.translation.z)
                    # marker_rotation_list_x.append(t.transform.rotation.x)
                    # marker_rotation_list_y.append(t.transform.rotation.y)
                    # marker_rotation_list_z.append(t.transform.rotation.z)
                    # marker_rotation_list_w.append(t.transform.rotation.w)

                    # count += 1
                    self.tf_broadcaster.sendTransform(t)
                    transformFound = True
                except (LookupException, ConnectivityException, ExtrapolationException) as e:
                    self.node.get_logger().warn(f'TF wait: {e}')
                # marker_translation_dict['x'] = marker_translation_list_x
                # marker_translation_dict['y'] = marker_translation_list_y
                # marker_translation_dict['z'] = marker_translation_list_z
                # marker_rotation_dict['x'] = marker_rotation_list_x
                # marker_rotation_dict['y'] = marker_rotation_list_y
                # marker_rotation_dict['z'] = marker_rotation_list_z
                # marker_rotation_dict['w'] = marker_rotation_list_w
                # tf = TransformStamped()
                # tf.header.stamp = self.node.get_clock().now().to_msg()
                # tf.child_frame_id = f'{marker}_frozen'
                # tf.header.frame_id = 'base'

                # tf.transform.translation.x = np.mean(marker_translation_list_x)
                # tf.transform.translation.y = np.mean(marker_translation_list_y)
                # tf.transform.translation.z = np.mean(marker_translation_list_z)
                # tf.transform.rotation.x = np.mean(marker_rotation_list_x)
                # tf.transform.rotation.y =np.mean(marker_rotation_list_y)
                # tf.transform.rotation.z =np.mean(marker_rotation_list_z)
                # tf.transform.rotation.w =float(np.mean(marker_rotation_list_w))

                # self.tf_broadcaster.sendTransform(tf)
        return car_dict_list, track_frame, tracklen
    


    def tf_averager(self, tf_frames):

        posarr = []
        A = np.zeros((4, 4))

        for transf in tf_frames:
            transf: TransformStamped

            pos = transf.transform.translation
            rot = transf.transform.rotation

            posarr.append([pos.x, pos.y, pos.z])

            q = np.array([rot.x, rot.y, rot.z, rot.w])
            A += np.outer(q, q)

        A /= len(tf_frames)
        _, _, Vt = np.linalg.svd(A)
        avgq = Vt[0]

        posarr = np.array(posarr)
        avgtrans = np.mean(posarr, axis=0)

        outTF = Transform()
        outTF.translation = Vector3(x=avgtrans[0], y=avgtrans[1], z=avgtrans[0])

        outTF.rotation = Quaternion(x=avgq[0], y=avgq[1], z=avgq[2], w=avgq[3])

        return outTF


    def tf_publisher(self, tf, frame_id):
        # publish tf
        pass

    def train_detector(self, image):
        # return a  list of tf with class id
        pass

    
    


