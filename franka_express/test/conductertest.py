import unittest
from unittest.mock import MagicMock, patch

from franka_express.conductor import Conductor

import rclpy


class TestConductorNode(unittest.TestCase):
    """Minimal test for Conductor without spinning ROS stuff."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    @patch('franka_express.conductor.MotionPlanningInterface')
    @patch('franka_express.conductor.mapper.Mapper')
    @patch('franka_express.conductor.railer.Railer')
    @patch('franka_express.conductor.tf2_ros.TransformListener')
    def setUp(self, mock_listener, mock_railer, mock_mapper, mock_interface):
        """Mock nodes."""
        self.node = Conductor()
        self.node.interface = MagicMock()
        self.node.mapper = MagicMock()
        self.node.railer = MagicMock()

    def tearDown(self):
        self.node.destroy_node()

    def test_node_exists(self):
        self.assertIsNotNone(self.node)


if __name__ == '__main__':
    unittest.main()
