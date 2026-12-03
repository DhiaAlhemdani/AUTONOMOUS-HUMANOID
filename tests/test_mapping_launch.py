"""Validate launch wiring without requiring a running ROS installation."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

LAUNCH = Path(__file__).resolve().parent.parent / 'src/g1_sim/launch/mapping.launch.py'


class Action:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class Node(Action):
    pass


class LaunchConfiguration:
    def __init__(self, name):
        self.name = name

    def perform(self, context):
        return context[self.name]


class ParameterValue(Action):
    pass


def load_launch():
    names = ['launch', 'launch.actions', 'launch.event_handlers', 'launch.conditions',
             'launch.events', 'launch.substitutions', 'launch_ros', 'launch_ros.actions',
             'launch_ros.parameter_descriptions', 'launch_ros.substitutions']
    modules = {name: ModuleType(name) for name in names}
    modules['launch'].LaunchDescription = Action
    for name in ('DeclareLaunchArgument', 'EmitEvent', 'LogInfo', 'OpaqueFunction', 'RegisterEventHandler'):
        setattr(modules['launch.actions'], name, Action)
    modules['launch.event_handlers'].OnProcessExit = Action
    modules['launch.conditions'].IfCondition = Action
    modules['launch.events'].Shutdown = Action
    modules['launch.substitutions'].LaunchConfiguration = LaunchConfiguration
    modules['launch.substitutions'].PathJoinSubstitution = Action
    modules['launch_ros.actions'].Node = Node
    modules['launch_ros.parameter_descriptions'].ParameterValue = ParameterValue
    modules['launch_ros.substitutions'].FindPackageShare = Action
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location('test_g1_mapping_launch', LAUNCH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class MappingLaunchTest(unittest.TestCase):
    def test_visual_mode_has_estimator_and_synchronized_mapper_no_ground_truth_guess(self):
        module = load_launch()
        context = {'motion_mode': 'kinematic_sweep', 'odometry_source': 'visual', 'database_path': ''}
        actions = module._start_nodes(context)
        nodes = {a.kwargs['name']: a for a in actions if isinstance(a, Node)}
        self.assertIn('rgbd_odometry', nodes)
        self.assertIn('g1_odometry_comparison', nodes)
        sim = nodes['g1_sim'].kwargs['parameters'][0]
        self.assertEqual(sim['odometry_source'], 'visual')
        self.assertEqual(sim['vo_textures'].args[0].name, 'vo_textures')
        mapper = nodes['rtabmap'].kwargs
        self.assertEqual(mapper['parameters'][0]['odom_frame_id'].args[0], '')
        self.assertIn(('odom', '/g1/visual_odom'), mapper['remappings'])
        self.assertIn('/data/rtabmap_vo_sweep_', mapper['parameters'][0]['database_path'])
        estimator = nodes['rgbd_odometry'].kwargs
        self.assertIn(('odom', '/g1/visual_odom'), estimator['remappings'])
        self.assertEqual(estimator['parameters'][0]['guess_frame_id'], '')
        self.assertEqual(estimator['parameters'][0]['ground_truth_frame_id'], '')
        self.assertFalse(estimator['parameters'][0]['wait_imu_to_init'])
        self.assertTrue(estimator['parameters'][0]['publish_tf'])

    def test_default_mapping_does_not_start_vo(self):
        module = load_launch()
        context = {'motion_mode': 'physics', 'odometry_source': 'ground_truth', 'database_path': ''}
        actions = module._start_nodes(context)
        nodes = {a.kwargs['name']: a for a in actions if isinstance(a, Node)}
        self.assertNotIn('rgbd_odometry', nodes)
        self.assertNotIn('g1_odometry_comparison', nodes)
        self.assertEqual(nodes['rtabmap'].kwargs['parameters'][0]['odom_frame_id'], 'odom')
        self.assertEqual(nodes['rtabmap'].kwargs['parameters'][0]['database_path'], '/data/rtabmap.db')

    def test_visual_mode_rejects_physics(self):
        module = load_launch()
        with self.assertRaisesRegex(ValueError, 'kinematic_sweep'):
            module._start_nodes({'motion_mode': 'physics', 'odometry_source': 'visual', 'database_path': ''})
