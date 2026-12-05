from glob import glob
from setuptools import find_packages, setup

package_name = 'g1_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    package_data={'g1_sim': ['assets/unitree_velocity_v0/*']},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + package_name + '/glim_config', glob('glim_config/*.json')),
        ('share/' + package_name + '/glim_config', ['glim_config/GLIM_LICENSE.txt']),
        ('share/' + package_name + '/glim_gpu_config',
         [p for p in glob('glim_config/*.json') if not p.endswith('/config.json')]
         + ['glim_gpu_config/config.json', 'glim_config/GLIM_LICENSE.txt']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Project maintainers',
    maintainer_email='maintainers@users.noreply.github.com',
    description='Simulation-only MuJoCo G1 joint bridge for ROS 2.',
    license='MIT',
    entry_points={'console_scripts': ['g1_sim = g1_sim.node:main',
                                      'g1_slam_monitor = g1_sim.slam_monitor:main',
                                      'g1_grid_visualization = g1_sim.grid_visualization_node:main',
                                      'g1_control_panel = g1_sim.control_panel:main',
                                      'g1_evaluate_slam = g1_sim.evaluate_slam:main',
                                      'g1_seal_slam_calibration = g1_sim.seal_slam_calibration:main',
                                      'g1_evaluate_map = g1_sim.evaluate_map:main',
                                      'g1_evaluate_fusion = g1_sim.evaluate_fusion:main',
                                      'g1_evaluate_walking_icp = g1_sim.evaluate_walking_icp:main',
                                      'g1_attitude_gate = g1_sim.attitude_gate_node:main',
                                      'g1_record_kiss = g1_sim.record_kiss:main',
                                      'g1_glim_cloud_adapter = g1_sim.glim_cloud:main',
                                      'g1_replay_kiss = g1_sim.replay_kiss:main',
                                      'g1_record_fusion = g1_sim.record_fusion:main',
                                      'g1_replay_fusion = g1_sim.replay_fusion:main',
                                      'g1_summarize_replay_debug = g1_sim.summarize_replay_debug:main']},
)
