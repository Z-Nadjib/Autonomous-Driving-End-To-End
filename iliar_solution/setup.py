from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'iliar_solution'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.xml')),
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
        (os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nadjib',
    maintainer_email='zahafndjib@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'teleop_command = iliar_solution.teleop_command:main',
            'record_optimized = iliar_solution.record_optimized:main',
            'path_publisher = iliar_solution.path_publisher:main',
            'dist_to_path = iliar_solution.dist_to_path:main',
            'path_follower = iliar_solution.path_follower:main',
            'mpc=iliar_solution.mpc:main',
            'dashboard = iliar_solution.dashboard:main',
            'scorer = iliar_solution.scorer:main',
            'traveled_distance = iliar_solution.traveled_distance:main',
            'autopilot = iliar_solution.autopilot:main',
            'path_dilater = iliar_solution.path_dilater:main',
            'evaluator = iliar_solution.evaluator:main',
            'command_mux = iliar_solution.command_mux:main',
        ],
    },
)
