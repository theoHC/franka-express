"""Setup file."""

from glob import glob

import os

from setuptools import find_packages, setup

package_name = 'franka_express'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),


    package_data={
        'franka_express': ['models/*.pt'],
    },

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name],
        ),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.xml')),
        (
            os.path.join('share', package_name, 'config'),
            glob('config/planning_scene.yaml'),
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Andnet DeBoer',
    maintainer_email='deboerandnet@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'trainhandler = franka_express.conductor:main',
            'traindetector = franka_express.train_detector:main',
            'trackdetector = franka_express.track_detector:main',
            'calibration_publisher = franka_express.calibration_publisher:main',
        ],
    },
)
