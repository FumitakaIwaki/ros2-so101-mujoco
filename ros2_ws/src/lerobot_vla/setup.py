from setuptools import setup
import os
from glob import glob

package_name = 'lerobot_vla'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Fumitaka Iwaki',
    maintainer_email='fumitaka.iwaki@abejainc.com',
    description='LeRobot VLA package for SO-101 robot arm',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'smolvla_node = lerobot_vla.smolvla_node:main',
        ],
    },
)

