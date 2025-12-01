import os
from glob import glob
from setuptools import setup, find_packages

package_name = 'lerobot_mujoco'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test', 'launch', 'resource']),
    data_files=[
        (
            os.path.join('share', 'ament_index', 'resource_index', 'packages'),
            [os.path.join('resource', package_name), ],
        ),
        (
            os.path.join('share', package_name),
            ['package.xml', ],
        ),
        (
            os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py'),
        ),
        (
            os.path.join('share', package_name, 'urdf'),
            glob('urdf/*'),
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='FumitakaIwaki',
    maintainer_email='fumitaka.iwaki@abejainc.com',
    description='MuJoCo simulation package for SO-101 robot arm',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mujoco_sim = lerobot_mujoco.mujoco_sim:main',
            'mujoco_sim_launcher = lerobot_mujoco.mujoco_sim_launcher:main',
        ],
    },
)

