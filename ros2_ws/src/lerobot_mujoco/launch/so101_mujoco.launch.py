import os
import sys
import platform
from pathlib import Path
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    lerobot_mujoco = get_package_share_directory("lerobot_mujoco")

    urdf_path = os.path.join(lerobot_mujoco, "urdf", "so101_mujoco.urdf")
        
    model_arg = DeclareLaunchArgument(
        name="model",
        default_value=str(urdf_path),
        description="Path to MuJoCo model file (URDF)"
    )
    render_arg = DeclareLaunchArgument(
        name="render",
        default_value="true",
        description="Whether to display the MuJoCo viewer"
    )
    
    update_rate_arg = DeclareLaunchArgument(
        name="update_rate",
        default_value="500.0",
        description="Simulation update rate (Hz)"
    )
    
    # MuJoCoシミュレーションノード
    # macOSの場合はmjpythonランチャーを使用
    is_macos = platform.system() == 'Darwin'
    
    mujoco_sim_node = Node(
        package="lerobot_mujoco",
        executable="mujoco_sim_launcher" if is_macos else "mujoco_sim",
        name="mujoco_sim",
        output="screen",
        parameters=[{
            "model_path": LaunchConfiguration("model"),
            "render": LaunchConfiguration("render"),
            "update_rate": LaunchConfiguration("update_rate"),
            "camera_width": 640,
            "camera_height": 480,
        }]
    )
    
    return LaunchDescription([
        model_arg,
        render_arg,
        update_rate_arg,
        mujoco_sim_node,
    ])

