#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """SmolVLA Node launch configuration"""
    
    # OpenMPの重複ライブラリエラーを回避（macOS対策）
    set_openmp_env = SetEnvironmentVariable(
        'KMP_DUPLICATE_LIB_OK',
        'TRUE'
    )
    
    # Launch引数
    action_rate_arg = DeclareLaunchArgument(
        'action_rate',
        default_value='30.0',
        description='Action generation frequency (Hz)'
    )
    
    # SmolVLA Node
    smolvla_node = Node(
        package='lerobot_vla',
        executable='smolvla_node',
        name='smolvla_node',
        output='screen',
        parameters=[{
            'action_rate': LaunchConfiguration('action_rate'),
        }]
    )
    
    return LaunchDescription([
        set_openmp_env,
        action_rate_arg,
        smolvla_node,
    ])

