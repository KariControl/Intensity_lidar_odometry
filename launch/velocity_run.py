import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument

from launch_ros.actions import  Node
from launch.substitutions import TextSubstitution, LaunchConfiguration

pkg_name = 'intensity_lidar_odometry'
def generate_launch_description():
    params_file = LaunchConfiguration('params_file')
    declare_params_file = DeclareLaunchArgument(
        'params_file', 
        default_value=[
            TextSubstitution(text=os.path.join(
                get_package_share_directory('intensity_lidar_odometry'), 
                'param', 'param.yaml')), 
        ], 
        description='intensity_lidar_odometry param file path'
    )    
    node = Node(
        package=pkg_name,
        executable='intensity_lidar_odometry',
        name='intensity_lidar_odometry',
        output='screen',
#        remappings=[('points_raw', '/velodyne_points'), ('imu_raw','/imu/data_raw'), ('steering','/ackermann_drive'), ('lidar_velocity','/lidar_velocity')],
        parameters=[params_file], 
    )

    ld = LaunchDescription()
    ld.add_action(declare_params_file)
    ld.add_action(node)
    return ld