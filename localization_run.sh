source /opt/ros/jazzy/setup.bash
. install/setup.bash
gnome-terminal -- ros2 bag play rosbag2_2025_02_20-16_06_35_fukushi_back/ -r 0.4 --clock  

gnome-terminal -- ros2 bag record /intensity_image /intensity_velocity /intensity_odom
ros2 launch intensity_lidar_odometry velocity_run.py
