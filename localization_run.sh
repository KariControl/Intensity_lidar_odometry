source /opt/ros/jazzy/setup.bash
. install/setup.bash
gnome-terminal -- ros2 launch intensity_lidar_odometry velocity_run.py

#gnome-terminal -- ros2 launch path_following control_run.py
#ros2 bag record /ublox_gps_node/fix /ublox_gps_node/fix_velocity /ublox_gps_node/navpvt
 