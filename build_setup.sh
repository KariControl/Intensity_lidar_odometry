source /opt/ros/jazzy/setup.bash
rm -r install/ build/
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
# colcon build --symlink-install