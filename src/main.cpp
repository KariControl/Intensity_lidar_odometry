#include "rclcpp/rclcpp.hpp"
#include "intensity_lidar_odometry/intensity_lidar_odometry.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<intensity_lidar_odometry::OdometryNode>();

  rclcpp::spin(node);
  rclcpp::shutdown();

  return 0;
}
