ROS 2 intensity_lidar_odometry for robot velocity
=======================
<img width="1536" height="1024" alt="ChatGPT Image 2025年12月20日 22_32_38" src="https://github.com/user-attachments/assets/4a20ae33-fdd2-4f24-813d-478a46b3adfd" />


ROS 2 package for motion and speed estimation using LiDAR intensity images.
It converts a point cloud into range/intensity images, extracts features (SIFT or AKAZE),
matches them between consecutive frames, back-projects correspondences to 3D, and estimates
the rigid transform with RANSAC + Umeyama (SE(3)). Forward speed is computed from translation
magnitude and stabilized by post-processing (median filter, acceleration rate limiter,
low-pass filter, and IMU-variance-based stop detection).

Algorithm Overview
-----------
<img width="2962" height="1465" alt="image" src="https://github.com/user-attachments/assets/cd44c700-082b-46e9-b057-e20e4a335e62" />

Requirements
-----------
- Ubuntu 24.04
- ROS 2 Jazzy
- OpenCV (SIFT may require OpenCV build with contrib depending on your environment)
- PCL, Eigen, cv_bridge

Highlights
----------

- PointCloud2 -> range/intensity image projection (optionally using `ring`)
- Feature extraction: SIFT or AKAZE
- Matching: KNN + ratio test + LK refinement
- 3D transform: RANSAC + Umeyama (SE(3))
- Speed post-processing:
  - median filter
  - acceleration rate limiter
  - 1st-order low-pass filter
  - IMU variance based stop detection
  - speed clamp
- Optional debug intensity image publishing
- Optional deskew (rotation-only approximation using IMU + per-point time)

Quick Start
-----------

Build:

    cd ~/ros2_ws/src
    git clone <this-repo>
    cd ~/ros2_ws
    colcon build --symlink-install
    source install/setup.bash

Run:

    ros2 launch intensity_lidar_odometry velocity_run.py


Topics
------

Subscribed:

- sensor_msgs/PointCloud2 (LiDAR points)
- sensor_msgs/Imu (used for optional deskew and stop detection)

Published:

- geometry_msgs/TwistWithCovarianceStamped (velocity output; typically remapped to /intensity_velocity)
- nav_msgs/Odometry (accumulated pose; typically remapped to /intensity_odom)
- sensor_msgs/Image (debug intensity image, optional)

Notes
-----

- If yaw rotation is small (e.g., straight tunnel driving), deskew can be disabled.
- If your LiDAR provides `ring`, enabling ring-based projection/normalization may improve stability.
- Tune stop-detection thresholds using recorded IMU logs to avoid false stops.

Known Limitations
-----------------

- Deskew is a simplified model (rotation-only, average angular velocity).
- RANSAC thresholds/iterations are fixed in code (parameterization is recommended for runtime tuning).
- Projection uses the nearest (smallest range) point per pixel; sparse areas may produce holes depending on sensor/environment.

License
-------

Apache License 2.0
