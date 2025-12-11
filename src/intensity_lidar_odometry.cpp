#include "intensity_lidar_odometry/intensity_lidar_odometry.hpp"

#include <cmath>
#include <algorithm>
#include <vector>

#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/radius_outlier_removal.h>

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>   // calcOpticalFlowPyrLK
#include <opencv2/features2d.hpp>

#include <cv_bridge/cv_bridge.hpp>

namespace intensity_lidar_odometry
{

OdometryNode::OdometryNode(const rclcpp::NodeOptions & options)
: rclcpp::Node("intensity_lidar_odometry", options),
  has_prev_(false),
  has_ring_field_(false)
{
  // ==== 基本パラメータ ====
  pointcloud_topic_ = this->declare_parameter<std::string>(
    "pointcloud_topic", "/livox/points");
  imu_topic_ = this->declare_parameter<std::string>(
    "imu_topic", "/imu/data");

  frame_id_base_ = this->declare_parameter<std::string>(
    "frame_id_base", "lidar");
  frame_id_world_ = this->declare_parameter<std::string>(
    "frame_id_world", "io_hp_world");

  img_width_ = this->declare_parameter<int>("img_width", 1024);
  img_height_ = this->declare_parameter<int>("img_height", 128);

  theta_min_ = this->declare_parameter<double>("theta_min", -M_PI);
  theta_max_ = this->declare_parameter<double>("theta_max",  M_PI);

  // 垂直FOV（取り付けに合わせて調整）
  phi_min_ = this->declare_parameter<double>("phi_min", -0.5);  // [rad]
  phi_max_ = this->declare_parameter<double>("phi_max",  0.5);  // [rad]

  intensity_clip_min_ = this->declare_parameter<double>("intensity_clip_min", 0.0);
  intensity_clip_max_ = this->declare_parameter<double>("intensity_clip_max", 5000.0);

  max_features_ = this->declare_parameter<int>("max_features", 1500);
  akaze_threshold_ = this->declare_parameter<double>("akaze_threshold", 1e-3);

  deskew_enabled_ = this->declare_parameter<bool>("deskew_enabled", true);
  imu_buffer_duration_sec_ = this->declare_parameter<double>("imu_buffer_duration_sec", 5.0);

  feature_type_ = this->declare_parameter<std::string>("feature_type", "akaze");  // or "sift"

  // 点群内の相対時刻フィールド名とスケール
  time_field_name_ = this->declare_parameter<std::string>("time_field_name", "time");
  time_scale_ = this->declare_parameter<double>("time_scale", 1.0);  // raw が秒なら1.0

  // デバッグ画像 publish ON/OFF
  publish_debug_image_ = this->declare_parameter<bool>("publish_debug_image", false);
  debug_image_topic_ = this->declare_parameter<std::string>(
    "debug_image_topic", "io_hp_intensity_image");

  // ==== 追加: 前処理関連パラメータ ====

  // 距離補正 I * r^alpha
  enable_distance_intensity_correction_ =
    this->declare_parameter<bool>("enable_distance_intensity_correction", true);
  intensity_distance_alpha_ =
    this->declare_parameter<double>("intensity_distance_alpha", 2.0);

  // ring ごとの正規化
  enable_ring_normalization_ =
    this->declare_parameter<bool>("enable_ring_normalization", false);

  // 外れ値除去 SOR
  enable_outlier_sor_ =
    this->declare_parameter<bool>("enable_outlier_sor", false);
  sor_mean_k_ =
    this->declare_parameter<int>("sor_mean_k", 16);
  sor_stddev_mul_thresh_ =
    this->declare_parameter<double>("sor_stddev_mul_thresh", 1.0);

  // 外れ値除去 Radius
  enable_outlier_radius_ =
    this->declare_parameter<bool>("enable_outlier_radius", false);
  radius_search_ =
    this->declare_parameter<double>("radius_search", 0.5);
  radius_min_neighbors_ =
    this->declare_parameter<int>("radius_min_neighbors", 5);

  // 画像前処理: CLAHE
  enable_clahe_ =
    this->declare_parameter<bool>("enable_clahe", true);
  clahe_clip_limit_ =
    this->declare_parameter<double>("clahe_clip_limit", 2.0);
  clahe_tile_grid_x_ =
    this->declare_parameter<int>("clahe_tile_grid_x", 8);
  clahe_tile_grid_y_ =
    this->declare_parameter<int>("clahe_tile_grid_y", 8);

  // 画像前処理: Gaussian blur
  enable_gaussian_blur_ =
    this->declare_parameter<bool>("enable_gaussian_blur", true);
  gaussian_kernel_size_ =
    this->declare_parameter<int>("gaussian_kernel_size", 3);
  gaussian_sigma_ =
    this->declare_parameter<double>("gaussian_sigma", 0.7);

  // 特徴マスク: 地面マスク
  enable_ground_mask_ =
    this->declare_parameter<bool>("enable_ground_mask", true);
  ground_mask_ratio_ =
    this->declare_parameter<double>("ground_mask_ratio", 0.33);  // 画像下1/3をマスク

  // 特徴マスク: 低テクスチャマスク
  enable_low_texture_mask_ =
    this->declare_parameter<bool>("enable_low_texture_mask", false);
  low_texture_window_size_ =
    this->declare_parameter<int>("low_texture_window_size", 15);
  low_texture_var_threshold_ =
    this->declare_parameter<double>("low_texture_var_threshold", 20.0);

  // ==== サブスクライバ ====
  cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
    pointcloud_topic_, rclcpp::SensorDataQoS(),
    std::bind(&OdometryNode::cloudCallback, this, std::placeholders::_1));

  if (deskew_enabled_) {
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
      imu_topic_, rclcpp::SensorDataQoS(),
      std::bind(&OdometryNode::imuCallback, this, std::placeholders::_1));
    RCLCPP_INFO(this->get_logger(), "Deskew enabled: subscribing IMU.");
  } else {
    RCLCPP_INFO(this->get_logger(), "Deskew disabled: IMU subscription is OFF.");
  }

  twist_pub_ = this->create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>(
    "io_hp_twist", 10);
  odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("io_hp_odom", 10);

  if (publish_debug_image_) {
    debug_image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(debug_image_topic_, 10);
    RCLCPP_INFO(this->get_logger(), "Debug intensity image publishing is ENABLED.");
  } else {
    RCLCPP_INFO(this->get_logger(), "Debug intensity image publishing is DISABLED.");
  }

  // ==== Feature Extractor ====
  if (feature_type_ == "sift") {
    feature_ = cv::SIFT::create(max_features_);
    RCLCPP_INFO(this->get_logger(), "Using SIFT features.");
  } else {
    auto akaze = cv::AKAZE::create();
    akaze->setThreshold(akaze_threshold_);
    feature_ = akaze;
    RCLCPP_INFO(this->get_logger(), "Using AKAZE features.");
  }

  T_world_prev_ = Eigen::Matrix4d::Identity();

  RCLCPP_INFO(this->get_logger(), "OdometryNode with enhanced preprocessing initialized.");
}

// ==== IMU コールバック ====
void OdometryNode::imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(imu_mutex_);
  imu_buffer_.push_back(*msg);

  const rclcpp::Time & now = msg->header.stamp;
  // 古い IMU を捨てる
  while (!imu_buffer_.empty()) {
    const auto & front = imu_buffer_.front();
    if ((now - front.header.stamp).seconds() > imu_buffer_duration_sec_) {
      imu_buffer_.pop_front();
    } else {
      break;
    }
  }
}

// ==== PointCloud2 → PCL ====
void OdometryNode::convertRosMsgToPcl(
  const sensor_msgs::msg::PointCloud2 & msg,
  pcl::PointCloud<PointXYZIRT>::Ptr & cloud_out)
{
  cloud_out->clear();

  bool has_intensity = false;
  bool has_time = false;
  bool has_ring = false;

  for (const auto & field : msg.fields) {
    if (field.name == "intensity") {
      has_intensity = true;
    }
    if (field.name == time_field_name_) {
      has_time = true;
    }
    if (field.name == "ring") {
      has_ring = true;
    }
  }
  has_ring_field_ = has_ring;

  sensor_msgs::PointCloud2ConstIterator<float> iter_x(msg, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iter_y(msg, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iter_z(msg, "z");

  std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<float>> iter_intensity;
  std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<double>> iter_time_double;
  std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<float>> iter_time_float;

  std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<std::uint16_t>> iter_ring_u16;
  std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<float>> iter_ring_float;

  if (has_intensity) {
    iter_intensity.reset(
      new sensor_msgs::PointCloud2ConstIterator<float>(msg, "intensity"));
  }

  if (has_time) {
    try {
      iter_time_double.reset(
        new sensor_msgs::PointCloud2ConstIterator<double>(msg, time_field_name_.c_str()));
    } catch (...) {
      try {
        iter_time_float.reset(
          new sensor_msgs::PointCloud2ConstIterator<float>(msg, time_field_name_.c_str()));
      } catch (...) {
        has_time = false;
      }
    }
  }

  if (has_ring_field_) {
    try {
      iter_ring_u16.reset(
        new sensor_msgs::PointCloud2ConstIterator<std::uint16_t>(msg, "ring"));
    } catch (...) {
      try {
        iter_ring_float.reset(
          new sensor_msgs::PointCloud2ConstIterator<float>(msg, "ring"));
      } catch (...) {
        has_ring_field_ = false;
      }
    }
  }

  for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
    PointXYZIRT p;
    p.x = *iter_x;
    p.y = *iter_y;
    p.z = *iter_z;

    if (has_intensity) {
      p.intensity = **iter_intensity;
      ++(*iter_intensity);
    } else {
      p.intensity = 0.0f;
    }

    if (has_time) {
      double t_raw = 0.0;
      if (iter_time_double) {
        t_raw = **iter_time_double;
        ++(*iter_time_double);
      } else if (iter_time_float) {
        t_raw = static_cast<double>(**iter_time_float);
        ++(*iter_time_float);
      }
      p.timestamp = t_raw * time_scale_;  // [s]
    } else {
      p.timestamp = 0.0;
    }

    if (has_ring_field_) {
      if (iter_ring_u16) {
        p.ring = **iter_ring_u16;
        ++(*iter_ring_u16);
      } else if (iter_ring_float) {
        p.ring = static_cast<std::uint16_t>(std::round(**iter_ring_float));
        ++(*iter_ring_float);
      } else {
        p.ring = 0;
      }
    } else {
      p.ring = 0;
    }

    cloud_out->push_back(p);
  }

  cloud_out->width = static_cast<std::uint32_t>(cloud_out->size());
  cloud_out->height = 1;
  cloud_out->is_dense = false;
}

// ==== 外れ値除去 ====
void OdometryNode::applyOutlierFilters(pcl::PointCloud<PointXYZIRT>::Ptr & cloud)
{
  if (!enable_outlier_sor_ && !enable_outlier_radius_) {
    return;
  }
  if (!cloud || cloud->size() < 10) {
    return;
  }

  // SOR
  if (enable_outlier_sor_) {
    pcl::StatisticalOutlierRemoval<PointXYZIRT> sor;
    sor.setInputCloud(cloud);
    sor.setMeanK(std::max(1, sor_mean_k_));
    sor.setStddevMulThresh(sor_stddev_mul_thresh_);
    pcl::PointCloud<PointXYZIRT>::Ptr filtered(new pcl::PointCloud<PointXYZIRT>());
    sor.filter(*filtered);
    cloud.swap(filtered);
  }

  // Radius
  if (enable_outlier_radius_) {
    pcl::RadiusOutlierRemoval<PointXYZIRT> ror;
    ror.setInputCloud(cloud);
    ror.setRadiusSearch(radius_search_);
    ror.setMinNeighborsInRadius(std::max(1, radius_min_neighbors_));
    pcl::PointCloud<PointXYZIRT>::Ptr filtered(new pcl::PointCloud<PointXYZIRT>());
    ror.filter(*filtered);
    cloud.swap(filtered);
  }
}

// ==== radiometric 補正 (I * r^alpha + ring正規化 + クリップ) ====
void OdometryNode::radiometricCorrection(pcl::PointCloud<PointXYZIRT>::Ptr & cloud)
{
  if (!cloud || cloud->empty()) {
    return;
  }

  // 距離補正 I * r^alpha
  if (enable_distance_intensity_correction_) {
    for (auto & p : *cloud) {
      double x = static_cast<double>(p.x);
      double y = static_cast<double>(p.y);
      double z = static_cast<double>(p.z);
      double r = std::sqrt(x * x + y * y + z * z);
      if (r <= 0.0) {
        continue;
      }
      double corr = std::pow(r, intensity_distance_alpha_) * static_cast<double>(p.intensity);
      p.intensity = static_cast<float>(corr);
    }
  }

  // ringごとの正規化
  if (enable_ring_normalization_ && has_ring_field_) {
    int max_ring_index = -1;
    for (const auto & p : *cloud) {
      int idx = static_cast<int>(p.ring);
      if (idx > max_ring_index) {
        max_ring_index = idx;
      }
    }
    int num_rings = max_ring_index + 1;
    if (num_rings > 0) {
      std::vector<double> sum(num_rings, 0.0);
      std::vector<int> count(num_rings, 0);

      for (const auto & p : *cloud) {
        int idx = static_cast<int>(p.ring);
        if (idx < 0 || idx >= num_rings) {
          continue;
        }
        sum[idx] += static_cast<double>(p.intensity);
        count[idx] += 1;
      }

      std::vector<double> mean(num_rings, 1.0);
      for (int i = 0; i < num_rings; ++i) {
        if (count[i] > 0) {
          mean[i] = sum[i] / static_cast<double>(count[i]);
        } else {
          mean[i] = 1.0;
        }
      }

      for (auto & p : *cloud) {
        int idx = static_cast<int>(p.ring);
        if (idx < 0 || idx >= num_rings) {
          continue;
        }
        double m = mean[idx];
        if (m > 1e-6) {
          p.intensity = static_cast<float>(static_cast<double>(p.intensity) / m);
        }
      }
    }
  }

  // クリップ
  for (auto & p : *cloud) {
    if (p.intensity < static_cast<float>(intensity_clip_min_)) {
      p.intensity = static_cast<float>(intensity_clip_min_);
    } else if (p.intensity > static_cast<float>(intensity_clip_max_)) {
      p.intensity = static_cast<float>(intensity_clip_max_);
    }
  }
}

// ==== 点群 → レンジ画像 & 強度画像 ====
void OdometryNode::buildRangeIntensityImage(
  const pcl::PointCloud<PointXYZIRT>::Ptr & cloud,
  cv::Mat & range_img,
  cv::Mat & intensity_img)
{
  range_img = cv::Mat(img_height_, img_width_, CV_32FC1, cv::Scalar(0));
  intensity_img = cv::Mat(img_height_, img_width_, CV_32FC1, cv::Scalar(0));

  const double theta_range = theta_max_ - theta_min_;
  const double phi_range   = phi_max_   - phi_min_;

  for (const auto & p : *cloud) {
    double x = static_cast<double>(p.x);
    double y = static_cast<double>(p.y);
    double z = static_cast<double>(p.z);

    double r = std::sqrt(x * x + y * y + z * z);
    if (r <= 0.0) {
      continue;
    }

    double theta = std::atan2(y, x);
    double phi   = std::atan2(z, std::sqrt(x * x + y * y));

    if (theta < theta_min_ || theta > theta_max_ ||
        phi   < phi_min_   || phi   > phi_max_)
    {
      continue;
    }

    double u_f = (theta - theta_min_) / theta_range * (img_width_ - 1);
    double v_f = (phi   - phi_min_)   / phi_range   * (img_height_ - 1);

    int u = static_cast<int>(std::round(u_f));
    int v = static_cast<int>(std::round(v_f));

    if (u < 0 || u >= img_width_ || v < 0 || v >= img_height_) {
      continue;
    }

    float & r_cell = range_img.at<float>(v, u);
    float & i_cell = intensity_img.at<float>(v, u);

    // 手前優先
    if (r_cell == 0.0f || r < r_cell) {
      r_cell = static_cast<float>(r);
      i_cell = p.intensity;
    }
  }

  // 強度画像を 0-255 に正規化
  double min_val, max_val;
  cv::minMaxLoc(intensity_img, &min_val, &max_val);
  if (max_val <= min_val) {
    max_val = min_val + 1.0;
  }
  cv::Mat intensity_norm;
  intensity_img.convertTo(
    intensity_norm, CV_8UC1,
    255.0 / (max_val - min_val),
    -min_val * 255.0 / (max_val - min_val));
  intensity_img = intensity_norm;
}

// ==== 強度画像前処理 (CLAHE + GaussianBlur) ====
void OdometryNode::preprocessIntensityImage(cv::Mat & intensity_img)
{
  if (intensity_img.empty()) {
    return;
  }

  if (enable_clahe_) {
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(
      clahe_clip_limit_,
      cv::Size(
        std::max(1, clahe_tile_grid_x_),
        std::max(1, clahe_tile_grid_y_)));
    cv::Mat dst;
    clahe->apply(intensity_img, dst);
    intensity_img = dst;
  }

  if (enable_gaussian_blur_) {
    int ksize = gaussian_kernel_size_;
    if (ksize < 1) {
      return;
    }
    if (ksize % 2 == 0) {
      ksize += 1;
    }
    cv::GaussianBlur(intensity_img, intensity_img, cv::Size(ksize, ksize), gaussian_sigma_);
  }
}

// ==== 特徴抽出用マスク (地面 + 低テクスチャ) ====
void OdometryNode::buildFeatureMask(const cv::Mat & intensity_img, cv::Mat & mask)
{
  mask = cv::Mat(intensity_img.size(), CV_8UC1, cv::Scalar(255));
  int h = intensity_img.rows;
  int w = intensity_img.cols;

  // 地面マスク: 画像下側 ground_mask_ratio_ を0に
  if (enable_ground_mask_) {
    double ratio = std::clamp(ground_mask_ratio_, 0.0, 1.0);
    int start_row = std::max(0, h - static_cast<int>(h * ratio));
    if (start_row < h) {
      cv::rectangle(
        mask,
        cv::Point(0, start_row),
        cv::Point(w - 1, h - 1),
        cv::Scalar(0),
        cv::FILLED);
    }
  }

  // 低テクスチャマスク: 局所分散が小さい領域を0に
  if (enable_low_texture_mask_) {
    cv::Mat img_f;
    intensity_img.convertTo(img_f, CV_32F);

    int k = std::max(1, low_texture_window_size_);
    if (k % 2 == 0) {
      k += 1;
    }

    cv::Mat mean, mean2;
    cv::boxFilter(img_f, mean, CV_32F, cv::Size(k, k));
    cv::boxFilter(img_f.mul(img_f), mean2, CV_32F, cv::Size(k, k));
    cv::Mat var = mean2 - mean.mul(mean);

    cv::Mat var_mask;
    cv::threshold(
      var, var_mask,
      static_cast<float>(low_texture_var_threshold_),
      255.0f,
      cv::THRESH_BINARY);
    var_mask.convertTo(var_mask, CV_8U);

    cv::bitwise_and(mask, var_mask, mask);
  }
}

// ==== IMU から平均角速度 ====
bool OdometryNode::getAverageAngularVelocity(
  const rclcpp::Time & start,
  const rclcpp::Time & end,
  Eigen::Vector3d & omega_avg)
{
  std::lock_guard<std::mutex> lock(imu_mutex_);
  if (imu_buffer_.empty()) {
    return false;
  }

  double sx = 0.0, sy = 0.0, sz = 0.0;
  int count = 0;

  for (const auto & imu : imu_buffer_) {
    rclcpp::Time t(imu.header.stamp);
    
    if (t.seconds() < start.seconds() || t.seconds() > end.seconds()) {
      continue;
    }
    sx += static_cast<double>(imu.angular_velocity.x);
    sy += static_cast<double>(imu.angular_velocity.y);
    sz += static_cast<double>(imu.angular_velocity.z);
    ++count;
  }

  if (count == 0) {
    return false;
  }

  omega_avg = Eigen::Vector3d(sx / count, sy / count, sz / count);
  return true;
}

// ==== デスキュー（回転のみ、平均角速度近似） ====
void OdometryNode::deskewPointCloud(
  pcl::PointCloud<PointXYZIRT>::Ptr & cloud,
  const rclcpp::Time & cloud_stamp)
{
  if (!deskew_enabled_) {
    return;
  }
  if (!cloud || cloud->empty()) {
    return;
  }

  double t_min = 1e9;
  double t_max = -1e9;
  bool has_ts = false;

  for (const auto & p : *cloud) {
    double t = p.timestamp;
    if (!std::isfinite(t)) {
      continue;
    }
    has_ts = true;
    t_min = std::min(t_min, t);
    t_max = std::max(t_max, t);
  }

  if (!has_ts || t_max <= t_min) {
    RCLCPP_WARN_THROTTLE(
      this->get_logger(), *this->get_clock(), 2000,
      "Deskew: invalid timestamps in cloud. Skip deskew.");
    return;
  }

  auto dt_start = rclcpp::Duration::from_seconds(t_min);
  auto dt_end   = rclcpp::Duration::from_seconds(t_max);
  rclcpp::Time t_start = cloud_stamp + dt_start;
  rclcpp::Time t_end   = cloud_stamp + dt_end;

  Eigen::Vector3d omega_avg;
  if (!getAverageAngularVelocity(t_start, t_end, omega_avg)) {
    RCLCPP_WARN_THROTTLE(
      this->get_logger(), *this->get_clock(), 2000,
      "Deskew: no IMU data in time range. Skip deskew.");
    return;
  }

  for (auto & p : *cloud) {
    double dt = p.timestamp;
    if (!std::isfinite(dt)) {
      continue;
    }

    Eigen::Vector3d w = omega_avg * dt;
    double angle = w.norm();
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    if (angle > 1e-8) {
      Eigen::Vector3d axis = w / angle;
      R = Eigen::AngleAxisd(angle, axis).toRotationMatrix();
    }

    Eigen::Vector3d v(
      static_cast<double>(p.x),
      static_cast<double>(p.y),
      static_cast<double>(p.z));
    Eigen::Vector3d v_d = R * v;

    p.x = static_cast<float>(v_d.x());
    p.y = static_cast<float>(v_d.y());
    p.z = static_cast<float>(v_d.z());
  }
}

// ==== 特徴検出 & 記述子 ====
void OdometryNode::detectAndDescribe(
  const cv::Mat & intensity_img,
  std::vector<cv::KeyPoint> & keypoints,
  cv::Mat & descriptors)
{
  keypoints.clear();
  descriptors.release();

  cv::Mat img_gray;
  if (intensity_img.type() != CV_8UC1) {
    intensity_img.convertTo(img_gray, CV_8UC1);
  } else {
    img_gray = intensity_img;
  }

  // 特徴マスク（地面 + 低テクスチャ）
  cv::Mat mask;
  buildFeatureMask(img_gray, mask);

  feature_->detectAndCompute(img_gray, mask, keypoints, descriptors);

  if (max_features_ > 0 && static_cast<int>(keypoints.size()) > max_features_) {
    keypoints.resize(max_features_);
    descriptors = descriptors.rowRange(0, max_features_).clone();
  }
}

// ==== 特徴マッチング (KNN + ratio test) ====
void OdometryNode::matchFeatures(
  const cv::Mat & desc_prev,
  const cv::Mat & desc_curr,
  std::vector<cv::DMatch> & good_matches)
{
  good_matches.clear();
  if (desc_prev.empty() || desc_curr.empty()) {
    return;
  }

  int norm_type = (desc_prev.type() == CV_32F) ? cv::NORM_L2 : cv::NORM_HAMMING;
  cv::BFMatcher matcher(norm_type, false);

  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher.knnMatch(desc_prev, desc_curr, knn_matches, 2);

  const float ratio_thresh = 0.7f;
  for (const auto & m_pair : knn_matches) {
    if (m_pair.size() < 2) {
      continue;
    }
    const cv::DMatch & m1 = m_pair[0];
    const cv::DMatch & m2 = m_pair[1];
    if (m1.distance < ratio_thresh * m2.distance) {
      good_matches.push_back(m1);
    }
  }
}

// ==== LK でマッチをフォトメトリック微調整 ====
void OdometryNode::refineMatchesWithLK(
  const cv::Mat & prev_intensity,
  const cv::Mat & curr_intensity,
  const std::vector<cv::KeyPoint> & kpts_prev,
  const std::vector<cv::KeyPoint> & kpts_curr,
  const std::vector<cv::DMatch> & matches_in,
  std::vector<cv::DMatch> & matches_out,
  std::vector<cv::Point2f> & refined_prev_pts,
  std::vector<cv::Point2f> & refined_curr_pts)
{
  matches_out.clear();
  refined_prev_pts.clear();
  refined_curr_pts.clear();

  if (matches_in.empty()) {
    return;
  }

  std::vector<cv::Point2f> prev_pts;
  std::vector<cv::Point2f> curr_pts_init;
  prev_pts.reserve(matches_in.size());
  curr_pts_init.reserve(matches_in.size());

  for (const auto & m : matches_in) {
    const cv::KeyPoint & kp_prev = kpts_prev[m.queryIdx];
    const cv::KeyPoint & kp_curr = kpts_curr[m.trainIdx];
    prev_pts.emplace_back(kp_prev.pt);
    curr_pts_init.emplace_back(kp_curr.pt);
  }

  std::vector<cv::Point2f> curr_pts_refined;
  std::vector<unsigned char> status;
  std::vector<float> err;

  cv::calcOpticalFlowPyrLK(
    prev_intensity, curr_intensity,
    prev_pts, curr_pts_refined,
    status, err,
    cv::Size(21, 21), 3,
    cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 1e-3),
    0, 1e-4);

  for (std::size_t i = 0; i < matches_in.size(); ++i) {
    if (!status[i]) {
      continue;
    }
    const cv::Point2f & p_prev = prev_pts[i];
    const cv::Point2f & p_curr = curr_pts_refined[i];

    if (p_curr.x < 0 || p_curr.x >= curr_intensity.cols ||
        p_curr.y < 0 || p_curr.y >= curr_intensity.rows)
    {
      continue;
    }

    if (!err.empty() && err[i] > 20.0f) {
      continue;
    }

    matches_out.push_back(matches_in[i]);
    refined_prev_pts.push_back(p_prev);
    refined_curr_pts.push_back(p_curr);
  }
}

// ==== 2D画素 → 3Dバックプロジェクション ====
bool OdometryNode::backProjectPointsTo3D(
  const std::vector<cv::Point2f> & pts_img,
  const cv::Mat & range_img,
  std::vector<Eigen::Vector3d> & pts_3d)
{
  pts_3d.clear();
  if (range_img.empty()) {
    return false;
  }

  const double theta_range = theta_max_ - theta_min_;
  const double phi_range   = phi_max_   - phi_min_;

  for (const auto & pt : pts_img) {
    int u = static_cast<int>(std::round(pt.x));
    int v = static_cast<int>(std::round(pt.y));

    if (u < 0 || u >= range_img.cols || v < 0 || v >= range_img.rows) {
      continue;
    }

    float r = range_img.at<float>(v, u);
    if (r <= 0.0f) {
      continue;
    }

    double u_norm = (static_cast<double>(u) + 0.5) / static_cast<double>(img_width_);
    double v_norm = (static_cast<double>(v) + 0.5) / static_cast<double>(img_height_);

    double theta = theta_min_ + theta_range * u_norm;
    double phi   = phi_min_   + phi_range   * v_norm;

    double R = static_cast<double>(r);
    double x = R * std::cos(phi) * std::cos(theta);
    double y = R * std::cos(phi) * std::sin(theta);
    double z = R * std::sin(phi);

    pts_3d.emplace_back(x, y, z);
  }

  return !pts_3d.empty();
}

// ==== Umeyama による SE(3) 推定 ====
bool OdometryNode::estimateMotionUmeyama(
  const std::vector<Eigen::Vector3d> & pts_prev,
  const std::vector<Eigen::Vector3d> & pts_curr,
  Eigen::Matrix4d & T_prev_curr,
  double & rmse)
{
  T_prev_curr = Eigen::Matrix4d::Identity();
  rmse = 1e6;

  std::size_t N = std::min(pts_prev.size(), pts_curr.size());
  if (N < 6) {
    return false;
  }

  Eigen::Vector3d mu_prev = Eigen::Vector3d::Zero();
  Eigen::Vector3d mu_curr = Eigen::Vector3d::Zero();

  for (std::size_t i = 0; i < N; ++i) {
    mu_prev += pts_prev[i];
    mu_curr += pts_curr[i];
  }
  mu_prev /= static_cast<double>(N);
  mu_curr /= static_cast<double>(N);

  Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
  for (std::size_t i = 0; i < N; ++i) {
    Eigen::Vector3d q = pts_prev[i] - mu_prev;
    Eigen::Vector3d p = pts_curr[i] - mu_curr;
    S += q * p.transpose();
  }
  S /= static_cast<double>(N);

  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
    S, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = svd.matrixU();
  Eigen::Matrix3d V = svd.matrixV();

  if (U.determinant() * V.determinant() < 0.0) {
    Eigen::Matrix3d diag = Eigen::Matrix3d::Identity();
    diag(2, 2) = -1.0;
    U = U * diag;
  }

  Eigen::Matrix3d R = U * V.transpose();
  Eigen::Vector3d t = mu_prev - R * mu_curr;

  T_prev_curr.setIdentity();
  T_prev_curr.block<3, 3>(0, 0) = R;
  T_prev_curr.block<3, 1>(0, 3) = t;

  double e2_sum = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    Eigen::Vector3d p_est = R * pts_curr[i] + t;
    Eigen::Vector3d diff = pts_prev[i] - p_est;
    e2_sum += diff.squaredNorm();
  }
  rmse = std::sqrt(e2_sum / static_cast<double>(N));

  return true;
}

// ==== yaw 抽出 ====
double OdometryNode::rotationMatrixToYaw(const Eigen::Matrix3d & R) const
{
  return std::atan2(R(1, 0), R(0, 0));
}

// ==== Twist publish ====
void OdometryNode::publishTwist(
  const rclcpp::Time & stamp,
  const Eigen::Matrix4d & T_prev_curr,
  double dt,
  double rmse)
{
  geometry_msgs::msg::TwistWithCovarianceStamped msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = frame_id_base_;

  if (dt <= 0.0) {
    msg.twist.twist.linear.x = 0.0;
    msg.twist.twist.linear.y = 0.0;
    msg.twist.twist.linear.z = 0.0;
    msg.twist.twist.angular.x = 0.0;
    msg.twist.twist.angular.y = 0.0;
    msg.twist.twist.angular.z = 0.0;
  } else {
    Eigen::Vector3d t = T_prev_curr.block<3, 1>(0, 3);
    Eigen::Matrix3d R = T_prev_curr.block<3, 3>(0, 0);
    double yaw = rotationMatrixToYaw(R);

    double vx = t.x() / dt;
    double vy = t.y() / dt;
    double vz = t.z() / dt;
    double yawrate = yaw / dt;

    msg.twist.twist.linear.x = vx;
    msg.twist.twist.linear.y = vy;
    msg.twist.twist.linear.z = vz;
    msg.twist.twist.angular.x = 0.0;
    msg.twist.twist.angular.y = 0.0;
    msg.twist.twist.angular.z = yawrate;
  }

  double base_var_v = 0.05;
  double base_var_w = 0.02;
  double scale = 1.0 + rmse * 10.0;

  for (int i = 0; i < 36; ++i) {
    msg.twist.covariance[i] = 0.0;
  }

  msg.twist.covariance[0]  = base_var_v * scale;
  msg.twist.covariance[7]  = base_var_v * scale;
  msg.twist.covariance[14] = base_var_v * scale;

  msg.twist.covariance[21] = 9999.0;
  msg.twist.covariance[28] = 9999.0;
  msg.twist.covariance[35] = base_var_w * scale;

  twist_pub_->publish(msg);
}

// ==== 累積オドメトリ publish ====
void OdometryNode::publishOdometry(const rclcpp::Time & stamp)
{
  nav_msgs::msg::Odometry odom;
  odom.header.stamp = stamp;
  odom.header.frame_id = frame_id_world_;
  odom.child_frame_id = frame_id_base_;

  Eigen::Vector3d t = T_world_prev_.block<3, 1>(0, 3);
  Eigen::Matrix3d R = T_world_prev_.block<3, 3>(0, 0);
  Eigen::Quaterniond q(R);

  odom.pose.pose.position.x = t.x();
  odom.pose.pose.position.y = t.y();
  odom.pose.pose.position.z = t.z();

  odom.pose.pose.orientation.x = q.x();
  odom.pose.pose.orientation.y = q.y();
  odom.pose.pose.orientation.z = q.z();
  odom.pose.pose.orientation.w = q.w();

  for (int i = 0; i < 36; ++i) {
    odom.pose.covariance[i] = 0.0;
  }
  odom.pose.covariance[0]  = 0.5;
  odom.pose.covariance[7]  = 0.5;
  odom.pose.covariance[14] = 0.5;
  odom.pose.covariance[21] = 0.1;
  odom.pose.covariance[28] = 0.1;
  odom.pose.covariance[35] = 0.1;

  odom_pub_->publish(odom);
}

// ==== デバッグ用反射強度画像 publish ====
void OdometryNode::publishDebugImage(
  const rclcpp::Time & stamp,
  const cv::Mat & intensity_img)
{
  if (!publish_debug_image_) {
    return;
  }
  if (!debug_image_pub_) {
    return;
  }
  if (intensity_img.empty()) {
    return;
  }

  cv::Mat img_mono8;
  if (intensity_img.type() == CV_8UC1) {
    img_mono8 = intensity_img;
  } else {
    intensity_img.convertTo(img_mono8, CV_8UC1);
  }

  cv_bridge::CvImage cv_img;
  cv_img.header.stamp = stamp;
  cv_img.header.frame_id = frame_id_base_;
  cv_img.encoding = "mono8";
  cv_img.image = img_mono8;

  debug_image_pub_->publish(*cv_img.toImageMsg());
}

// ==== メインコールバック ====
void OdometryNode::cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
  rclcpp::Time stamp = msg->header.stamp;

  pcl::PointCloud<PointXYZIRT>::Ptr cloud(new pcl::PointCloud<PointXYZIRT>());
  convertRosMsgToPcl(*msg, cloud);
  if (!cloud || cloud->empty()) {
    RCLCPP_WARN(this->get_logger(), "Received empty cloud.");
    return;
  }

  // 0) 外れ値除去（オプション）
  applyOutlierFilters(cloud);

  // 1) デスキュー（deskew_enabled_ が false なら何もしない）
  deskewPointCloud(cloud, stamp);

  // 2) radiometric 補正
  radiometricCorrection(cloud);

  // 3) Range & Intensity 画像
  cv::Mat range_img, intensity_img;
  buildRangeIntensityImage(cloud, range_img, intensity_img);

  // 3.5) 画像前処理 (CLAHE + Blur)
  preprocessIntensityImage(intensity_img);

  // ★ デバッグ用に publish
  publishDebugImage(stamp, intensity_img);

  // 4) 特徴抽出 & 記述子
  std::vector<cv::KeyPoint> keypoints_curr;
  cv::Mat descriptors_curr;
  detectAndDescribe(intensity_img, keypoints_curr, descriptors_curr);

  if (!has_prev_) {
    prev_stamp_ = stamp;
    prev_range_img_ = range_img;
    prev_intensity_img_ = intensity_img;
    prev_keypoints_ = keypoints_curr;
    prev_descriptors_ = descriptors_curr.clone();
    has_prev_ = true;

    T_world_prev_ = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d T_id = Eigen::Matrix4d::Identity();
    publishTwist(stamp, T_id, 1.0, 100.0);
    publishOdometry(stamp);

    RCLCPP_INFO(this->get_logger(), "Initialized first frame for HP-IO.");
    return;
  }

  double dt = (stamp - prev_stamp_).seconds();
  if (dt <= 0.0) {
    RCLCPP_WARN(this->get_logger(), "Non-positive dt. Skip frame.");
    return;
  }

  // 5) マッチング
  std::vector<cv::DMatch> matches_initial;
  matchFeatures(prev_descriptors_, descriptors_curr, matches_initial);
  if (matches_initial.size() < 10) {
    RCLCPP_WARN(this->get_logger(), "Too few initial matches: %zu", matches_initial.size());
    Eigen::Matrix4d T_id = Eigen::Matrix4d::Identity();
    publishTwist(stamp, T_id, dt, 100.0);
    return;
  }

  // 6) LK でサブピクセル微調整
  std::vector<cv::DMatch> matches_refined;
  std::vector<cv::Point2f> prev_pts_refined;
  std::vector<cv::Point2f> curr_pts_refined;
  refineMatchesWithLK(
    prev_intensity_img_, intensity_img,
    prev_keypoints_, keypoints_curr,
    matches_initial,
    matches_refined,
    prev_pts_refined, curr_pts_refined);

  if (matches_refined.size() < 10) {
    RCLCPP_WARN(this->get_logger(), "Too few refined matches: %zu", matches_refined.size());
    Eigen::Matrix4d T_id = Eigen::Matrix4d::Identity();
    publishTwist(stamp, T_id, dt, 100.0);
    return;
  }

  // 7) 2D → 3D バックプロジェクション
  std::vector<Eigen::Vector3d> pts_prev_3d;
  std::vector<Eigen::Vector3d> pts_curr_3d;
  bool ok_prev = backProjectPointsTo3D(prev_pts_refined, prev_range_img_, pts_prev_3d);
  bool ok_curr = backProjectPointsTo3D(curr_pts_refined, range_img, pts_curr_3d);

  if (!ok_prev || !ok_curr) {
    RCLCPP_WARN(this->get_logger(), "Back-projection failed.");
    Eigen::Matrix4d T_id = Eigen::Matrix4d::Identity();
    publishTwist(stamp, T_id, dt, 100.0);
    return;
  }

  std::size_t N = std::min(pts_prev_3d.size(), pts_curr_3d.size());
  if (N < 6) {
    RCLCPP_WARN(this->get_logger(), "Too few 3D correspondences: %zu", N);
    Eigen::Matrix4d T_id = Eigen::Matrix4d::Identity();
    publishTwist(stamp, T_id, dt, 100.0);
    return;
  }

  pts_prev_3d.resize(N);
  pts_curr_3d.resize(N);

  // 8) Umeyama で SE(3)
  Eigen::Matrix4d T_prev_curr = Eigen::Matrix4d::Identity();
  double rmse = 1e6;
  bool ok_est = estimateMotionUmeyama(pts_prev_3d, pts_curr_3d, T_prev_curr, rmse);

  if (!ok_est) {
    RCLCPP_WARN(this->get_logger(), "Umeyama estimation failed.");
    Eigen::Matrix4d T_id = Eigen::Matrix4d::Identity();
    publishTwist(stamp, T_id, dt, 100.0);
    return;
  }

  // 9) Twist & Odometry 出力
  publishTwist(stamp, T_prev_curr, dt, rmse);

  // world←curr = (world←prev) * (prev←curr)
  T_world_prev_ = T_world_prev_ * T_prev_curr;
  publishOdometry(stamp);

  // 10) prev 更新
  prev_stamp_ = stamp;
  prev_range_img_ = range_img;
  prev_intensity_img_ = intensity_img;
  prev_keypoints_ = keypoints_curr;
  prev_descriptors_ = descriptors_curr.clone();
}

}  // namespace intensity_lidar_odometry
