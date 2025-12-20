#ifndef intensity_lidar_odometry__intensity_lidar_odometry_HPP_
#define intensity_lidar_odometry__intensity_lidar_odometry_HPP_

#include <memory>
#include <string>
#include <vector>
#include <deque>
#include <mutex>
#include <cstdint>
#include <random>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "geometry_msgs/msg/twist_with_covariance_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"

#ifndef PCL_NO_PRECOMPILE
#define PCL_NO_PRECOMPILE
#endif


#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/search/kdtree.h>
#include <pcl/search/organized.h>


#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

namespace intensity_lidar_odometry
{

// XYZ + intensity + timestamp + ring
struct PointXYZIRT
{
  PCL_ADD_POINT4D;
  float intensity;
  double timestamp;
  std::uint16_t ring;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
} EIGEN_ALIGN16;

}  // namespace intensity_lidar_odometry

// PCL登録
POINT_CLOUD_REGISTER_POINT_STRUCT(
  intensity_lidar_odometry::PointXYZIRT,
  (float, x, x)
  (float, y, y)
  (float, z, z)
  (float, intensity, intensity)
  (double, timestamp, timestamp)
  (std::uint16_t, ring, ring)
)

namespace intensity_lidar_odometry
{

class OdometryNode : public rclcpp::Node
{
public:
  explicit OdometryNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:

  // ==== コールバック ====
  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);

  // ==== PointCloud2 → PCL ====
  void convertRosMsgToPcl(
    const sensor_msgs::msg::PointCloud2 & msg,
    pcl::PointCloud<PointXYZIRT>::Ptr & cloud_out);

  // ==== 外れ値除去 ====
  void applyOutlierFilters(pcl::PointCloud<PointXYZIRT>::Ptr & cloud);
  void applyRangeFilter(pcl::PointCloud<PointXYZIRT>::Ptr & cloud,
    double range_min,
    double range_max);

  // ==== radiometric補正（距離補正 + ring正規化 + クリップ） ====
  void radiometricCorrection(pcl::PointCloud<PointXYZIRT>::Ptr & cloud);

  // ==== 点群 → Range & Intensity画像 ====
  void buildRangeIntensityImage(
    const pcl::PointCloud<PointXYZIRT>::Ptr & cloud,
    cv::Mat & range_img,
    cv::Mat & intensity_img,
    cv::Mat & xyz_img);
  // ==== 強度画像の前処理（CLAHE, Blur） ====
  void preprocessIntensityImage(cv::Mat & intensity_img);

  // ==== 特徴抽出用マスク生成（地面マスク + 低テクスチャマスク） ====
  void buildFeatureMask(const cv::Mat & intensity_img, cv::Mat & mask);

  // ==== デスキュー ====
  void deskewPointCloud(
    pcl::PointCloud<PointXYZIRT>::Ptr & cloud,
    const rclcpp::Time & cloud_stamp);

  bool getAverageAngularVelocity(
    const rclcpp::Time & start,
    const rclcpp::Time & end,
    Eigen::Vector3d & omega_avg);

  // ==== 特徴検出 & 記述子 ====
  void detectAndDescribe(
    const cv::Mat & intensity_img,
    std::vector<cv::KeyPoint> & keypoints,
    cv::Mat & descriptors);

  // ==== 特徴マッチング ====
  void matchFeatures(
    const cv::Mat & desc_prev,
    const cv::Mat & desc_curr,
    std::vector<cv::DMatch> & good_matches);

  // ==== LKでフォトメトリック微調整 ====
  void refineMatchesWithLK(
    const cv::Mat & prev_intensity,
    const cv::Mat & curr_intensity,
    const std::vector<cv::KeyPoint> & kpts_prev,
    const std::vector<cv::KeyPoint> & kpts_curr,
    const std::vector<cv::DMatch> & matches_in,
    std::vector<cv::DMatch> & matches_out,
    std::vector<cv::Point2f> & refined_prev_pts,
    std::vector<cv::Point2f> & refined_curr_pts);

  // ==== キーポイント → 3Dバックプロジェクション ====
  bool backProjectPointsTo3D(
    const std::vector<cv::Point2f> & pts_img,
    const cv::Mat & range_img,
    std::vector<Eigen::Vector3d> & pts_3d);

  bool backProjectCorrespondencesTo3D(
    const std::vector<cv::Point2f> & prev_pts,
    const std::vector<cv::Point2f> & curr_pts,
    const cv::Mat & prev_range,
    const cv::Mat & curr_range,
    std::vector<Eigen::Vector3d> & prev_3d,
    std::vector<Eigen::Vector3d> & curr_3d);


  // ==== 3D対応からSE(3)推定 ====
  bool estimateMotionUmeyama(
    const std::vector<Eigen::Vector3d> & pts_prev,
    const std::vector<Eigen::Vector3d> & pts_curr,
    Eigen::Matrix4d & T_prev_curr,
    double & rmse);

  bool estimateMotionUmeyamaRansac(
    const std::vector<Eigen::Vector3d> & pts_prev,
    const std::vector<Eigen::Vector3d> & pts_curr,
    Eigen::Matrix4d & T_prev_curr,
    double & rmse);

  float findValidRange(const cv::Mat& range_img, int u, int v, int win);


  // ==== 出力 ====
  void publishTwist(
    const rclcpp::Time & stamp,
    const Eigen::Matrix4d & T_prev_curr,
    double dt,
    double rmse,
    double v);

  void publishOdometry(const rclcpp::Time & stamp);

  // デバッグ用強度画像 publish
  void publishDebugImage(const rclcpp::Time & stamp, const cv::Mat & intensity_img);

  double rotationMatrixToYaw(const Eigen::Matrix3d & R) const;

  double postprocess(const Eigen::Matrix4d & T_prev_curr,double dt);

  double low_pass(double y,double u,double dt,double time_constant);

  void speed_limiter(double &v);
  bool isStopped(double v);

  // ==== 内部状態 ====
  bool has_prev_;
  rclcpp::Time prev_stamp_;

  cv::Mat prev_range_img_;      // CV_32FC1
  cv::Mat prev_intensity_img_;  // CV_8UC1
  std::vector<cv::KeyPoint> prev_keypoints_;
  cv::Mat prev_descriptors_;
  cv::Mat prev_xyz_img_;  // CV_32FC3  (x,y,z)

  Eigen::Matrix4d T_world_prev_;  // world←prev 累積Pose

  // IMUバッファ
  std::deque<sensor_msgs::msg::Imu> imu_buffer_;
  std::mutex imu_mutex_;

  // ==== パラメータ ====
  std::string pointcloud_topic_;
  std::string imu_topic_;
  std::string frame_id_base_;
  std::string frame_id_world_;

  int img_width_;
  int img_height_;

  double theta_min_;
  double theta_max_;
  double phi_min_;
  double phi_max_;

  double range_min_;
  double range_max_;

  double intensity_clip_min_;
  double intensity_clip_max_;

  int max_features_;
  double akaze_threshold_;

  bool deskew_enabled_;
  double imu_buffer_duration_sec_;

  // 点群の相対時間フィールド
  std::string time_field_name_;
  double time_scale_;  // raw_time * time_scale → [s]

  // 特徴種別: "akaze" or "sift"
  std::string feature_type_;

  // デバッグ画像 publish ON/OFF
  bool publish_debug_image_;
  std::string debug_image_topic_;

  // ---- 追加: 前処理関連フラグ・パラメータ ----
  // 距離補正 I * r^alpha
  bool enable_distance_intensity_correction_;
  double intensity_distance_alpha_;

  // ring ごとの正規化
  bool enable_ring_normalization_;
  bool has_ring_field_;

  // 外れ値除去 SOR
  bool enable_outlier_sor_;
  int sor_mean_k_;
  double sor_stddev_mul_thresh_;

  // 外れ値除去 Radius
  bool enable_outlier_radius_;
  double radius_search_;
  int radius_min_neighbors_;

  // 画像前処理: CLAHE
  bool enable_clahe_;
  double clahe_clip_limit_;
  int clahe_tile_grid_x_;
  int clahe_tile_grid_y_;

  // 画像前処理: Gaussian blur
  bool enable_gaussian_blur_;
  int gaussian_kernel_size_;
  double gaussian_sigma_;

  // 特徴マスク: 地面マスク
  bool enable_ground_mask_;
  double ground_mask_ratio_;  // 画像下側の何割をマスクするか

  // 特徴マスク: 低テクスチャマスク
  bool enable_low_texture_mask_;
  int low_texture_window_size_;
  double low_texture_var_threshold_;

  bool use_ring_field_;

  double max_acc_;
  std::deque<double> velocity_buffer_;
  double velocity_lidar_temp_;
  size_t velocity_window_size_;
  bool use_median_filter_;
  bool use_rate_limter_;
  double prev_velocity_;
  double time_const_;
  double max_velocity_limt_;
  std::deque<double> acc_buffer_;
  std::deque<double> yaw_rate_buffer_;  
  size_t acc_window_size_, yaw_rate_window_size_;
  double acc_var_threshold_, yaw_rate_var_threshold_,v_threshold_;
  bool stop_flag_;


    // ==== ROS I/F ====
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr twist_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_image_pub_;

  // ==== OpenCV Feature Extractor ====
  cv::Ptr<cv::Feature2D> feature_;
};

}  // namespace intensity_lidar_odometry

#endif  // intensity_lidar_odometry__intensity_lidar_odometry_HPP_
