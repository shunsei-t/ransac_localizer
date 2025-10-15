#include <memory>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <iostream>
#include <random>
#include <cmath>
#include <functional>
#include <Eigen/Dense>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"

#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Matrix3x3.h"
#include "tf2_ros/transform_broadcaster.h"

using namespace std::chrono_literals;

struct LineSegment {
  double x1, y1, x2, y2;
};

struct Point {
  double x, y;
  int cluster_id=-1;
  bool operator==(const Point &rhs) const { return x==rhs.x && y==rhs.y; }
};

class RansacLocalizer : public rclcpp::Node
{
public:
  RansacLocalizer() : Node("ransac_localizer")
  {
    // --- パラメータ宣言と取得 ---
    this->declare_parameter<std::string>("map", "");
    std::string map_file = this->get_parameter("map").as_string();
    if (!map_file.empty()) {
      load_map(map_file);
    }
    this->declare_parameter<double>("ransac_threshold", 0.01);
    ransac_threshold_ = this->get_parameter("ransac_threshold").as_double();
    this->declare_parameter<int>("ransac_iter", 100);
    ransac_iter_ = this->get_parameter("ransac_iter").as_int();
    this->declare_parameter<int>("ransac_points_num", 5);
    ransac_points_num_ = this->get_parameter("ransac_points_num").as_int();
    this->declare_parameter<double>("ransac_max_trans", 1.0);
    ransac_max_trans_ = this->get_parameter("ransac_max_trans").as_double();
    this->declare_parameter<double>("ransac_max_rot", M_PI/6.0);
    ransac_max_rot_ = this->get_parameter("ransac_max_rot").as_double();
    this->declare_parameter<double>("dbscan_eps", 0.01);
    dbscan_eps_ = this->get_parameter("dbscan_eps").as_double();
    this->declare_parameter<int>("dbscan_min_points", 500);
    dbscan_min_points_ = this->get_parameter("dbscan_min_points").as_int();
    this->declare_parameter<double>("ransac_line_threshould", 0.01);
    ransac_line_threshould_ = this->get_parameter("ransac_line_threshould").as_double();
    this->declare_parameter<int>("ransac_line_iter", 100);
    ransac_line_iter_ = this->get_parameter("ransac_line_iter").as_int();

    // --- Publisher ---
    marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
      "/map_marker", 1);
    seg_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
      "/segment_marker", 1);

    tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(*this);

    // --- Subscriber ---
    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", 10,
      std::bind(&RansacLocalizer::scan_callback, this, std::placeholders::_1));

    initpose_sub_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/initialpose", 1,
      std::bind(&RansacLocalizer::initialpose_callback, this, std::placeholders::_1));

    // --- Timer ---
    timer_ = this->create_wall_timer(
      1s, std::bind(&RansacLocalizer::timer_callback, this));

    RCLCPP_INFO(this->get_logger(), "ransac_localizer node started.");
  }

private:
  // --- メンバ変数 ---
  std::vector<LineSegment> map_segments_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr seg_pub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initpose_sub_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::TimerBase::SharedPtr timer_;

  double pose_x_{0.0};
  double pose_y_{0.0};
  double pose_yaw_{0.0};

  double ransac_threshold_;
  int ransac_iter_;
  int ransac_points_num_;
  double ransac_max_trans_;
  double ransac_max_rot_;
  double dbscan_eps_;
  int dbscan_min_points_;
  double ransac_line_threshould_;
  int ransac_line_iter_;

  // --- CSVからマップを読み込む ---
  void load_map(const std::string &filename)
  {
    std::ifstream ifs(filename);
    if (!ifs.is_open()) {
      RCLCPP_ERROR(this->get_logger(), "Failed to open map file: %s", filename.c_str());
      return;
    }

    std::string line;
    // ヘッダ行をスキップ
    std::getline(ifs, line);

    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      std::stringstream ss(line);
      std::string cell;
      std::vector<double> vals;
      while (std::getline(ss, cell, ',')) {
        try {
          vals.push_back(std::stod(cell));
        } catch (...) {
          RCLCPP_WARN(this->get_logger(), "Invalid CSV cell: %s", cell.c_str());
        }
      }
      if (vals.size() == 4) {
        map_segments_.push_back({vals[0], vals[1], vals[2], vals[3]});
      }
    }

    RCLCPP_INFO(this->get_logger(), "Loaded %zu line segments from map", map_segments_.size());
  }

  // --- RVizに線分を可視化 ---
  void publish_map_marker()
  {
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = "map";
    marker.header.stamp = this->get_clock()->now();
    marker.ns = "map";
    marker.id = 0;
    marker.type = visualization_msgs::msg::Marker::LINE_LIST;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.scale.x = 0.02; // 線の太さ
    marker.color.a = 1.0;
    marker.color.r = 0.0;
    marker.color.g = 1.0;
    marker.color.b = 0.0;

    for (auto &seg : map_segments_) {
      geometry_msgs::msg::Point p1, p2;
      p1.x = seg.x1;
      p1.y = seg.y1;
      p1.z = 0.0;
      p2.x = seg.x2;
      p2.y = seg.y2;
      p2.z = 0.0;
      marker.points.push_back(p1);
      marker.points.push_back(p2);
    }

    marker_pub_->publish(marker);
  }

  // --- scan_segs を RViz に可視化 ---
  void publish_scan_lines(const std::vector<LineSegment> &scan_segs) {
      if (scan_segs.empty()) return;

      visualization_msgs::msg::Marker marker;
      marker.header.frame_id = "base_scan"; // スキャン座標系に表示
      marker.header.stamp = this->get_clock()->now();
      marker.ns = "scan_lines";
      marker.id = 0;
      marker.type = visualization_msgs::msg::Marker::LINE_LIST;
      marker.action = visualization_msgs::msg::Marker::ADD;
      marker.scale.x = 0.02;  // 線の太さ
      marker.color.a = 1.0;
      marker.color.r = 1.0;
      marker.color.g = 0.0;
      marker.color.b = 0.0;

      for (auto &seg : scan_segs) {
          geometry_msgs::msg::Point p1, p2;
          p1.x = seg.x1; p1.y = seg.y1; p1.z = 0.0;
          p2.x = seg.x2; p2.y = seg.y2; p2.z = 0.0;
          marker.points.push_back(p1);
          marker.points.push_back(p2);
      }

      seg_pub_->publish(marker);
  }

  // --- Scanを点群に変換 ---
  std::vector<std::pair<double,double>> scan_to_points(
      const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    std::vector<std::pair<double,double>> points;
    double angle = msg->angle_min;
    for (size_t i = 0; i < msg->ranges.size(); i++) {
      double r = msg->ranges[i];
      if (r >= msg->range_min && r <= msg->range_max) {
        double x = r * cos(angle);
        double y = r * sin(angle);
        points.emplace_back(x, y);
      }
      angle += msg->angle_increment;
    }
    return points;
  }

    // --- 点から線分までの距離 ---
  double point_to_segment_dist(double px, double py, const LineSegment &seg)
  {
    double x1 = seg.x1, y1 = seg.y1, x2 = seg.x2, y2 = seg.y2;
    double dx = x2 - x1;
    double dy = y2 - y1;
    if (dx == 0 && dy == 0) {
      dx = px - x1;
      dy = py - y1;
      return std::sqrt(dx*dx + dy*dy);
    }
    double t = ((px - x1) * dx + (py - y1) * dy) / (dx*dx + dy*dy);
    t = std::max(0.0, std::min(1.0, t));
    double projx = x1 + t*dx;
    double projy = y1 + t*dy;
    dx = px - projx;
    dy = py - projy;
    return std::sqrt(dx*dx + dy*dy);
  }

  // --- scan点群から隣接する2直線を推定 ---
  std::vector<LineSegment> estimate_lines(const std::vector<std::pair<double,double>> &scan_pts) {
      struct Point { double x, y; int cluster_id=-1; };
      std::vector<Point> pts;
      for (auto &p : scan_pts) pts.push_back({p.first, p.second});

      const double eps = dbscan_eps_;    // 近傍距離[m]
      const int minPts = dbscan_min_points_; // 最小点数

      int cluster_id = 0;

      auto run_dbscan = [&](std::vector<Point>& pts) {
          cluster_id = 0;
          for (size_t i = 0; i < pts.size(); ++i) {
              if (pts[i].cluster_id != -1) continue;

              std::vector<size_t> neighbors;
              for (size_t j = 0; j < pts.size(); ++j)
                  if (std::hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y) <= eps)
                      neighbors.push_back(j);

              if (neighbors.size() < minPts) {
                  pts[i].cluster_id = 0;
                  continue;
              }

              ++cluster_id;
              pts[i].cluster_id = cluster_id;

              std::vector<size_t> seeds = neighbors;
              for (size_t k=0; k<seeds.size(); ++k) {
                  size_t idx = seeds[k];
                  if (pts[idx].cluster_id == 0) pts[idx].cluster_id = cluster_id;
                  if (pts[idx].cluster_id != -1) continue;
                  pts[idx].cluster_id = cluster_id;

                  // 近傍拡張
                  std::vector<size_t> sub_neighbors;
                  for (size_t j=0;j<pts.size();++j)
                      if (std::hypot(pts[idx].x - pts[j].x, pts[idx].y - pts[j].y) <= eps)
                          sub_neighbors.push_back(j);
                  if (sub_neighbors.size() >= minPts)
                      seeds.insert(seeds.end(), sub_neighbors.begin(), sub_neighbors.end());
              }
          }
      };

      // fit_ransac で inlier も返すように変更
      auto fit_ransac = [&](const std::vector<Point>& cluster, std::vector<Point>& inlier_pts) -> LineSegment {
          int RANSAC_ITER = ransac_line_iter_;
          double RANSAC_THRE = ransac_line_threshould_;
          double best_a=0, best_b=0;
          size_t best_inliers = 0;
          inlier_pts.clear();

          std::default_random_engine rng(std::random_device{}());
          std::uniform_int_distribution<size_t> dist(0, cluster.size()-1);

          for (int it=0; it<RANSAC_ITER; ++it) {
              size_t i1 = dist(rng), i2 = dist(rng);
              if (i1==i2) continue;
              double x1=cluster[i1].x, y1=cluster[i1].y;
              double x2=cluster[i2].x, y2=cluster[i2].y;
              // if (x2==x1) continue; // 垂直線は簡略のためスキップ
              double a = (y2 - y1)/(x2 - x1);
              double b = y1 - a*x1;

              std::vector<Point> temp_inliers;
              for (auto &p : cluster) {
                  double y_est = a*p.x + b;
                  if (std::fabs(p.y - y_est) < RANSAC_THRE) temp_inliers.push_back(p);
              }

              if (temp_inliers.size() > best_inliers) {
                  best_inliers = temp_inliers.size();
                  best_a = a;
                  best_b = b;
                  inlier_pts = temp_inliers;
              }
          }

          double x_min=1e9, x_max=-1e9;
          for (auto &p : inlier_pts) {
              if (p.x < x_min) x_min = p.x;
              if (p.x > x_max) x_max = p.x;
          }
          double y_min = best_a*x_min + best_b;
          double y_max = best_a*x_max + best_b;
          return {x_min, y_min, x_max, y_max};
      };

      std::vector<LineSegment> line_segs;
      LineSegment prev_seg;

      for (int iter=0; iter<2; ++iter) {
          run_dbscan(pts);

          // クラスタごとに点群抽出
          std::map<int,std::vector<Point>> clusters_map;
          for (auto &p : pts) if (p.cluster_id > 0) clusters_map[p.cluster_id].push_back(p);

          if (clusters_map.empty()) {
              RCLCPP_INFO(this->get_logger(), "Failure clustering (iter=%d)", iter);
              break;
          }

          std::vector<Point> selected_cluster;
          // if (iter == 0) {
              auto largest_cluster_it = std::max_element(
                  clusters_map.begin(), clusters_map.end(),
                  [](const auto &a,const auto &b){ return a.second.size() < b.second.size(); });
              selected_cluster = largest_cluster_it->second;
          // } else {
          //     double min_dist = 1e9;
          //     for (auto &[id, cluster] : clusters_map) {
          //         double cx=0, cy=0;
          //         for (auto &p : cluster) { cx+=p.x; cy+=p.y; }
          //         cx /= cluster.size(); cy /= cluster.size();

          //         double px = (prev_seg.x1 + prev_seg.x2)/2.0;
          //         double py = (prev_seg.y1 + prev_seg.y2)/2.0;

          //         double dist = std::hypot(cx-px, cy-py);
          //         if (dist < min_dist) {
          //             min_dist = dist;
          //             selected_cluster = cluster;
          //         }
          //     }
          // }

          std::vector<Point> inlier_pts;
          LineSegment seg = fit_ransac(selected_cluster, inlier_pts);
          line_segs.push_back(seg);
          prev_seg = seg;

          RCLCPP_INFO(this->get_logger(),
              "Iter %d: Cluster points=%zu/%zu, inliers=%zu", iter, selected_cluster.size(), pts.size(), inlier_pts.size());

          // --- RANSACにフィットした点のみ削除 ---
          const double EPS = 1e-6;
          std::vector<Point> remaining_pts;
          for (auto &p : pts) {
              bool is_inlier = false;
              for (auto &ip : inlier_pts) {
                  if (std::fabs(p.x - ip.x) < EPS && std::fabs(p.y - ip.y) < EPS) {
                      is_inlier = true;
                      break;
                  }
              }
              if (!is_inlier) remaining_pts.push_back(p);
          }
          pts = remaining_pts;
      }

      return line_segs;
  }

  // --- RANSACで最適な位置姿勢を推定 ---
  void ransac_localization(const std::vector<std::pair<double,double>> &scan_pts)
  {
      if (map_segments_.empty() || scan_pts.size() < ransac_points_num_) return;

      int best_inliers = -1;
      double best_x = pose_x_;
      double best_y = pose_y_;
      double best_yaw = pose_yaw_;

      int ITER   = ransac_iter_;
      double THRESH = ransac_threshold_;
      double MAX_TRANS = ransac_max_trans_;      // 平行移動[m]
      double MAX_ROT   = ransac_max_rot_; // 回転[rad] (30度)

      // スキャン点群から隣接する2線分を推定
      std::vector<LineSegment> scan_segs = estimate_lines(scan_pts);
      publish_scan_lines(scan_segs);

      for (int i = 0; i<map_segments_.size(); i++) {

          //segとscan_segsを用いて回転と平行移動を推測
          // map_segments[i]とmap_segments[i+1]、scan_segsを用いる
          double theta = 0.0;
          double tx = 0.0, ty = 0.0;
          //TODO
          if (scan_segs.size() >= 2 && i+1 < map_segments_.size()) {
              LineSegment &s1 = scan_segs[0];
              LineSegment &s2 = scan_segs[1];
              LineSegment &m1 = map_segments_[i];
              LineSegment &m2 = map_segments_[i+1];
              if (i == map_segments_.size()-1){
                LineSegment &m2 = map_segments_[0];
              } else {
                LineSegment &m2 = map_segments_[i+1];
              }

              // --- 角度推定 ---
              double angle_s1 = atan2(s1.y2 - s1.y1, s1.x2 - s1.x1);
              double angle_s2 = atan2(s2.y2 - s2.y1, s2.x2 - s2.x1);
              double angle_m1 = atan2(m1.y2 - m1.y1, m1.x2 - m1.x1);
              double angle_m2 = atan2(m2.y2 - m2.y1, m2.x2 - m2.x1);

              // 回転平均
              theta = ((angle_m1 - angle_s1) + (angle_m2 - angle_s2)) / 2.0;

              // --- 平行移動 ---
              double sx = (s1.x1 + s2.x1)/2.0;
              double sy = (s1.y1 + s2.y1)/2.0;
              double mx = (m1.x1 + m2.x1)/2.0;
              double my = (m1.y1 + m2.y1)/2.0;

              double sx_rot = cos(theta)*sx - sin(theta)*sy;
              double sy_rot = sin(theta)*sx + cos(theta)*sy;

              tx = mx - sx_rot;
              ty = my - sy_rot;
          }

          // --- 差分チェック ---
          double dx = tx - pose_x_;
          double dy = ty - pose_y_;
          double dist_diff = std::hypot(dx, dy);
          double dyaw = std::fabs(theta - pose_yaw_);
          if (dyaw > M_PI) dyaw = 2*M_PI - dyaw;

          if (dist_diff > MAX_TRANS || dyaw > MAX_ROT) {
              // 前回姿勢から外れすぎ → スキップ
              continue;
          }

          // --- inlier数を計算 ---
          int inliers = 0;
          for (auto [x, y] : scan_pts) {
              double gx = cos(theta)*x - sin(theta)*y + tx;
              double gy = sin(theta)*x + cos(theta)*y + ty;

              for (auto &mseg : map_segments_) {
                  if (point_to_segment_dist(gx, gy, mseg) < THRESH) {
                      inliers++;
                      break;
                  }
              }
          }

          if (inliers > best_inliers) {
              best_inliers = inliers;
              best_x = tx;
              best_y = ty;
              best_yaw = theta;
          }
      }

      // ベスト候補が見つかれば更新
      if (best_inliers >= 0) {
          pose_x_ = best_x;
          pose_y_ = best_y;
          pose_yaw_ = best_yaw;

          RCLCPP_INFO(this->get_logger(),
              "RANSAC pose: (%.2f, %.2f, %.2f rad) inliers=%d",
              pose_x_, pose_y_, pose_yaw_, best_inliers);
      } else {
          RCLCPP_WARN(this->get_logger(), "RANSAC found no valid candidate (all rejected)");
      }
  }


  // --- Scanコールバック ---
  void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    auto start = std::chrono::high_resolution_clock::now();
    auto scan_pts = scan_to_points(msg);

    // RANSACで推定
    ransac_localization(scan_pts);

    // TF配信
    geometry_msgs::msg::TransformStamped t;
    t.header.stamp = this->get_clock()->now();
    t.header.frame_id = "map";
    t.child_frame_id = msg->header.frame_id;
    t.transform.translation.x = pose_x_;
    t.transform.translation.y = pose_y_;
    t.transform.translation.z = 0.0;

    tf2::Quaternion q;
    q.setRPY(0, 0, pose_yaw_);
    t.transform.rotation.x = q.x();
    t.transform.rotation.y = q.y();
    t.transform.rotation.z = q.z();
    t.transform.rotation.w = q.w();

    tf_broadcaster_->sendTransform(t);

    // --- 終了時刻 ---
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    RCLCPP_INFO(this->get_logger(), "scan_callback duration: %ld ms", duration.count());
  }

  // --- initialposeコールバック ---
  void initialpose_callback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg)
  {
    pose_x_ = msg->pose.pose.position.x;
    pose_y_ = msg->pose.pose.position.y;

    tf2::Quaternion q(
      msg->pose.pose.orientation.x,
      msg->pose.pose.orientation.y,
      msg->pose.pose.orientation.z,
      msg->pose.pose.orientation.w);

    double roll, pitch, yaw;
    tf2::Matrix3x3(q).getRPY(roll, pitch, yaw);
    pose_yaw_ = yaw;

    RCLCPP_INFO(this->get_logger(),
      "Initial pose set: (%.2f, %.2f, %.2f rad)", pose_x_, pose_y_, pose_yaw_);
  }


  void timer_callback()
  {
    publish_map_marker();
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<RansacLocalizer>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
