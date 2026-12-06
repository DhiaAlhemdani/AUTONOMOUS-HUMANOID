// ROS-free harness for the exact pinned GLIM ROS2 callback, MIT licensed upstream.
// Doubles deliberately model only callback dependencies; this is not a ROS test.
#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
namespace Eigen {
template<typename T> using aligned_allocator = std::allocator<T>;
struct Vector4d { double x = 0; };
struct Isometry3d {
  double offset = 0;
  Vector4d operator*(const Vector4d& p) const { return {p.x + offset}; }
  Isometry3d operator*(const Isometry3d& p) const { return {offset + p.offset}; }
};
}
namespace rclcpp {
struct Time { long long tick = 0; double seconds() const { return double(tick); } };
std::chrono::seconds operator-(Time a, Time b) { return std::chrono::seconds(a.tick - b.tick); }
long long clock_tick = 0;
struct Clock { explicit Clock(int) {} Time now() { return {clock_tick}; } };
}
namespace rcl_clock_type_t { constexpr int RCL_ROS_TIME = 0; }
namespace gtsam_points {
struct PointCloud {
  using ConstPtr = std::shared_ptr<const PointCloud>;
  size_t num_points = 0;
  Eigen::Vector4d* points = nullptr;
  size_t size() const { return num_points; }
};
struct PointCloudCPU : PointCloud {
  using Ptr = std::shared_ptr<PointCloudCPU>;
  std::vector<Eigen::Vector4d> points_storage;
};
}
namespace glim {
struct OdometryFrame { double stamp = 1.; };
struct SubMap {
  using Ptr = std::shared_ptr<SubMap>;
  using ConstPtr = std::shared_ptr<const SubMap>;
  std::vector<std::shared_ptr<OdometryFrame>> odom_frames;
  Eigen::Isometry3d T_world_origin, T_origin_endpoint_R;
  gtsam_points::PointCloudCPU::Ptr frame;
};
struct Traj { void update_anchor(double, const Eigen::Isometry3d&) {} };
struct Message { std::vector<double> points; };
std::shared_ptr<Message> frame_to_pointcloud2(const std::string&, double, const gtsam_points::PointCloudCPU& cloud) {
  auto result = std::make_shared<Message>();
  for (size_t i = 0; i < cloud.size(); ++i) result->points.push_back(cloud.points[i].x);
  return result;
}
struct Publisher {
  int subscriptions = 1;
  std::vector<Message> messages;
  int get_subscription_count() const { return subscriptions; }
  void publish(const Message& msg) { messages.push_back(msg); }
};
struct Logger { void warn(const char*) {} };
struct RvizViewer {
  std::mutex trajectory_mutex;
  std::shared_ptr<Traj> trajectory = std::make_shared<Traj>();
  std::vector<gtsam_points::PointCloud::ConstPtr> submaps;
  std::shared_ptr<Publisher> map_pub = std::make_shared<Publisher>();
  rclcpp::Time last_globalmap_pub_time{};
  std::shared_ptr<Logger> logger = std::make_shared<Logger>();
  std::string map_frame_id = "map";
  std::vector<std::function<void()>> queue;
  void invoke(const std::function<void()>& f) { queue.push_back(f); }
  void flush() { auto tasks = queue; queue.clear(); for (const auto& task : tasks) task(); }
  void globalmap_on_update_submaps(const std::vector<SubMap::Ptr>& submaps);
};
#include "rviz_callback.inc"
}
static glim::SubMap::Ptr make_submap(double point, double offset) {
  auto map = std::make_shared<glim::SubMap>();
  map->odom_frames.push_back(std::make_shared<glim::OdometryFrame>());
  map->T_world_origin.offset = offset;
  map->frame = std::make_shared<gtsam_points::PointCloudCPU>();
  map->frame->num_points = 1;
  map->frame->points_storage.push_back({point});
  map->frame->points = map->frame->points_storage.data();
  return map;
}
static void expect(bool ok, const char* description) {
  if (!ok) { std::cerr << description << '\n'; std::exit(1); }
}
int main() {
  glim::RvizViewer viewer;
  auto a = make_submap(1, 10);
  auto b = make_submap(2, 30);
  std::vector<glim::SubMap::Ptr> maps{a};
  rclcpp::clock_tick = 20;
  viewer.globalmap_on_update_submaps(maps);
  a->T_world_origin.offset = 20;  // queued work must use its callback snapshot
  viewer.flush();
  expect(viewer.map_pub->messages.size() == 1 && viewer.map_pub->messages.back().points == std::vector<double>{11}, "first snapshot");
  rclcpp::clock_tick = 25;
  viewer.globalmap_on_update_submaps(maps);
  viewer.flush();  // throttle, but same-submap update still occurred
  expect(viewer.map_pub->messages.size() == 1, "throttle");
  rclcpp::clock_tick = 40;
  viewer.globalmap_on_update_submaps(maps);
  viewer.flush();
  expect(viewer.map_pub->messages.size() == 2 && viewer.map_pub->messages.back().points == std::vector<double>{21}, "repeat without duplicate");
  maps.push_back(b);
  viewer.map_pub->subscriptions = 0;
  rclcpp::clock_tick = 60;
  viewer.globalmap_on_update_submaps(maps);
  viewer.flush();
  expect(viewer.map_pub->messages.size() == 2, "no subscriber");
  viewer.map_pub->subscriptions = 1;
  rclcpp::clock_tick = 80;
  viewer.globalmap_on_update_submaps(maps);
  viewer.flush();
  expect(viewer.map_pub->messages.size() == 3 && viewer.map_pub->messages.back().points == std::vector<double>({21, 32}), "resubscribe and insertion");
  // Snapshot must also handle a smaller set (e.g. a reloaded mapping session).
  maps = {b};
  rclcpp::clock_tick = 100;
  viewer.globalmap_on_update_submaps(maps);
  viewer.flush();
  expect(viewer.map_pub->messages.size() == 4 && viewer.map_pub->messages.back().points == std::vector<double>{32}, "smaller snapshot");
  std::cout << "callback snapshots, throttle, re-subscribe and updates passed\n";
}
