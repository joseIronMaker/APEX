/**
 * object_detection_parking.cpp — Short-range LiDAR detection for parking
 *
 * Inspired by TMR-AVIM: reduced range (1.0m), ROI 70-290°,
 * temporal persistence filter to eliminate transient noise.
 * Publishes to the same topics as object_detection_pcl so the
 * parking controller works without topic changes.
 */

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/common/centroid.h>
#include <pcl/common/common.h>
#include <pcl_conversions/pcl_conversions.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.hpp>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <chrono>
#include <deque>

class ObjectDetectionParking : public rclcpp::Node
{
private:
    // ROS2
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3>::SharedPtr obstacle_summary_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr obstacle_zones_pub_;
    image_transport::Publisher debug_image_pub_;

    // Range & ROI
    float range_max_;
    float range_min_;
    float initial_angle_;
    float end_angle_;

    // Clustering
    double cluster_tolerance_;
    int min_cluster_size_;
    int max_cluster_size_;

    // Outlier filter
    bool use_outlier_filter_;
    int outlier_mean_k_;
    double outlier_stddev_;

    // Temporal persistence filter
    int persist_window_;
    int persist_min_;
    float persist_radius_;
    struct Snapshot { float x, y; };
    std::deque<std::vector<Snapshot>> history_;

    // Cluster info
    struct CInfo {
        float cx, cy, dist, angle;
        size_t npts;
        float mnx, mny, mxx, mxy;
    };

    // Zone boundaries
    double front_zone_start_;
    double front_zone_end_;

    // Visualization
    cv::Mat image_;
    static constexpr int IMG_SZ = 500;
    static constexpr int IMG_C  = 250;
    bool enable_web_view_;
    bool headless_;
    std::vector<cv::Scalar> colors_;

    // FPS
    double fps_ = 0;

    // Param callback
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr pcb_;

public:
    ObjectDetectionParking() : Node("object_detection_parking")
    {
        // Same range as object_detection_pcl — needed for front obstacle detection
        declare_parameter("range_max", 2.0);
        declare_parameter("range_min", 0.08);
        declare_parameter("initial_angle", 70.0);
        declare_parameter("end_angle", 290.0);

        declare_parameter("cluster_tolerance", 0.08);
        declare_parameter("min_cluster_size", 3);
        declare_parameter("max_cluster_size", 5000);

        declare_parameter("use_outlier_filter", true);
        declare_parameter("outlier_mean_k", 8);
        declare_parameter("outlier_stddev", 0.5);

        declare_parameter("persist_window", 5);
        declare_parameter("persist_min", 2);
        declare_parameter("persist_radius", 0.06);

        declare_parameter("front_zone_start", 160.0);
        declare_parameter("front_zone_end", 200.0);

        declare_parameter("enable_web_view", true);
        declare_parameter("headless", true);

        load();

        scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan", 10, std::bind(&ObjectDetectionParking::scanCB, this, std::placeholders::_1));

        obstacle_summary_pub_ = create_publisher<geometry_msgs::msg::Vector3>("/obstacle_summary", 10);
        obstacle_zones_pub_   = create_publisher<std_msgs::msg::Float32MultiArray>("/obstacle_zones", 10);

        if (enable_web_view_)
        {
            debug_image_pub_ = image_transport::create_publisher(this, "/object_detection/debug_image");
            RCLCPP_INFO(get_logger(), "Web view ON -> /object_detection/debug_image");
        }

        initColors();

        pcb_ = add_on_set_parameters_callback(
            std::bind(&ObjectDetectionParking::onParam, this, std::placeholders::_1));

        RCLCPP_INFO(get_logger(), "Parking detection ready  range=[%.2f,%.2f]m  persist=%d/%d r=%.2f",
                    range_min_, range_max_, persist_min_, persist_window_, persist_radius_);
    }

private:
    void load()
    {
        range_max_        = get_parameter("range_max").as_double();
        range_min_        = get_parameter("range_min").as_double();
        initial_angle_    = get_parameter("initial_angle").as_double();
        end_angle_        = get_parameter("end_angle").as_double();
        cluster_tolerance_= get_parameter("cluster_tolerance").as_double();
        min_cluster_size_ = get_parameter("min_cluster_size").as_int();
        max_cluster_size_ = get_parameter("max_cluster_size").as_int();
        use_outlier_filter_= get_parameter("use_outlier_filter").as_bool();
        outlier_mean_k_   = get_parameter("outlier_mean_k").as_int();
        outlier_stddev_   = get_parameter("outlier_stddev").as_double();
        persist_window_   = get_parameter("persist_window").as_int();
        persist_min_      = get_parameter("persist_min").as_int();
        persist_radius_   = get_parameter("persist_radius").as_double();
        front_zone_start_ = get_parameter("front_zone_start").as_double();
        front_zone_end_   = get_parameter("front_zone_end").as_double();
        enable_web_view_  = get_parameter("enable_web_view").as_bool();
        headless_         = get_parameter("headless").as_bool();
    }

    rcl_interfaces::msg::SetParametersResult onParam(const std::vector<rclcpp::Parameter>& ps)
    {
        for (auto& p : ps)
        {
            auto& n = p.get_name();
            if      (n == "range_max")         range_max_ = p.as_double();
            else if (n == "range_min")         range_min_ = p.as_double();
            else if (n == "initial_angle")     initial_angle_ = p.as_double();
            else if (n == "end_angle")         end_angle_ = p.as_double();
            else if (n == "cluster_tolerance") cluster_tolerance_ = p.as_double();
            else if (n == "min_cluster_size")  min_cluster_size_ = p.as_int();
            else if (n == "max_cluster_size")  max_cluster_size_ = p.as_int();
            else if (n == "use_outlier_filter")use_outlier_filter_ = p.as_bool();
            else if (n == "outlier_mean_k")    outlier_mean_k_ = p.as_int();
            else if (n == "outlier_stddev")    outlier_stddev_ = p.as_double();
            else if (n == "persist_window")    persist_window_ = p.as_int();
            else if (n == "persist_min")       persist_min_ = p.as_int();
            else if (n == "persist_radius")    persist_radius_ = p.as_double();
            else if (n == "front_zone_start")  front_zone_start_ = p.as_double();
            else if (n == "front_zone_end")    front_zone_end_ = p.as_double();
            RCLCPP_INFO(get_logger(), "Param: %s", n.c_str());
        }
        rcl_interfaces::msg::SetParametersResult r;
        r.successful = true;
        return r;
    }

    // ── Main callback ──
    void scanCB(const sensor_msgs::msg::LaserScan::SharedPtr scan)
    {
        auto t0 = std::chrono::steady_clock::now();

        // 1. Laser → point cloud (short range)
        auto cloud = toCloud(scan);
        if (cloud->points.empty()) return;

        // 2. Outlier removal
        if (use_outlier_filter_ && cloud->points.size() > static_cast<size_t>(outlier_mean_k_))
        {
            pcl::PointCloud<pcl::PointXYZ>::Ptr filt(new pcl::PointCloud<pcl::PointXYZ>());
            pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
            sor.setInputCloud(cloud);
            sor.setMeanK(outlier_mean_k_);
            sor.setStddevMulThresh(outlier_stddev_);
            sor.filter(*filt);
            cloud = filt;
        }

        // 3. Euclidean clustering
        std::vector<pcl::PointIndices> indices;
        if (cloud->points.size() >= static_cast<size_t>(min_cluster_size_))
        {
            pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
            tree->setInputCloud(cloud);
            pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
            ec.setClusterTolerance(cluster_tolerance_);
            ec.setMinClusterSize(min_cluster_size_);
            ec.setMaxClusterSize(max_cluster_size_);
            ec.setSearchMethod(tree);
            ec.setInputCloud(cloud);
            ec.extract(indices);
        }

        // 4. Extract cluster info
        std::vector<CInfo> clusters;
        for (auto& idx : indices)
        {
            pcl::PointCloud<pcl::PointXYZ>::Ptr cc(new pcl::PointCloud<pcl::PointXYZ>());
            for (auto& i : idx.indices) cc->points.push_back(cloud->points[i]);
            Eigen::Vector4f cen;
            pcl::compute3DCentroid(*cc, cen);
            pcl::PointXYZ mn, mx;
            pcl::getMinMax3D(*cc, mn, mx);
            float d = std::sqrt(cen[0]*cen[0] + cen[1]*cen[1]);
            float a = std::atan2(cen[1], cen[0]) * 180.0f / M_PI;
            if (a < 0) a += 360.0f;
            clusters.push_back({cen[0], cen[1], d, a,
                                idx.indices.size(),
                                mn.x, mn.y, mx.x, mx.y});
        }

        // 5. Temporal persistence filter
        applyPersistence(clusters, indices);

        // 6. Publish
        publish(clusters);

        // 7. Visualize
        if (enable_web_view_)
            visualize(cloud, indices, clusters, t0);
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr toCloud(const sensor_msgs::msg::LaserScan::SharedPtr& scan)
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
        float angle = scan->angle_min;
        for (size_t i = 0; i < scan->ranges.size(); ++i, angle += scan->angle_increment)
        {
            float r = scan->ranges[i];
            if (r < range_min_ || r > range_max_ || std::isnan(r) || std::isinf(r))
                continue;

            float deg = angle * 180.0f / M_PI;
            if (deg < 0) deg += 360.0f;

            bool in = (initial_angle_ >= end_angle_)
                ? (deg >= initial_angle_ || deg <= end_angle_)
                : (deg >= initial_angle_ && deg <= end_angle_);
            if (!in) continue;

            pcl::PointXYZ pt;
            pt.x = r * std::cos(angle);
            pt.y = r * std::sin(angle);
            pt.z = 0;
            cloud->points.push_back(pt);
        }
        cloud->width = cloud->points.size();
        cloud->height = 1;
        cloud->is_dense = false;
        return cloud;
    }

    // ── Temporal persistence: reject clusters not seen in enough recent frames ──
    void applyPersistence(std::vector<CInfo>& clusters,
                          std::vector<pcl::PointIndices>& indices)
    {
        if (persist_min_ <= 0 || persist_window_ <= 0) return;

        // Save current centroids
        std::vector<Snapshot> snap;
        for (auto& c : clusters) snap.push_back({c.cx, c.cy});
        history_.push_back(snap);
        while (static_cast<int>(history_.size()) > persist_window_)
            history_.pop_front();

        // Need enough history
        if (static_cast<int>(history_.size()) < persist_min_) return;

        float r2 = persist_radius_ * persist_radius_;

        for (int i = static_cast<int>(clusters.size()) - 1; i >= 0; --i)
        {
            int matches = 0;
            for (size_t f = 0; f + 1 < history_.size(); ++f)
            {
                for (auto& h : history_[f])
                {
                    float dx = snap[i].x - h.x;
                    float dy = snap[i].y - h.y;
                    if (dx*dx + dy*dy <= r2) { matches++; break; }
                }
            }
            if (matches < persist_min_)
            {
                clusters.erase(clusters.begin() + i);
                indices.erase(indices.begin() + i);
            }
        }
    }

    // ── Zone classification ──
    int zone(float angle) const
    {
        if (angle >= front_zone_start_ && angle <= front_zone_end_) return 1; // FRONT
        if (angle > front_zone_end_ && angle <= 290.0f)              return 2; // LEFT
        if (angle >= 70.0f && angle < front_zone_start_)             return 0; // RIGHT
        return -1;
    }

    void publish(const std::vector<CInfo>& clusters)
    {
        geometry_msgs::msg::Vector3 sum;
        sum.x = 999; sum.y = 999; sum.z = 999;

        std_msgs::msg::Float32MultiArray zm;
        zm.data.reserve(clusters.size() * 8);

        for (auto& c : clusters)
        {
            int z = zone(c.angle);
            if (z == 1 && c.dist < sum.x) sum.x = c.dist;
            if (z == 2 && c.dist < sum.y) sum.y = c.dist;
            if (z == 0 && c.dist < sum.z) sum.z = c.dist;

            zm.data.push_back(c.dist);
            zm.data.push_back(c.angle);
            zm.data.push_back(static_cast<float>(z));
            zm.data.push_back(static_cast<float>(c.npts));
            zm.data.push_back(c.mnx);
            zm.data.push_back(c.mny);
            zm.data.push_back(c.mxx);
            zm.data.push_back(c.mxy);
        }
        obstacle_summary_pub_->publish(sum);
        obstacle_zones_pub_->publish(zm);
    }

    // ── Visualization ──
    void initColors()
    {
        colors_.reserve(12);
        for (int i = 0; i < 12; ++i)
        {
            cv::Mat hsv(1,1,CV_8UC3, cv::Scalar((i*180/12)%180, 255, 255));
            cv::Mat bgr; cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
            auto v = bgr.at<cv::Vec3b>(0,0);
            colors_.push_back(cv::Scalar(v[0], v[1], v[2]));
        }
    }

    float ppm() const { return (IMG_C - 15.0f) / range_max_; }

    cv::Point2f w2i(float wx, float wy) const
    {
        float s = ppm();
        float ix = IMG_C + wx * s;
        float iy = IMG_C - wy * s;
        return {std::clamp(ix, 0.f, (float)(IMG_SZ-1)),
                std::clamp(iy, 0.f, (float)(IMG_SZ-1))};
    }

    void visualize(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                   const std::vector<pcl::PointIndices>& indices,
                   const std::vector<CInfo>& clusters,
                   std::chrono::steady_clock::time_point t0)
    {
        image_ = cv::Mat::zeros(IMG_SZ, IMG_SZ, CV_8UC3);
        float s = ppm();

        // Range rings
        float step = (range_max_ <= 0.5f) ? 0.1f : 0.2f;
        for (float r = step; r <= range_max_; r += step)
        {
            cv::circle(image_, {IMG_C, IMG_C}, (int)(r*s), {40,40,40}, 1);
            char buf[16];
            std::snprintf(buf, sizeof(buf), "%.1fm", r);
            cv::putText(image_, buf, {IMG_C + (int)(r*s) + 2, IMG_C - 2},
                        cv::FONT_HERSHEY_SIMPLEX, 0.28, {100,100,100}, 1);
        }

        // Robot
        cv::circle(image_, {IMG_C, IMG_C}, 5, {0,255,0}, -1);

        // FWD / 0 markers
        cv::arrowedLine(image_, {IMG_C, IMG_C}, {IMG_C-30, IMG_C}, {0,255,0}, 2, cv::LINE_AA, 0, 0.3);
        cv::putText(image_, "FWD", {IMG_C-55, IMG_C-4}, cv::FONT_HERSHEY_SIMPLEX, 0.35, {0,255,0}, 1);
        cv::arrowedLine(image_, {IMG_C, IMG_C}, {IMG_C+30, IMG_C}, {0,255,255}, 2, cv::LINE_AA, 0, 0.3);
        cv::putText(image_, "0", {IMG_C+33, IMG_C-4}, cv::FONT_HERSHEY_SIMPLEX, 0.35, {0,255,255}, 1);

        // Cluster points and info
        for (size_t ci = 0; ci < indices.size() && ci < clusters.size(); ++ci)
        {
            auto col = colors_[ci % colors_.size()];
            for (auto& i : indices[ci].indices)
            {
                auto p = w2i(cloud->points[i].x, cloud->points[i].y);
                cv::circle(image_, p, 2, col, -1);
            }
            auto cp = w2i(clusters[ci].cx, clusters[ci].cy);
            cv::circle(image_, cp, 4, col, 2);
            cv::circle(image_, cp, 2, {255,255,255}, -1);
            cv::line(image_, {IMG_C, IMG_C}, cp, {0,0,200}, 1);

            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "C%zu %.2fm %.0f%c",
                          ci, clusters[ci].dist, clusters[ci].angle, 0xB0);
            cv::putText(image_, lbl, {(int)cp.x+8, (int)cp.y-8},
                        cv::FONT_HERSHEY_SIMPLEX, 0.3, col, 1);
        }

        // Info text
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        double ifps = dt > 0 ? 1000.0 / dt : 0;
        fps_ = 0.9 * fps_ + 0.1 * ifps;

        char info[128];
        std::snprintf(info, sizeof(info), "PARKING DET | C=%zu | range=[%.2f,%.2f] | FPS=%d",
                      clusters.size(), range_min_, range_max_, (int)fps_);
        cv::putText(image_, info, {8, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {255,255,255}, 1);

        char info2[96];
        std::snprintf(info2, sizeof(info2), "persist=%d/%d r=%.2f | tol=%.2f min=%d",
                      persist_min_, persist_window_, persist_radius_,
                      cluster_tolerance_, min_cluster_size_);
        cv::putText(image_, info2, {8, IMG_SZ-8}, cv::FONT_HERSHEY_SIMPLEX, 0.3, {160,160,160}, 1);

        auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", image_).toImageMsg();
        msg->header.stamp = now();
        debug_image_pub_.publish(*msg);
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ObjectDetectionParking>();
    RCLCPP_INFO(node->get_logger(), "Parking detection node running...");
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
