#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/passthrough.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/common/centroid.h>
#include <pcl/common/common.h>
#include <pcl_conversions/pcl_conversions.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <chrono>

class ObjectDetectionPCL : public rclcpp::Node
{
private:
    // ROS2 components
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3>::SharedPtr obstacle_summary_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr obstacle_zones_pub_;
    image_transport::Publisher debug_image_pub_;

    // Parameters (configurable)
    float range_max_;
    float range_min_;
    float initial_angle_;
    float end_angle_;

    // Clustering parameters
    double cluster_tolerance_;
    int min_cluster_size_;
    int max_cluster_size_;

    // Filtering parameters
    bool use_voxel_filter_;
    float voxel_leaf_size_;
    bool use_outlier_filter_;
    int outlier_mean_k_;
    double outlier_stddev_;

    // Visualization
    cv::Mat image_;
    const int img_size_ = 600;
    const int img_center_ = 300;
    int sector_size_deg_;

    // Zone boundaries
    double front_zone_start_;
    double front_zone_end_;

    // Web view
    bool enable_web_view_;
    bool headless_;

    // Performance monitoring
    bool show_fps_;
    std::chrono::steady_clock::time_point last_time_;
    double fps_;

    // Color palette for clusters (stable colors)
    std::vector<cv::Scalar> color_palette_;

    // Dynamic parameter callback handle
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

public:
    ObjectDetectionPCL() : Node("object_detection_pcl")
    {
        // Declare and get parameters
        this->declare_parameter("range_max", 2.0);
        this->declare_parameter("range_min", 0.1);
        this->declare_parameter("initial_angle", 70.0);
        this->declare_parameter("end_angle", 290.0);

        this->declare_parameter("cluster_tolerance", 0.1);
        this->declare_parameter("min_cluster_size", 10);
        this->declare_parameter("max_cluster_size", 10000);

        this->declare_parameter("use_voxel_filter", false);
        this->declare_parameter("voxel_leaf_size", 0.02);
        this->declare_parameter("use_outlier_filter", true);
        this->declare_parameter("outlier_mean_k", 10);
        this->declare_parameter("outlier_stddev", 0.5);

        this->declare_parameter("show_fps", true);
        this->declare_parameter("sector_size_deg", 10);
        this->declare_parameter("enable_web_view", true);
        this->declare_parameter("headless", true);

        this->declare_parameter("front_zone_start", 160.0);
        this->declare_parameter("front_zone_end", 200.0);

        loadParameters();

        // Initialize subscribers and publishers
        scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan", 10, std::bind(&ObjectDetectionPCL::laserCallback, this, std::placeholders::_1));

        cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/detected_objects_cloud", 10);
        obstacle_summary_pub_ = this->create_publisher<geometry_msgs::msg::Vector3>("/obstacle_summary", 10);
        obstacle_zones_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>("/obstacle_zones", 10);

        if (enable_web_view_)
        {
            debug_image_pub_ = image_transport::create_publisher(this, "/object_detection/debug_image");
            RCLCPP_INFO(this->get_logger(), "Web view ENABLED — publishing to /object_detection/debug_image");
        }

        // Initialize color palette
        initializeColorPalette();

        // Initialize FPS tracking
        last_time_ = std::chrono::steady_clock::now();
        fps_ = 0.0;

        // Register dynamic parameter callback
        param_cb_handle_ = this->add_on_set_parameters_callback(
            std::bind(&ObjectDetectionPCL::onParameterChange, this, std::placeholders::_1));

        RCLCPP_INFO(this->get_logger(), "Object Detection PCL Node Initialized");
        RCLCPP_INFO(this->get_logger(), "Range: [%.2f, %.2f] m", range_min_, range_max_);
        RCLCPP_INFO(this->get_logger(), "Cluster tolerance: %.3f m", cluster_tolerance_);
        RCLCPP_INFO(this->get_logger(), "Sector size: %d degrees", sector_size_deg_);
    }

    ~ObjectDetectionPCL() {}

private:
    void loadParameters()
    {
        range_max_ = this->get_parameter("range_max").as_double();
        range_min_ = this->get_parameter("range_min").as_double();
        initial_angle_ = this->get_parameter("initial_angle").as_double();
        end_angle_ = this->get_parameter("end_angle").as_double();

        cluster_tolerance_ = this->get_parameter("cluster_tolerance").as_double();
        min_cluster_size_ = this->get_parameter("min_cluster_size").as_int();
        max_cluster_size_ = this->get_parameter("max_cluster_size").as_int();

        use_voxel_filter_ = this->get_parameter("use_voxel_filter").as_bool();
        voxel_leaf_size_ = this->get_parameter("voxel_leaf_size").as_double();
        use_outlier_filter_ = this->get_parameter("use_outlier_filter").as_bool();
        outlier_mean_k_ = this->get_parameter("outlier_mean_k").as_int();
        outlier_stddev_ = this->get_parameter("outlier_stddev").as_double();

        show_fps_ = this->get_parameter("show_fps").as_bool();
        sector_size_deg_ = this->get_parameter("sector_size_deg").as_int();
        enable_web_view_ = this->get_parameter("enable_web_view").as_bool();
        headless_ = this->get_parameter("headless").as_bool();

        front_zone_start_ = this->get_parameter("front_zone_start").as_double();
        front_zone_end_ = this->get_parameter("front_zone_end").as_double();
    }

    rcl_interfaces::msg::SetParametersResult onParameterChange(
        const std::vector<rclcpp::Parameter>& params)
    {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;

        for (const auto& p : params)
        {
            const std::string& name = p.get_name();
            if (name == "range_max") range_max_ = p.as_double();
            else if (name == "range_min") range_min_ = p.as_double();
            else if (name == "initial_angle") initial_angle_ = p.as_double();
            else if (name == "end_angle") end_angle_ = p.as_double();
            else if (name == "cluster_tolerance") cluster_tolerance_ = p.as_double();
            else if (name == "min_cluster_size") min_cluster_size_ = p.as_int();
            else if (name == "max_cluster_size") max_cluster_size_ = p.as_int();
            else if (name == "use_voxel_filter") use_voxel_filter_ = p.as_bool();
            else if (name == "voxel_leaf_size") voxel_leaf_size_ = p.as_double();
            else if (name == "use_outlier_filter") use_outlier_filter_ = p.as_bool();
            else if (name == "outlier_mean_k") outlier_mean_k_ = p.as_int();
            else if (name == "outlier_stddev") outlier_stddev_ = p.as_double();
            else if (name == "show_fps") show_fps_ = p.as_bool();
            else if (name == "sector_size_deg") sector_size_deg_ = p.as_int();
            else if (name == "front_zone_start") front_zone_start_ = p.as_double();
            else if (name == "front_zone_end") front_zone_end_ = p.as_double();

            RCLCPP_INFO(this->get_logger(), "Parameter updated: %s", name.c_str());
        }
        return result;
    }

    void initializeColorPalette()
    {
        color_palette_.reserve(20);
        for (int i = 0; i < 20; ++i)
        {
            int hue = (i * 180 / 20) % 180;
            cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 255, 255));
            cv::Mat bgr;
            cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
            color_palette_.push_back(cv::Scalar(bgr.at<cv::Vec3b>(0, 0)[0],
                                                bgr.at<cv::Vec3b>(0, 0)[1],
                                                bgr.at<cv::Vec3b>(0, 0)[2]));
        }
    }

    void laserCallback(const sensor_msgs::msg::LaserScan::SharedPtr scan)
    {
        auto start_time = std::chrono::steady_clock::now();

        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = laserScanToPointCloud(scan);

        if (cloud->points.empty())
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "No points in range");
            return;
        }

        pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud = applyFilters(cloud);

        std::vector<pcl::PointIndices> cluster_indices;
        performClustering(filtered_cloud, cluster_indices);

        std::vector<ClusterInfo> clusters;
        extractClusterInfo(filtered_cloud, cluster_indices, clusters);

        visualizeClusters(filtered_cloud, cluster_indices, clusters);

        publishClusterInfo(clusters);

        if (show_fps_)
        {
            updateFPS(start_time);
        }
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr laserScanToPointCloud(
        const sensor_msgs::msg::LaserScan::SharedPtr& scan)
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());

        size_t estimated_points = scan->ranges.size() / 2;
        cloud->points.reserve(estimated_points);

        float angle = scan->angle_min;

        for (size_t i = 0; i < scan->ranges.size(); ++i, angle += scan->angle_increment)
        {
            float range = scan->ranges[i];

            if (range < range_min_ || range > range_max_ || std::isnan(range) || std::isinf(range))
            {
                continue;
            }

            float angle_deg = angle * 180.0 / M_PI;
            if (angle_deg < 0) angle_deg += 360.0;

            bool in_roi = false;
            if (initial_angle_ >= end_angle_)
            {
                in_roi = (angle_deg >= initial_angle_ || angle_deg <= end_angle_);
            }
            else
            {
                in_roi = (angle_deg >= initial_angle_ && angle_deg <= end_angle_);
            }

            if (!in_roi) continue;

            pcl::PointXYZ point;
            point.x = range * std::cos(angle);
            point.y = range * std::sin(angle);
            point.z = 0.0;

            cloud->points.push_back(point);
        }

        cloud->width = cloud->points.size();
        cloud->height = 1;
        cloud->is_dense = false;

        return cloud;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr applyFilters(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud)
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud = cloud;

        if (use_voxel_filter_ && cloud->points.size() > 1000)
        {
            pcl::PointCloud<pcl::PointXYZ>::Ptr voxel_filtered(new pcl::PointCloud<pcl::PointXYZ>());
            pcl::VoxelGrid<pcl::PointXYZ> voxel_filter;
            voxel_filter.setInputCloud(filtered_cloud);
            voxel_filter.setLeafSize(voxel_leaf_size_, voxel_leaf_size_, voxel_leaf_size_);
            voxel_filter.filter(*voxel_filtered);
            filtered_cloud = voxel_filtered;
        }

        if (use_outlier_filter_ && filtered_cloud->points.size() > static_cast<size_t>(outlier_mean_k_))
        {
            pcl::PointCloud<pcl::PointXYZ>::Ptr outlier_filtered(new pcl::PointCloud<pcl::PointXYZ>());
            pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
            sor.setInputCloud(filtered_cloud);
            sor.setMeanK(outlier_mean_k_);
            sor.setStddevMulThresh(outlier_stddev_);
            sor.filter(*outlier_filtered);
            filtered_cloud = outlier_filtered;
        }

        return filtered_cloud;
    }

    void performClustering(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        std::vector<pcl::PointIndices>& cluster_indices)
    {
        if (cloud->points.size() < static_cast<size_t>(min_cluster_size_))
        {
            return;
        }

        pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
        tree->setInputCloud(cloud);

        pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
        ec.setClusterTolerance(cluster_tolerance_);
        ec.setMinClusterSize(min_cluster_size_);
        ec.setMaxClusterSize(max_cluster_size_);
        ec.setSearchMethod(tree);
        ec.setInputCloud(cloud);
        ec.extract(cluster_indices);
    }

    struct ClusterInfo
    {
        pcl::PointXYZ centroid;
        pcl::PointXYZ min_point;
        pcl::PointXYZ max_point;
        size_t num_points;
        float distance_to_robot;
        float angle_to_robot;
    };

    void extractClusterInfo(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        const std::vector<pcl::PointIndices>& cluster_indices,
        std::vector<ClusterInfo>& clusters)
    {
        clusters.clear();
        clusters.reserve(cluster_indices.size());

        for (const auto& indices : cluster_indices)
        {
            ClusterInfo info;

            pcl::PointCloud<pcl::PointXYZ>::Ptr cluster_cloud(new pcl::PointCloud<pcl::PointXYZ>());
            cluster_cloud->points.reserve(indices.indices.size());

            for (const auto& idx : indices.indices)
            {
                cluster_cloud->points.push_back(cloud->points[idx]);
            }

            Eigen::Vector4f centroid;
            pcl::compute3DCentroid(*cluster_cloud, centroid);
            info.centroid.x = centroid[0];
            info.centroid.y = centroid[1];
            info.centroid.z = centroid[2];

            pcl::getMinMax3D(*cluster_cloud, info.min_point, info.max_point);

            info.num_points = indices.indices.size();

            info.distance_to_robot = std::sqrt(info.centroid.x * info.centroid.x +
                                              info.centroid.y * info.centroid.y);
            info.angle_to_robot = std::atan2(info.centroid.y, info.centroid.x) * 180.0 / M_PI;
            if (info.angle_to_robot < 0) info.angle_to_robot += 360.0;

            clusters.push_back(info);
        }
    }

    // Dynamic scale: fills image regardless of range_max
    float getPixelsPerMeter() const
    {
        // Leave 20px margin for labels
        return (img_center_ - 20.0f) / range_max_;
    }

    // Choose nice ring interval based on range
    float getRingInterval() const
    {
        if (range_max_ <= 1.0f) return 0.2f;
        if (range_max_ <= 3.0f) return 0.5f;
        if (range_max_ <= 8.0f) return 1.0f;
        if (range_max_ <= 20.0f) return 2.0f;
        return 5.0f;
    }

    void drawSectorGrid()
    {
        if (sector_size_deg_ <= 0 || sector_size_deg_ > 360) return;

        float ppm = getPixelsPerMeter();
        int num_sectors = 360 / sector_size_deg_;
        float sector_rad = sector_size_deg_ * M_PI / 180.0;

        // Draw range circles at adaptive intervals
        float ring_step = getRingInterval();
        for (float r = ring_step; r <= range_max_; r += ring_step)
        {
            int radius_px = static_cast<int>(r * ppm);
            cv::circle(image_, cv::Point(img_center_, img_center_), radius_px,
                       cv::Scalar(40, 40, 40), 1);
            char dist_buf[16];
            if (ring_step < 1.0f)
                std::snprintf(dist_buf, sizeof(dist_buf), "%.1fm", r);
            else
                std::snprintf(dist_buf, sizeof(dist_buf), "%dm", static_cast<int>(r));
            cv::putText(image_, dist_buf,
                       cv::Point(img_center_ + radius_px + 3, img_center_ - 3),
                       cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(120, 120, 120), 1);
        }

        // Draw sector lines (standard math: 0°=right, 90°=up, CCW)
        float line_len = range_max_ * ppm;
        for (int s = 0; s < num_sectors; ++s)
        {
            float angle_rad = s * sector_rad;
            float angle_deg = s * sector_size_deg_;

            float dx = std::cos(angle_rad);
            float dy = std::sin(angle_rad);
            int end_x = img_center_ + static_cast<int>(dx * line_len);
            int end_y = img_center_ - static_cast<int>(dy * line_len);

            cv::Scalar line_color = (s == 0) ? cv::Scalar(0, 200, 200) : cv::Scalar(50, 50, 50);
            int line_thick = (s == 0) ? 2 : 1;

            cv::line(image_, cv::Point(img_center_, img_center_),
                     cv::Point(end_x, end_y), line_color, line_thick);

            // Label every sector at the edge
            int label_x = img_center_ + static_cast<int>(dx * (line_len + 15));
            int label_y = img_center_ - static_cast<int>(dy * (line_len + 15));
            label_x = std::max(5, std::min(img_size_ - 30, label_x));
            label_y = std::max(12, std::min(img_size_ - 5, label_y));

            std::string deg_label = std::to_string(static_cast<int>(angle_deg));
            cv::Scalar label_color = (s == 0) ? cv::Scalar(0, 255, 255) : cv::Scalar(100, 100, 100);
            cv::putText(image_, deg_label + "\xC2\xB0",
                       cv::Point(label_x, label_y),
                       cv::FONT_HERSHEY_SIMPLEX, 0.3, label_color, 1);
        }

        // Mark 0° arrow (right)
        cv::arrowedLine(image_, cv::Point(img_center_, img_center_),
                        cv::Point(img_center_ + 35, img_center_),
                        cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.3);
        cv::putText(image_, "0",
                   cv::Point(img_center_ + 38, img_center_ - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 255), 1);

        // Mark 180° as FWD (left)
        cv::arrowedLine(image_, cv::Point(img_center_, img_center_),
                        cv::Point(img_center_ - 35, img_center_),
                        cv::Scalar(0, 255, 0), 2, cv::LINE_AA, 0, 0.3);
        cv::putText(image_, "FWD",
                   cv::Point(img_center_ - 60, img_center_ - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
    }

    void visualizeClusters(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        const std::vector<pcl::PointIndices>& cluster_indices,
        const std::vector<ClusterInfo>& clusters)
    {
        // Create fresh image
        image_ = cv::Mat::zeros(img_size_, img_size_, CV_8UC3);

        // Draw sector grid (angular divisions + range rings)
        drawSectorGrid();

        // Draw robot position
        cv::circle(image_, cv::Point(img_center_, img_center_), 6, cv::Scalar(0, 255, 0), -1);
        cv::circle(image_, cv::Point(img_center_, img_center_), 8, cv::Scalar(0, 200, 0), 1);

        // Draw clustered points
        for (size_t i = 0; i < cluster_indices.size(); ++i)
        {
            cv::Scalar color = color_palette_[i % color_palette_.size()];

            for (const auto& idx : cluster_indices[i].indices)
            {
                cv::Point2f img_point = worldToImage(cloud->points[idx]);
                cv::circle(image_, img_point, 2, color, -1);
            }

            // Draw centroid
            cv::Point2f centroid_img = worldToImage(clusters[i].centroid);
            cv::circle(image_, centroid_img, 5, color, 2);
            cv::circle(image_, centroid_img, 3, cv::Scalar(255, 255, 255), -1);

            // Draw line from robot to centroid
            cv::line(image_, cv::Point(img_center_, img_center_), centroid_img,
                     cv::Scalar(0, 0, 255), 1);

            // Draw bounding box
            cv::Point2f min_img = worldToImage(clusters[i].min_point);
            cv::Point2f max_img = worldToImage(clusters[i].max_point);
            cv::rectangle(image_, min_img, max_img, color, 1);

            // Cluster label with distance and angle
            char label_buf[64];
            std::snprintf(label_buf, sizeof(label_buf), "C%zu %.1fm %.0f\xC2\xB0",
                         i, clusters[i].distance_to_robot, clusters[i].angle_to_robot);
            cv::putText(image_, label_buf,
                       cv::Point(static_cast<int>(centroid_img.x) + 10,
                                 static_cast<int>(centroid_img.y) - 10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.35, color, 1);
        }

        // Info bar at top
        std::string info_text = "Clusters: " + std::to_string(cluster_indices.size()) +
                               " | Points: " + std::to_string(cloud->points.size()) +
                               " | Sector: " + std::to_string(sector_size_deg_) + " deg";
        cv::putText(image_, info_text, cv::Point(10, 25),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

        if (show_fps_)
        {
            std::string fps_text = "FPS: " + std::to_string(static_cast<int>(fps_));
            cv::putText(image_, fps_text, cv::Point(10, 45),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }

        // Param info at bottom
        char param_buf[128];
        std::snprintf(param_buf, sizeof(param_buf),
                     "tol=%.2f min=%d max=%d range=[%.1f,%.1f]",
                     cluster_tolerance_, min_cluster_size_, max_cluster_size_,
                     range_min_, range_max_);
        cv::putText(image_, param_buf, cv::Point(10, img_size_ - 10),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);

        // Publish debug image for web streaming
        if (enable_web_view_)
        {
            auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", image_).toImageMsg();
            msg->header.stamp = this->now();
            debug_image_pub_.publish(*msg);
        }

        // Show in window only if not headless
        if (!headless_)
        {
            cv::imshow("OBJECT DETECTION PCL", image_);
            cv::waitKey(1);
        }
    }

    cv::Point2f worldToImage(const pcl::PointXYZ& point)
    {
        float ppm = getPixelsPerMeter();
        // Standard math convention: +x = right (0°), +y = up (90°)
        float img_x = img_center_ + (point.x * ppm);
        float img_y = img_center_ - (point.y * ppm);

        img_x = std::max(0.0f, std::min(static_cast<float>(img_size_ - 1), img_x));
        img_y = std::max(0.0f, std::min(static_cast<float>(img_size_ - 1), img_y));

        return cv::Point2f(img_x, img_y);
    }

    // Zone classification: 0=RIGHT, 1=FRONT, 2=LEFT, -1=outside
    int classifyZone(float angle_deg) const
    {
        if (angle_deg >= front_zone_start_ && angle_deg <= front_zone_end_) return 1; // FRONT
        if (angle_deg >= front_zone_end_ && angle_deg <= 290.0f) return 2; // LEFT
        if (angle_deg >= 70.0f && angle_deg < front_zone_start_) return 0; // RIGHT
        return -1;
    }

    void publishClusterInfo(const std::vector<ClusterInfo>& clusters)
    {
        // --- /obstacle_summary: min distance per zone ---
        geometry_msgs::msg::Vector3 summary;
        summary.x = 999.0; // FRONT min dist
        summary.y = 999.0; // LEFT min dist
        summary.z = 999.0; // RIGHT min dist

        // --- /obstacle_zones: full cluster data ---
        std_msgs::msg::Float32MultiArray zones_msg;
        // 8 floats per cluster: dist, angle, zone, npts, bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y
        zones_msg.data.reserve(clusters.size() * 8);

        for (size_t i = 0; i < clusters.size(); ++i)
        {
            const auto& c = clusters[i];
            int zone = classifyZone(c.angle_to_robot);

            // Update summary min distances
            if (zone == 1 && c.distance_to_robot < summary.x) summary.x = c.distance_to_robot;
            if (zone == 2 && c.distance_to_robot < summary.y) summary.y = c.distance_to_robot;
            if (zone == 0 && c.distance_to_robot < summary.z) summary.z = c.distance_to_robot;

            // Pack cluster data
            zones_msg.data.push_back(c.distance_to_robot);
            zones_msg.data.push_back(c.angle_to_robot);
            zones_msg.data.push_back(static_cast<float>(zone));
            zones_msg.data.push_back(static_cast<float>(c.num_points));
            zones_msg.data.push_back(c.min_point.x);
            zones_msg.data.push_back(c.min_point.y);
            zones_msg.data.push_back(c.max_point.x);
            zones_msg.data.push_back(c.max_point.y);
        }

        obstacle_summary_pub_->publish(summary);
        obstacle_zones_pub_->publish(zones_msg);

        // Throttled log
        static int log_cnt = 0;
        if (++log_cnt % 20 == 0)
        {
            RCLCPP_INFO(this->get_logger(),
                       "Clusters=%zu F=%.2fm L=%.2fm R=%.2fm",
                       clusters.size(), summary.x, summary.y, summary.z);
        }
    }

    void updateFPS(const std::chrono::steady_clock::time_point& start_time)
    {
        auto end_time = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

        double instant_fps = (duration.count() > 0) ? 1000.0 / duration.count() : 0.0;
        fps_ = 0.9 * fps_ + 0.1 * instant_fps;
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ObjectDetectionPCL>();
    RCLCPP_INFO(node->get_logger(), "Object Detection PCL node running...");
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
