// ============================================================
// traffic_detector.cpp — Stop sign (YOLO) only
//
// YOLOv8n pre-trained COCO, class 11 = stop sign
// TensorRT FP16, own CUDA stream, ~3ms at 320x320
//
// Crosswalk detection lives in image_subscriber_dl.cpp on the bird-eye
// 128x128 — far more reliable (no perspective, frequency analysis
// distinguishes cebra from solid white lines).
//
// Subscribes:
//   /ascamera_hp60c/camera_publisher/rgb0/image
//
// Publishes:
//   /traffic/stop_sign      (Bool)    — confirmed stop sign nearby
//   /traffic/event          (UInt8)   — 1=stop, 0=none
//   /traffic/stop_distance  (Float32) — meters to stop sign (-1 = none)
//   /traffic/debug_image    (Image)   — annotated visualization
//
// Distance estimation: pinhole flat-floor projection of bbox bottom y.
// ============================================================

#include <chrono>
#include <vector>
#include <deque>
#include <cmath>
#include <algorithm>

#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/float32.hpp>
#if __has_include(<cv_bridge/cv_bridge.hpp>)
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <image_transport/image_transport.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>

#include "yolo_engine.hpp"

using std::placeholders::_1;

constexpr int PROC_W = 320;
constexpr int PROC_H = 240;

class TrafficDetector : public rclcpp::Node {
public:
    TrafficDetector() : Node("traffic_detector") {
        // --- General ---
        declare_parameter("processing_enabled", false);
        declare_parameter("enable_debug", true);
        declare_parameter("process_every_n", 3);
        declare_parameter("confirm_frames", 3);
        declare_parameter("confirm_window", 5);

        // --- YOLO stop sign ---
        declare_parameter<std::string>("yolo_engine_path", "");
        declare_parameter("yolo_conf_thresh", 0.15);
        declare_parameter("yolo_nms_thresh", 0.45);
        declare_parameter("sign_min_area_pct", 0.30);  // calibrated 2026-04-08

        // --- Distance estimation (camera geometry, flat-floor projection) ---
        // Used to estimate distance to the stop sign so MasterSignals
        // can stop within 30cm (reglamento P1). Calibrate per camera mount.
        declare_parameter("camera_height_m", 0.12);   // robot mount height
        declare_parameter("camera_pitch_deg", 10.0);  // downward tilt
        declare_parameter("camera_fov_v_deg", 50.0);  // vertical FOV

        load_params();

        // --- Load YOLO engine (optional — gracefully disabled if missing) ---
        if (!yolo_engine_path_.empty()) {
            if (yolo_engine_.load(yolo_engine_path_)) {
                yolo_loaded_ = true;
                RCLCPP_INFO(get_logger(), "YOLO loaded: %s (%dx%d)",
                    yolo_engine_path_.c_str(), yolo_engine_.input_w(), yolo_engine_.input_h());
            } else {
                RCLCPP_ERROR(get_logger(), "YOLO failed to load: %s — stop sign detection DISABLED",
                    yolo_engine_path_.c_str());
            }
        } else {
            RCLCPP_WARN(get_logger(), "No yolo_engine_path — stop sign detection DISABLED");
        }

        // --- Subscriber ---
        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        auto qos = rclcpp::QoS(rclcpp::QoSInitialization(qos_profile.history, 1), qos_profile);

        cam_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/ascamera_hp60c/camera_publisher/rgb0/image", qos,
            std::bind(&TrafficDetector::image_cb, this, _1));

        // --- Publishers ---
        stop_sign_pub_ = create_publisher<std_msgs::msg::Bool>("/traffic/stop_sign", 10);
        event_pub_ = create_publisher<std_msgs::msg::UInt8>("/traffic/event", 10);
        debug_pub_ = image_transport::create_publisher(this, "/traffic/debug_image");
        // Distance in meters; -1.0 = no detection this frame
        stop_distance_pub_ = create_publisher<std_msgs::msg::Float32>("/traffic/stop_distance", 10);

        param_cb_ = add_on_set_parameters_callback(
            std::bind(&TrafficDetector::on_param_change, this, _1));

        RCLCPP_INFO(get_logger(),
            "TrafficDetector ready: YOLO=%s (stop sign only — crosswalk in line_detection)",
            yolo_loaded_ ? "ON" : "OFF");
    }

private:
    // ============================================================
    // Image callback
    // ============================================================
    void image_cb(const sensor_msgs::msg::Image::SharedPtr msg) {
        if (!processing_enabled_) return;
        if (++frame_count_ % process_every_n_ != 0) return;

        cv::Mat frame;
        try {
            frame = cv_bridge::toCvShare(msg, "bgr8")->image;
        } catch (const std::exception& e) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "cv_bridge: %s", e.what());
            return;
        }

        cv::resize(frame, proc_frame_, cv::Size(PROC_W, PROC_H));

        // --- YOLO: stop sign ---
        bool sign_raw = false;
        last_detections_.clear();
        if (yolo_loaded_) {
            last_detections_ = yolo_engine_.detect(
                proc_frame_, yolo_conf_thresh_, yolo_nms_thresh_, COCO_STOP_SIGN);

            // Filter by minimum bbox size (reject distant/tiny detections)
            float frame_area = PROC_W * PROC_H;
            float min_area = frame_area * sign_min_area_pct_ / 100.0f;
            for (const auto& det : last_detections_) {
                float det_area = (det.x2 - det.x1) * (det.y2 - det.y1);
                if (det_area >= min_area) {
                    sign_raw = true;
                    break;
                }
            }

            // Periodic log every ~3 seconds
            if (frame_count_ % (process_every_n_ * 15) == 0) {
                if (last_detections_.empty()) {
                    RCLCPP_INFO(get_logger(), "[YOLO] frame %d: no detections (conf>%.2f)",
                        frame_count_, yolo_conf_thresh_);
                } else {
                    for (const auto& d : last_detections_) {
                        float a = (d.x2-d.x1)*(d.y2-d.y1);
                        RCLCPP_WARN(get_logger(),
                            "[YOLO] frame %d: STOP conf=%.2f area=%.0f (min=%.0f) %s",
                            frame_count_, d.confidence, a, min_area,
                            a >= min_area ? "PASS" : "REJECT-small");
                    }
                }
            }
        }

        // --- Confirmation buffer (stop sign only) ---
        sign_history_.push_back(sign_raw);
        if ((int)sign_history_.size() > confirm_window_) sign_history_.pop_front();
        int sign_count = std::count(sign_history_.begin(), sign_history_.end(), true);
        bool stop_confirmed = sign_count >= confirm_frames_;

        // --- Distance estimation (geometric, flat-floor projection) ---
        // Bottom-of-bbox y → distance assuming base ~at floor. Small offset
        // (sign on a pole) is absorbed by tuning stop_distance_target downstream.
        float stop_dist = -1.0f;
        if (yolo_loaded_) {
            const float frame_area = static_cast<float>(PROC_W * PROC_H);
            const float min_area = frame_area * sign_min_area_pct_ / 100.0f;
            for (const auto& det : last_detections_) {
                float det_area = (det.x2 - det.x1) * (det.y2 - det.y1);
                if (det_area < min_area) continue;
                float d = static_cast<float>(pixel_y_to_distance_m(static_cast<int>(det.y2)));
                if (stop_dist < 0.0f || d < stop_dist) stop_dist = d;
            }
        }

        // --- Publish ---
        std_msgs::msg::Bool stop_msg;
        stop_msg.data = stop_confirmed;
        stop_sign_pub_->publish(stop_msg);

        std_msgs::msg::UInt8 event_msg;
        event_msg.data = stop_confirmed ? 1 : 0;
        event_pub_->publish(event_msg);

        std_msgs::msg::Float32 stop_dist_msg;
        stop_dist_msg.data = stop_dist;
        stop_distance_pub_->publish(stop_dist_msg);

        // --- Debug ---
        if (enable_debug_) {
            publish_debug(proc_frame_, sign_raw, stop_confirmed, stop_dist);
        }
    }

    // ============================================================
    // Pixel y → distance on a flat floor (pinhole model)
    //
    // Given a pixel row y in a frame of height img_h, returns the
    // distance from the camera to the floor point that projects to
    // that row, assuming:
    //   - flat floor in front of robot
    //   - camera fixed at height camera_height_m_
    //   - pitched downward by camera_pitch_deg_
    //   - vertical FOV = camera_fov_v_deg_
    //
    //   angle_below_horizon = pitch + (y - H/2) * fov_v / H
    //   distance            = camera_height / tan(angle_below_horizon)
    //
    // Returns 1000.0 if the pixel is at/above the horizon (no intersection).
    // Used for both crosswalk (lowest stripe row) and stop sign (bbox y2).
    // For non-floor objects (sign on a small pole) the small height offset
    // is absorbed by tuning the *_distance_target params downstream.
    // ============================================================
    double pixel_y_to_distance_m(int pixel_y, int img_h = PROC_H) const {
        constexpr double DEG2RAD = M_PI / 180.0;
        const double pitch_rad = camera_pitch_deg_ * DEG2RAD;
        const double fov_rad = camera_fov_v_deg_ * DEG2RAD;
        const double angle_per_px = fov_rad / static_cast<double>(img_h);
        const double angle_below_center = (pixel_y - img_h / 2.0) * angle_per_px;
        const double total_angle = pitch_rad + angle_below_center;
        if (total_angle <= 0.005) return 1000.0;  // ~at/above horizon
        return camera_height_m_ / std::tan(total_angle);
    }

    // ============================================================
    // Debug image
    // ============================================================
    void publish_debug(const cv::Mat& frame, bool sign_raw,
                       bool sign_conf, float stop_dist) {
        cv::Mat vis = frame.clone();

        // Min-area threshold for "valid" stop sign detections
        const float frame_area = static_cast<float>(PROC_W * PROC_H);
        const float min_area = frame_area * sign_min_area_pct_ / 100.0f;
        const int min_side = (int)std::sqrt(min_area);  // for reference square

        // Draw YOLO detections — color by accept/reject status
        for (const auto& det : last_detections_) {
            float det_area = (det.x2 - det.x1) * (det.y2 - det.y1);
            bool accepted = (det_area >= min_area);
            // GREEN if accepted, RED if rejected (too small / too far)
            cv::Scalar color = accepted ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
            cv::rectangle(vis,
                cv::Point((int)det.x1, (int)det.y1),
                cv::Point((int)det.x2, (int)det.y2),
                color, 2);
            char label[64];
            snprintf(label, sizeof(label), "%s %.0f%%",
                accepted ? "STOP" : "REJ", det.confidence * 100);
            cv::putText(vis, label, cv::Point((int)det.x1, (int)det.y1 - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
        }

        // Min-area reference: small CYAN square in bottom-right corner showing
        // the minimum bbox size that would be accepted (= zona de interes).
        // Anything smaller than this is rejected as "too far / too small".
        if (min_side > 4 && min_side < PROC_H - 30) {
            int rx = PROC_W - min_side - 6;
            int ry = PROC_H - min_side - 18;
            cv::rectangle(vis, cv::Point(rx, ry),
                          cv::Point(rx + min_side, ry + min_side),
                          cv::Scalar(255, 255, 0), 1);
            char mlabel[24];
            snprintf(mlabel, sizeof(mlabel), "min %.1f%%", sign_min_area_pct_);
            cv::putText(vis, mlabel, cv::Point(rx, ry - 2),
                cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(255, 255, 0), 1);
        }

        // Status (stop sign only — crosswalk lives in line_detection)
        const char* status = "scanning...";
        cv::Scalar color(200, 200, 200);
        int thick = 1;
        if (sign_conf) { status = ">>> STOP SIGN <<<"; color = {0,0,255}; thick = 2; }
        else if (sign_raw) { status = "stop? (confirming)"; color = {0,140,255}; }
        cv::putText(vis, status, cv::Point(PROC_W / 2 - 80, 15),
            cv::FONT_HERSHEY_SIMPLEX, 0.45, color, thick);

        // YOLO status
        cv::putText(vis, yolo_loaded_ ? "YOLO:ON" : "YOLO:OFF",
            cv::Point(PROC_W - 65, 15), cv::FONT_HERSHEY_SIMPLEX, 0.3,
            yolo_loaded_ ? cv::Scalar(0,255,0) : cv::Scalar(0,0,255), 1);

        // Stop sign distance overlay
        if (stop_dist > 0.0f) {
            char dlabel[32];
            snprintf(dlabel, sizeof(dlabel), "S: %.2fm", stop_dist);
            cv::putText(vis, dlabel, cv::Point(PROC_W - 75, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 255), 1);
        }

        auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", vis).toImageMsg();
        debug_pub_.publish(*msg);
    }

    // ============================================================
    // Parameters
    // ============================================================
    void load_params() {
        processing_enabled_ = get_parameter("processing_enabled").as_bool();
        enable_debug_ = get_parameter("enable_debug").as_bool();
        process_every_n_ = get_parameter("process_every_n").as_int();
        confirm_frames_ = get_parameter("confirm_frames").as_int();
        confirm_window_ = get_parameter("confirm_window").as_int();

        yolo_engine_path_ = get_parameter("yolo_engine_path").as_string();
        yolo_conf_thresh_ = get_parameter("yolo_conf_thresh").as_double();
        yolo_nms_thresh_ = get_parameter("yolo_nms_thresh").as_double();
        sign_min_area_pct_ = get_parameter("sign_min_area_pct").as_double();

        camera_height_m_ = get_parameter("camera_height_m").as_double();
        camera_pitch_deg_ = get_parameter("camera_pitch_deg").as_double();
        camera_fov_v_deg_ = get_parameter("camera_fov_v_deg").as_double();
    }

    rcl_interfaces::msg::SetParametersResult on_param_change(
            const std::vector<rclcpp::Parameter>& params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        for (const auto& p : params) {
            const auto& n = p.get_name();
            if (n == "processing_enabled") {
                processing_enabled_ = p.as_bool();
                RCLCPP_INFO(get_logger(), "Processing %s", processing_enabled_ ? "ENABLED" : "DISABLED");
                if (!processing_enabled_) { sign_history_.clear(); }
            }
            else if (n == "enable_debug") enable_debug_ = p.as_bool();
            else if (n == "process_every_n") process_every_n_ = p.as_int();
            else if (n == "confirm_frames") confirm_frames_ = p.as_int();
            else if (n == "confirm_window") confirm_window_ = p.as_int();
            else if (n == "yolo_conf_thresh") yolo_conf_thresh_ = p.as_double();
            else if (n == "yolo_nms_thresh") yolo_nms_thresh_ = p.as_double();
            else if (n == "sign_min_area_pct") sign_min_area_pct_ = p.as_double();
            else if (n == "camera_height_m") camera_height_m_ = p.as_double();
            else if (n == "camera_pitch_deg") camera_pitch_deg_ = p.as_double();
            else if (n == "camera_fov_v_deg") camera_fov_v_deg_ = p.as_double();
            RCLCPP_INFO(get_logger(), "Param '%s' updated", n.c_str());
        }
        return result;
    }

    // --- ROS ---
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr cam_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr stop_sign_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr event_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr stop_distance_pub_;
    image_transport::Publisher debug_pub_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_;

    // --- YOLO ---
    YoloEngine yolo_engine_;
    bool yolo_loaded_ = false;
    std::string yolo_engine_path_;
    float yolo_conf_thresh_ = 0.45f;
    float yolo_nms_thresh_ = 0.45f;
    float sign_min_area_pct_ = 0.3f;
    std::vector<YoloDetection> last_detections_;

    // --- General params ---
    bool processing_enabled_ = false;
    bool enable_debug_ = true;
    int process_every_n_ = 3;
    int confirm_frames_ = 3;
    int confirm_window_ = 5;

    // --- Camera geometry (for distance estimation) ---
    double camera_height_m_ = 0.12;
    double camera_pitch_deg_ = 10.0;
    double camera_fov_v_deg_ = 50.0;

    // --- State ---
    int frame_count_ = 0;
    std::deque<bool> sign_history_;

    // --- Reusable buffers ---
    cv::Mat proc_frame_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrafficDetector>());
    rclcpp::shutdown();
    return 0;
}
