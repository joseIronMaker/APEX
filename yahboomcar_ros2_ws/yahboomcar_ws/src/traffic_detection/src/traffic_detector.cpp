// ============================================================
// traffic_detector.cpp — Stop sign (YOLO) + Crosswalk (DL bbox)
//
// Two TensorRT engines in one node:
//   1. YOLOv8n — stop sign (class 11), ~3ms @ 320x320
//   2. TinyCrosswalkNet — bbox regressor, ~0.15ms @ 128x128
//
// Crosswalk DL replaces the classical frequency-analysis detector
// (crosswalk_detector.cpp). Uses the same bird-eye 128x128 grayscale
// preprocessing as image_subscriber_dl (warp + HLS-L + CLAHE).
//
// Subscribes:
//   /ascamera_hp60c/camera_publisher/rgb0/image
//
// Publishes:
//   /traffic/stop_sign          (Bool)    — confirmed stop sign
//   /traffic/crosswalk          (Bool)    — confirmed crosswalk
//   /traffic/event              (UInt8)   — 1=stop, 2=crosswalk, 0=none
//   /traffic/stop_distance      (Float32) — meters to stop sign (-1=none)
//   /traffic/crosswalk_distance (Float32) — meters to crosswalk (-1=none)
//   /traffic/debug_image        (Image)   — annotated visualization
//   /traffic/crosswalk_debug    (Image)   — bird-eye + bbox overlay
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
#include "crosswalk_engine.hpp"

using std::placeholders::_1;

constexpr int PROC_W = 320;
constexpr int PROC_H = 240;
constexpr int BIRDEYE_SIZE = 128;

class TrafficDetector : public rclcpp::Node {
public:
    TrafficDetector() : Node("traffic_detector") {
        // --- General ---
        declare_parameter("processing_enabled", false);
        declare_parameter("enable_debug", true);
        declare_parameter("process_every_n", 3);

        // --- YOLO stop sign ---
        declare_parameter<std::string>("yolo_engine_path", "");
        declare_parameter("yolo_conf_thresh", 0.15);
        declare_parameter("yolo_nms_thresh", 0.45);
        declare_parameter("sign_min_area_pct", 0.30);
        declare_parameter("sign_confirm_frames", 3);
        declare_parameter("sign_confirm_window", 5);

        // --- Crosswalk DL ---
        declare_parameter<std::string>("crosswalk_engine_path", "");
        declare_parameter("crosswalk_conf_thresh", 0.5);
        declare_parameter("crosswalk_trigger_dist", 0.25);  // only fire when closer than this (m)
        declare_parameter("cross_confirm_frames", 3);
        declare_parameter("cross_confirm_window", 5);

        // --- Bird-eye perspective (must match lane node) ---
        declare_parameter("persp_top_left_pct", 16);
        declare_parameter("persp_top_right_pct", 84);
        declare_parameter("persp_top_y_pct", 80);
        declare_parameter("persp_bot_left_pct", 0);
        declare_parameter("persp_bot_right_pct", 100);
        declare_parameter("persp_bot_y_pct", 95);

        // --- Crosswalk distance (linear in bird-eye y) ---
        declare_parameter("dist_top_m", 0.60);
        declare_parameter("dist_bot_m", 0.10);

        // --- Distance estimation camera geometry (stop sign) ---
        declare_parameter("camera_height_m", 0.12);
        declare_parameter("camera_pitch_deg", 10.0);
        declare_parameter("camera_fov_v_deg", 50.0);

        load_params();

        // Build CLAHE and perspective transform for bird-eye
        clahe_ = cv::createCLAHE(3.0, cv::Size(8, 8));
        init_birdeye_transform();

        // --- Load YOLO engine ---
        if (!yolo_engine_path_.empty()) {
            if (yolo_engine_.load(yolo_engine_path_)) {
                yolo_loaded_ = true;
                RCLCPP_INFO(get_logger(), "YOLO loaded: %s (%dx%d)",
                    yolo_engine_path_.c_str(), yolo_engine_.input_w(), yolo_engine_.input_h());
            } else {
                RCLCPP_ERROR(get_logger(), "YOLO failed: %s — stop sign DISABLED",
                    yolo_engine_path_.c_str());
            }
        } else {
            RCLCPP_WARN(get_logger(), "No yolo_engine_path — stop sign DISABLED");
        }

        // --- Load crosswalk engine ---
        if (!crosswalk_engine_path_.empty()) {
            if (crosswalk_engine_.load(crosswalk_engine_path_)) {
                crosswalk_loaded_ = true;
                RCLCPP_INFO(get_logger(), "Crosswalk DL loaded: %s",
                    crosswalk_engine_path_.c_str());
            } else {
                RCLCPP_ERROR(get_logger(), "Crosswalk DL failed: %s — crosswalk DISABLED",
                    crosswalk_engine_path_.c_str());
            }
        } else {
            RCLCPP_WARN(get_logger(), "No crosswalk_engine_path — crosswalk DISABLED");
        }

        // --- Subscriber ---
        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        auto qos = rclcpp::QoS(rclcpp::QoSInitialization(qos_profile.history, 1), qos_profile);
        cam_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/ascamera_hp60c/camera_publisher/rgb0/image", qos,
            std::bind(&TrafficDetector::image_cb, this, _1));

        // --- Publishers ---
        stop_sign_pub_ = create_publisher<std_msgs::msg::Bool>("/traffic/stop_sign", 10);
        crosswalk_pub_ = create_publisher<std_msgs::msg::Bool>("/traffic/crosswalk", 10);
        event_pub_ = create_publisher<std_msgs::msg::UInt8>("/traffic/event", 10);
        stop_distance_pub_ = create_publisher<std_msgs::msg::Float32>("/traffic/stop_distance", 10);
        crosswalk_distance_pub_ = create_publisher<std_msgs::msg::Float32>("/traffic/crosswalk_distance", 10);
        debug_pub_ = image_transport::create_publisher(this, "/traffic/debug_image");
        crosswalk_debug_pub_ = image_transport::create_publisher(this, "/traffic/crosswalk_debug");

        param_cb_ = add_on_set_parameters_callback(
            std::bind(&TrafficDetector::on_param_change, this, _1));

        RCLCPP_INFO(get_logger(),
            "TrafficDetector ready: YOLO=%s, CrosswalkDL=%s",
            yolo_loaded_ ? "ON" : "OFF",
            crosswalk_loaded_ ? "ON" : "OFF");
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

        // ========== YOLO: stop sign ==========
        bool sign_raw = false;
        last_detections_.clear();
        float stop_dist = -1.0f;

        if (yolo_loaded_) {
            last_detections_ = yolo_engine_.detect(
                proc_frame_, yolo_conf_thresh_, yolo_nms_thresh_, COCO_STOP_SIGN);

            float frame_area = PROC_W * PROC_H;
            float min_area = frame_area * sign_min_area_pct_ / 100.0f;
            for (const auto& det : last_detections_) {
                float det_area = (det.x2 - det.x1) * (det.y2 - det.y1);
                if (det_area >= min_area) {
                    sign_raw = true;
                    float d = static_cast<float>(pixel_y_to_distance_m(static_cast<int>(det.y2)));
                    if (stop_dist < 0.0f || d < stop_dist) stop_dist = d;
                }
            }
        }

        // Stop sign confirmation buffer
        sign_history_.push_back(sign_raw);
        if ((int)sign_history_.size() > sign_confirm_window_) sign_history_.pop_front();
        int sign_count = std::count(sign_history_.begin(), sign_history_.end(), true);
        bool stop_confirmed = sign_count >= sign_confirm_frames_;

        // ========== Crosswalk DL ==========
        bool cross_raw = false;
        float cross_dist = -1.0f;
        CrosswalkResult cross_result{};

        if (crosswalk_loaded_) {
            // Bird-eye warp + preprocessing (same as crosswalk_detector.cpp)
            cv::Mat birdeye;
            cv::warpPerspective(proc_frame_, birdeye, persp_matrix_,
                                cv::Size(PROC_W, PROC_H));

            cv::Mat hls;
            cv::cvtColor(birdeye, hls, cv::COLOR_BGR2HLS);
            std::vector<cv::Mat> channels;
            cv::split(hls, channels);
            cv::Mat L_clahe;
            clahe_->apply(channels[1], L_clahe);

            cv::resize(L_clahe, gray_128_, cv::Size(BIRDEYE_SIZE, BIRDEYE_SIZE));

            // Inference
            cross_result = crosswalk_engine_.infer(gray_128_);
            bool conf_ok = (cross_result.confidence >= crosswalk_conf_thresh_);

            // Distance from bbox bottom (closest point of crosswalk)
            // Always compute for debug/logging, even if not yet triggering
            if (conf_ok) {
                float bbox_bot_y = (cross_result.cy + cross_result.h / 2.0f);
                bbox_bot_y = std::clamp(bbox_bot_y, 0.0f, 1.0f);
                cross_dist = static_cast<float>(
                    dist_top_m_ + bbox_bot_y * (dist_bot_m_ - dist_top_m_));
            }

            // Distance gate: only fire crosswalk when close enough.
            // Model sees crosswalk from far away (conf=1.0 always), but
            // MasterSignals should only enter APPROACHING when near.
            cross_raw = conf_ok
                        && (cross_dist > 0.0f)
                        && (cross_dist <= crosswalk_trigger_dist_);
        }

        // Crosswalk confirmation buffer
        cross_history_.push_back(cross_raw);
        if ((int)cross_history_.size() > cross_confirm_window_) cross_history_.pop_front();
        int cross_count = std::count(cross_history_.begin(), cross_history_.end(), true);
        bool cross_confirmed = cross_count >= cross_confirm_frames_;

        // Periodic log
        if (frame_count_ % (process_every_n_ * 15) == 0) {
            if (yolo_loaded_) {
                if (last_detections_.empty()) {
                    RCLCPP_INFO(get_logger(), "[YOLO] frame %d: no detections",
                        frame_count_);
                } else {
                    float frame_area = PROC_W * PROC_H;
                    float min_area = frame_area * sign_min_area_pct_ / 100.0f;
                    for (const auto& d : last_detections_) {
                        float a = (d.x2-d.x1)*(d.y2-d.y1);
                        RCLCPP_WARN(get_logger(),
                            "[YOLO] STOP conf=%.2f area=%.0f (min=%.0f) %s",
                            d.confidence, a, min_area,
                            a >= min_area ? "PASS" : "REJECT-small");
                    }
                }
            }
            if (crosswalk_loaded_) {
                RCLCPP_INFO(get_logger(),
                    "[CROSS] conf=%.2f bbox=[%.2f,%.2f,%.2f,%.2f] raw=%d conf_buf=%d dist=%.2fm",
                    cross_result.confidence,
                    cross_result.cx, cross_result.cy, cross_result.w, cross_result.h,
                    cross_raw, cross_confirmed, cross_dist);
            }
        }

        // ========== Publish ==========
        std_msgs::msg::Bool stop_msg;
        stop_msg.data = stop_confirmed;
        stop_sign_pub_->publish(stop_msg);

        std_msgs::msg::Bool cross_msg;
        cross_msg.data = cross_confirmed;
        crosswalk_pub_->publish(cross_msg);

        // Event: crosswalk priority over stop (closer)
        std_msgs::msg::UInt8 event_msg;
        event_msg.data = cross_confirmed ? 2 : (stop_confirmed ? 1 : 0);
        event_pub_->publish(event_msg);

        std_msgs::msg::Float32 stop_dist_msg;
        stop_dist_msg.data = stop_dist;
        stop_distance_pub_->publish(stop_dist_msg);

        std_msgs::msg::Float32 cross_dist_msg;
        cross_dist_msg.data = cross_dist;
        crosswalk_distance_pub_->publish(cross_dist_msg);

        // ========== Debug ==========
        if (enable_debug_) {
            publish_debug(proc_frame_, sign_raw, stop_confirmed, stop_dist,
                          cross_raw, cross_confirmed, cross_dist);
            if (crosswalk_loaded_) {
                publish_crosswalk_debug(gray_128_, cross_result,
                                        cross_raw, cross_confirmed, cross_dist);
            }
        }
    }

    // ============================================================
    // Bird-eye transform (matches image_subscriber_dl + crosswalk_detector)
    // ============================================================
    void init_birdeye_transform() {
        const float tl = PROC_W * persp_top_left_pct_ / 100.0f;
        const float tr = PROC_W * persp_top_right_pct_ / 100.0f;
        const float ty = PROC_H * persp_top_y_pct_ / 100.0f;
        const float bl = PROC_W * persp_bot_left_pct_ / 100.0f;
        const float br = PROC_W * persp_bot_right_pct_ / 100.0f;
        const float by = PROC_H * persp_bot_y_pct_ / 100.0f;

        cv::Point2f src[4] = {
            {tl, ty}, {tr, ty}, {bl, by}, {br, by}
        };
        cv::Point2f dst[4] = {
            {bl, 0}, {br, 0}, {bl, (float)PROC_H}, {br, (float)PROC_H}
        };
        persp_matrix_ = cv::getPerspectiveTransform(src, dst);
    }

    // ============================================================
    // Stop sign distance (pinhole flat-floor projection)
    // ============================================================
    double pixel_y_to_distance_m(int pixel_y, int img_h = PROC_H) const {
        constexpr double DEG2RAD = M_PI / 180.0;
        const double pitch_rad = camera_pitch_deg_ * DEG2RAD;
        const double fov_rad = camera_fov_v_deg_ * DEG2RAD;
        const double angle_per_px = fov_rad / static_cast<double>(img_h);
        const double angle_below_center = (pixel_y - img_h / 2.0) * angle_per_px;
        const double total_angle = pitch_rad + angle_below_center;
        if (total_angle <= 0.005) return 1000.0;
        return camera_height_m_ / std::tan(total_angle);
    }

    // ============================================================
    // Debug: main image (stop sign + status)
    // ============================================================
    void publish_debug(const cv::Mat& frame,
                       bool sign_raw, bool sign_conf, float stop_dist,
                       bool cross_raw, bool cross_conf, float cross_dist) {
        cv::Mat vis = frame.clone();

        // YOLO detections
        for (const auto& det : last_detections_) {
            cv::Scalar color = sign_conf ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 140, 255);
            cv::rectangle(vis,
                cv::Point((int)det.x1, (int)det.y1),
                cv::Point((int)det.x2, (int)det.y2), color, 2);
            char label[64];
            snprintf(label, sizeof(label), "STOP %.0f%%", det.confidence * 100);
            cv::putText(vis, label, cv::Point((int)det.x1, (int)det.y1 - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
        }

        // Status line
        const char* status = "scanning...";
        cv::Scalar color(200, 200, 200);
        int thick = 1;
        if (sign_conf) { status = ">>> STOP SIGN <<<"; color = {0,0,255}; thick = 2; }
        else if (cross_conf) { status = ">>> CROSSWALK <<<"; color = {0,255,255}; thick = 2; }
        else if (sign_raw) { status = "stop? (confirming)"; color = {0,140,255}; }
        else if (cross_raw) { status = "cross? (confirming)"; color = {0,200,200}; }
        cv::putText(vis, status, cv::Point(PROC_W / 2 - 80, 15),
            cv::FONT_HERSHEY_SIMPLEX, 0.45, color, thick);

        // Engine status
        char eng[64];
        snprintf(eng, sizeof(eng), "Y:%s C:%s",
            yolo_loaded_ ? "ON" : "OFF",
            crosswalk_loaded_ ? "ON" : "OFF");
        cv::putText(vis, eng, cv::Point(PROC_W - 80, 15),
            cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(0, 255, 0), 1);

        // Distance overlays
        if (stop_dist > 0.0f) {
            char dl[32]; snprintf(dl, sizeof(dl), "S:%.2fm", stop_dist);
            cv::putText(vis, dl, cv::Point(PROC_W - 75, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 255), 1);
        }
        if (cross_dist > 0.0f) {
            char dl[32]; snprintf(dl, sizeof(dl), "C:%.2fm", cross_dist);
            cv::putText(vis, dl, cv::Point(PROC_W - 75, 45),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 255), 1);
        }

        auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", vis).toImageMsg();
        debug_pub_.publish(*msg);
    }

    // ============================================================
    // Debug: crosswalk bird-eye (128x128 upscaled 2x + bbox)
    // ============================================================
    void publish_crosswalk_debug(const cv::Mat& gray_128,
                                  const CrosswalkResult& cr,
                                  bool raw, bool confirmed, float dist) {
        cv::Mat vis;
        cv::cvtColor(gray_128, vis, cv::COLOR_GRAY2BGR);

        // Draw bbox if confident
        if (cr.confidence >= crosswalk_conf_thresh_) {
            int x1 = static_cast<int>((cr.cx - cr.w / 2.0f) * BIRDEYE_SIZE);
            int y1 = static_cast<int>((cr.cy - cr.h / 2.0f) * BIRDEYE_SIZE);
            int x2 = static_cast<int>((cr.cx + cr.w / 2.0f) * BIRDEYE_SIZE);
            int y2 = static_cast<int>((cr.cy + cr.h / 2.0f) * BIRDEYE_SIZE);
            cv::Scalar color = confirmed ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 200, 200);
            cv::rectangle(vis, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
        }

        // Upscale 2x
        cv::Mat vis2;
        cv::resize(vis, vis2, cv::Size(BIRDEYE_SIZE * 2, BIRDEYE_SIZE * 2),
                   0, 0, cv::INTER_NEAREST);

        // Status
        const char* status = "scanning...";
        cv::Scalar color(200, 200, 200);
        if (confirmed) { status = ">>> CROSSWALK <<<"; color = cv::Scalar(0, 255, 255); }
        else if (raw) { status = "cross? (confirming)"; color = cv::Scalar(0, 200, 200); }
        cv::putText(vis2, status, cv::Point(5, 14),
            cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);

        // Confidence + distance
        char buf[64];
        snprintf(buf, sizeof(buf), "conf=%.2f", cr.confidence);
        cv::putText(vis2, buf, cv::Point(5, 28),
            cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(180, 220, 180), 1);

        if (dist > 0.0f) {
            snprintf(buf, sizeof(buf), "%.2fm", dist);
            cv::putText(vis2, buf, cv::Point(5, 42),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 255), 1);
        }

        auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", vis2).toImageMsg();
        crosswalk_debug_pub_.publish(*msg);
    }

    // ============================================================
    // Parameters
    // ============================================================
    void load_params() {
        processing_enabled_ = get_parameter("processing_enabled").as_bool();
        enable_debug_ = get_parameter("enable_debug").as_bool();
        process_every_n_ = get_parameter("process_every_n").as_int();

        yolo_engine_path_ = get_parameter("yolo_engine_path").as_string();
        yolo_conf_thresh_ = get_parameter("yolo_conf_thresh").as_double();
        yolo_nms_thresh_ = get_parameter("yolo_nms_thresh").as_double();
        sign_min_area_pct_ = get_parameter("sign_min_area_pct").as_double();
        sign_confirm_frames_ = get_parameter("sign_confirm_frames").as_int();
        sign_confirm_window_ = get_parameter("sign_confirm_window").as_int();

        crosswalk_engine_path_ = get_parameter("crosswalk_engine_path").as_string();
        crosswalk_conf_thresh_ = get_parameter("crosswalk_conf_thresh").as_double();
        crosswalk_trigger_dist_ = get_parameter("crosswalk_trigger_dist").as_double();
        cross_confirm_frames_ = get_parameter("cross_confirm_frames").as_int();
        cross_confirm_window_ = get_parameter("cross_confirm_window").as_int();

        persp_top_left_pct_ = get_parameter("persp_top_left_pct").as_int();
        persp_top_right_pct_ = get_parameter("persp_top_right_pct").as_int();
        persp_top_y_pct_ = get_parameter("persp_top_y_pct").as_int();
        persp_bot_left_pct_ = get_parameter("persp_bot_left_pct").as_int();
        persp_bot_right_pct_ = get_parameter("persp_bot_right_pct").as_int();
        persp_bot_y_pct_ = get_parameter("persp_bot_y_pct").as_int();

        dist_top_m_ = get_parameter("dist_top_m").as_double();
        dist_bot_m_ = get_parameter("dist_bot_m").as_double();

        camera_height_m_ = get_parameter("camera_height_m").as_double();
        camera_pitch_deg_ = get_parameter("camera_pitch_deg").as_double();
        camera_fov_v_deg_ = get_parameter("camera_fov_v_deg").as_double();
    }

    rcl_interfaces::msg::SetParametersResult on_param_change(
            const std::vector<rclcpp::Parameter>& params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        bool persp_changed = false;
        for (const auto& p : params) {
            const auto& n = p.get_name();
            if (n == "processing_enabled") {
                processing_enabled_ = p.as_bool();
                RCLCPP_INFO(get_logger(), "Processing %s",
                    processing_enabled_ ? "ENABLED" : "DISABLED");
                if (!processing_enabled_) {
                    sign_history_.clear();
                    cross_history_.clear();
                }
            }
            else if (n == "enable_debug") enable_debug_ = p.as_bool();
            else if (n == "process_every_n") process_every_n_ = p.as_int();
            else if (n == "yolo_conf_thresh") yolo_conf_thresh_ = p.as_double();
            else if (n == "yolo_nms_thresh") yolo_nms_thresh_ = p.as_double();
            else if (n == "sign_min_area_pct") sign_min_area_pct_ = p.as_double();
            else if (n == "sign_confirm_frames") sign_confirm_frames_ = p.as_int();
            else if (n == "sign_confirm_window") sign_confirm_window_ = p.as_int();
            else if (n == "crosswalk_conf_thresh") crosswalk_conf_thresh_ = p.as_double();
            else if (n == "crosswalk_trigger_dist") crosswalk_trigger_dist_ = p.as_double();
            else if (n == "cross_confirm_frames") cross_confirm_frames_ = p.as_int();
            else if (n == "cross_confirm_window") cross_confirm_window_ = p.as_int();
            else if (n == "persp_top_left_pct")  { persp_top_left_pct_  = p.as_int(); persp_changed = true; }
            else if (n == "persp_top_right_pct") { persp_top_right_pct_ = p.as_int(); persp_changed = true; }
            else if (n == "persp_top_y_pct")     { persp_top_y_pct_     = p.as_int(); persp_changed = true; }
            else if (n == "persp_bot_left_pct")  { persp_bot_left_pct_  = p.as_int(); persp_changed = true; }
            else if (n == "persp_bot_right_pct") { persp_bot_right_pct_ = p.as_int(); persp_changed = true; }
            else if (n == "persp_bot_y_pct")     { persp_bot_y_pct_     = p.as_int(); persp_changed = true; }
            else if (n == "dist_top_m") dist_top_m_ = p.as_double();
            else if (n == "dist_bot_m") dist_bot_m_ = p.as_double();
            else if (n == "camera_height_m") camera_height_m_ = p.as_double();
            else if (n == "camera_pitch_deg") camera_pitch_deg_ = p.as_double();
            else if (n == "camera_fov_v_deg") camera_fov_v_deg_ = p.as_double();
            RCLCPP_INFO(get_logger(), "Param '%s' updated", n.c_str());
        }
        if (persp_changed) init_birdeye_transform();
        return result;
    }

    // --- ROS ---
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr cam_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr stop_sign_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr crosswalk_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr event_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr stop_distance_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr crosswalk_distance_pub_;
    image_transport::Publisher debug_pub_;
    image_transport::Publisher crosswalk_debug_pub_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_;

    // --- Engines ---
    YoloEngine yolo_engine_;
    bool yolo_loaded_ = false;
    std::string yolo_engine_path_;
    CrosswalkEngine crosswalk_engine_;
    bool crosswalk_loaded_ = false;
    std::string crosswalk_engine_path_;

    // --- YOLO params ---
    float yolo_conf_thresh_ = 0.15f;
    float yolo_nms_thresh_ = 0.45f;
    float sign_min_area_pct_ = 0.3f;
    int sign_confirm_frames_ = 3;
    int sign_confirm_window_ = 5;
    std::vector<YoloDetection> last_detections_;

    // --- Crosswalk DL params ---
    float crosswalk_conf_thresh_ = 0.5f;
    float crosswalk_trigger_dist_ = 0.25f;  // only publish crosswalk=true when closer
    int cross_confirm_frames_ = 3;
    int cross_confirm_window_ = 5;

    // --- Bird-eye ---
    int persp_top_left_pct_, persp_top_right_pct_, persp_top_y_pct_;
    int persp_bot_left_pct_, persp_bot_right_pct_, persp_bot_y_pct_;
    cv::Mat persp_matrix_;
    cv::Ptr<cv::CLAHE> clahe_;

    // --- Distance ---
    double dist_top_m_ = 0.60;
    double dist_bot_m_ = 0.10;
    double camera_height_m_ = 0.12;
    double camera_pitch_deg_ = 10.0;
    double camera_fov_v_deg_ = 50.0;

    // --- General ---
    bool processing_enabled_ = false;
    bool enable_debug_ = true;
    int process_every_n_ = 3;

    // --- State ---
    int frame_count_ = 0;
    std::deque<bool> sign_history_;
    std::deque<bool> cross_history_;

    // --- Reusable buffers ---
    cv::Mat proc_frame_;
    cv::Mat gray_128_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrafficDetector>());
    rclcpp::shutdown();
    return 0;
}
