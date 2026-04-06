// ============================================================
// traffic_detector.cpp — Stop sign (YOLO) + crosswalk (classical CV)
//
// Hybrid approach:
//   Stop sign:  YOLOv8n pre-trained COCO, class 11 = stop sign
//               TensorRT FP16, own CUDA stream, ~3ms at 320x320
//   Crosswalk:  Classical CV, white threshold + row projection
//               100% CPU, ~0.5ms
//
// Both run at ~5 Hz (throttled). Total GPU impact: ~1.5%.
// Does NOT interfere with U-Net lane detection.
//
// Subscribes:
//   /ascamera_hp60c/camera_publisher/rgb0/image
//
// Publishes:
//   /traffic/stop_sign   (Bool)  — confirmed stop sign nearby
//   /traffic/crosswalk    (Bool)  — confirmed crosswalk nearby
//   /traffic/event        (UInt8) — 1=stop, 2=crosswalk, 0=none
//   /traffic/debug_image  (Image) — annotated visualization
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
        declare_parameter("sign_min_area_pct", 1.2);  // min bbox area as % of frame

        // --- Crosswalk (classical CV) ---
        declare_parameter("white_thresh", 170);
        declare_parameter("min_stripes", 3);
        declare_parameter("stripe_min_white_pct", 15.0);
        declare_parameter("stripe_min_rows", 3);
        declare_parameter("crosswalk_roi_top_pct", 55);
        declare_parameter("crosswalk_roi_bot_pct", 95);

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
        crosswalk_pub_ = create_publisher<std_msgs::msg::Bool>("/traffic/crosswalk", 10);
        event_pub_ = create_publisher<std_msgs::msg::UInt8>("/traffic/event", 10);
        debug_pub_ = image_transport::create_publisher(this, "/traffic/debug_image");

        param_cb_ = add_on_set_parameters_callback(
            std::bind(&TrafficDetector::on_param_change, this, _1));

        RCLCPP_INFO(get_logger(), "TrafficDetector ready: YOLO=%s crosswalk_thresh=%d stripes>=%d",
            yolo_loaded_ ? "ON" : "OFF", white_thresh_, min_stripes_);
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

        // --- Classical: crosswalk ---
        bool cross_raw = detect_crosswalk(proc_frame_);

        // --- Confirmation buffer ---
        sign_history_.push_back(sign_raw);
        cross_history_.push_back(cross_raw);
        if ((int)sign_history_.size() > confirm_window_) sign_history_.pop_front();
        if ((int)cross_history_.size() > confirm_window_) cross_history_.pop_front();

        int sign_count = std::count(sign_history_.begin(), sign_history_.end(), true);
        int cross_count = std::count(cross_history_.begin(), cross_history_.end(), true);

        bool stop_confirmed = sign_count >= confirm_frames_;
        bool cross_confirmed = cross_count >= confirm_frames_;

        // --- Publish ---
        std_msgs::msg::Bool stop_msg, cross_msg;
        stop_msg.data = stop_confirmed;
        cross_msg.data = cross_confirmed;
        stop_sign_pub_->publish(stop_msg);
        crosswalk_pub_->publish(cross_msg);

        std_msgs::msg::UInt8 event_msg;
        event_msg.data = stop_confirmed ? 1 : (cross_confirmed ? 2 : 0);
        event_pub_->publish(event_msg);

        // --- Debug ---
        if (enable_debug_) {
            publish_debug(proc_frame_, sign_raw, cross_raw, stop_confirmed, cross_confirmed);
        }
    }

    // ============================================================
    // Crosswalk: white threshold → row projection → peak count
    //
    // Crosswalk stripes are horizontal white bands spanning much of
    // the lane width (~15cm on 40cm lane = ~37%). Lane lines are
    // narrow vertical lines (~5% of width per row). The row projection
    // easily distinguishes them with a width threshold.
    // ============================================================
    bool detect_crosswalk(const cv::Mat& frame) {
        int y_top = frame.rows * crosswalk_roi_top_pct_ / 100;
        int y_bot = frame.rows * crosswalk_roi_bot_pct_ / 100;
        if (y_bot <= y_top) return false;
        cv::Mat roi = frame(cv::Rect(0, y_top, frame.cols, y_bot - y_top));

        cv::cvtColor(roi, gray_buf_, cv::COLOR_BGR2GRAY);
        cv::threshold(gray_buf_, binary_buf_, white_thresh_, 255, cv::THRESH_BINARY);
        cv::morphologyEx(binary_buf_, binary_buf_, cv::MORPH_OPEN, morph_kernel_3_);

        int roi_h = binary_buf_.rows;
        int roi_w = binary_buf_.cols;
        int min_white_px = (int)(roi_w * stripe_min_white_pct_ / 100.0);

        int stripe_count = 0;
        int consecutive = 0;
        cross_stripe_rows_.clear();

        for (int r = 0; r < roi_h; r++) {
            int white_count = cv::countNonZero(binary_buf_.row(r));
            if (white_count >= min_white_px) {
                consecutive++;
            } else {
                if (consecutive >= stripe_min_rows_) {
                    stripe_count++;
                    cross_stripe_rows_.push_back(y_top + r - consecutive / 2);
                }
                consecutive = 0;
            }
        }
        if (consecutive >= stripe_min_rows_) {
            stripe_count++;
            cross_stripe_rows_.push_back(y_top + roi_h - consecutive / 2);
        }

        cross_roi_y_top_ = y_top;
        cross_roi_y_bot_ = y_bot;
        return stripe_count >= min_stripes_;
    }

    // ============================================================
    // Debug image
    // ============================================================
    void publish_debug(const cv::Mat& frame, bool sign_raw, bool cross_raw,
                       bool sign_conf, bool cross_conf) {
        cv::Mat vis = frame.clone();

        // Draw YOLO detections
        for (const auto& det : last_detections_) {
            cv::Scalar color = (sign_conf) ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 140, 255);
            cv::rectangle(vis,
                cv::Point((int)det.x1, (int)det.y1),
                cv::Point((int)det.x2, (int)det.y2),
                color, 2);
            char label[64];
            snprintf(label, sizeof(label), "STOP %.0f%%", det.confidence * 100);
            cv::putText(vis, label, cv::Point((int)det.x1, (int)det.y1 - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
        }

        // Draw crosswalk ROI and detected stripes
        cv::rectangle(vis,
            cv::Point(0, cross_roi_y_top_),
            cv::Point(frame.cols - 1, cross_roi_y_bot_),
            cv::Scalar(180, 180, 0), 1);
        for (int row : cross_stripe_rows_) {
            cv::line(vis, cv::Point(0, row), cv::Point(frame.cols - 1, row),
                cv::Scalar(0, 255, 255), 1);
        }
        if (!cross_stripe_rows_.empty()) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%d stripes", (int)cross_stripe_rows_.size());
            cv::putText(vis, buf, cv::Point(2, cross_roi_y_top_ + 12),
                cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 255), 1);
        }

        // Status
        const char* status = "scanning...";
        cv::Scalar color(200, 200, 200);
        int thick = 1;
        if (sign_conf) { status = ">>> STOP SIGN <<<"; color = {0,0,255}; thick = 2; }
        else if (cross_conf) { status = ">>> CROSSWALK <<<"; color = {0,255,255}; thick = 2; }
        else if (sign_raw) { status = "stop? (confirming)"; color = {0,140,255}; }
        else if (cross_raw) { status = "cross? (confirming)"; color = {0,200,200}; }
        cv::putText(vis, status, cv::Point(PROC_W / 2 - 80, 15),
            cv::FONT_HERSHEY_SIMPLEX, 0.45, color, thick);

        // YOLO status
        cv::putText(vis, yolo_loaded_ ? "YOLO:ON" : "YOLO:OFF",
            cv::Point(PROC_W - 65, 15), cv::FONT_HERSHEY_SIMPLEX, 0.3,
            yolo_loaded_ ? cv::Scalar(0,255,0) : cv::Scalar(0,0,255), 1);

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

        white_thresh_ = get_parameter("white_thresh").as_int();
        min_stripes_ = get_parameter("min_stripes").as_int();
        stripe_min_white_pct_ = get_parameter("stripe_min_white_pct").as_double();
        stripe_min_rows_ = get_parameter("stripe_min_rows").as_int();
        crosswalk_roi_top_pct_ = get_parameter("crosswalk_roi_top_pct").as_int();
        crosswalk_roi_bot_pct_ = get_parameter("crosswalk_roi_bot_pct").as_int();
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
                if (!processing_enabled_) { sign_history_.clear(); cross_history_.clear(); }
            }
            else if (n == "enable_debug") enable_debug_ = p.as_bool();
            else if (n == "process_every_n") process_every_n_ = p.as_int();
            else if (n == "confirm_frames") confirm_frames_ = p.as_int();
            else if (n == "confirm_window") confirm_window_ = p.as_int();
            else if (n == "yolo_conf_thresh") yolo_conf_thresh_ = p.as_double();
            else if (n == "yolo_nms_thresh") yolo_nms_thresh_ = p.as_double();
            else if (n == "sign_min_area_pct") sign_min_area_pct_ = p.as_double();
            else if (n == "white_thresh") white_thresh_ = p.as_int();
            else if (n == "min_stripes") min_stripes_ = p.as_int();
            else if (n == "stripe_min_white_pct") stripe_min_white_pct_ = p.as_double();
            else if (n == "stripe_min_rows") stripe_min_rows_ = p.as_int();
            else if (n == "crosswalk_roi_top_pct") crosswalk_roi_top_pct_ = p.as_int();
            else if (n == "crosswalk_roi_bot_pct") crosswalk_roi_bot_pct_ = p.as_int();
            RCLCPP_INFO(get_logger(), "Param '%s' updated", n.c_str());
        }
        return result;
    }

    // --- ROS ---
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr cam_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr stop_sign_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr crosswalk_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr event_pub_;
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

    // --- Classical CV params ---
    bool processing_enabled_ = false;
    bool enable_debug_ = true;
    int process_every_n_ = 3;
    int confirm_frames_ = 3;
    int confirm_window_ = 5;
    int white_thresh_ = 170;
    int min_stripes_ = 3;
    double stripe_min_white_pct_ = 15.0;
    int stripe_min_rows_ = 3;
    int crosswalk_roi_top_pct_ = 55, crosswalk_roi_bot_pct_ = 95;

    // --- State ---
    int frame_count_ = 0;
    std::deque<bool> sign_history_;
    std::deque<bool> cross_history_;

    // --- Reusable buffers ---
    cv::Mat proc_frame_, gray_buf_, binary_buf_;
    cv::Mat morph_kernel_3_ = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    std::vector<int> cross_stripe_rows_;
    int cross_roi_y_top_ = 0, cross_roi_y_bot_ = 0;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrafficDetector>());
    rclcpp::shutdown();
    return 0;
}
