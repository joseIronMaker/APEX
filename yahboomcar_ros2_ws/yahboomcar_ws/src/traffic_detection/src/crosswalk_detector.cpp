// ============================================================
// crosswalk_detector.cpp — Standalone crosswalk detection
//
// Independent process. Does NOT touch image_subscriber_dl.
// Replicates the bird-eye warp + CLAHE stage from the lane node
// (these steps are cheap), then runs frequency + density analysis
// on the 128x128 bird-eye to distinguish a CEBRA from a solid white
// line — the row-projection approach in traffic_detector.cpp gave
// false positives on lane lines and missed real crosswalks under
// changing lighting.
//
// Why bird-eye: removes perspective. A horizontal stripe always looks
//   horizontal regardless of distance/angle.
// Why frequency: a SOLID white line gives ~2 transitions per row,
//   a cebra gives 8-20. Easy to separate from lane lines.
// Why CLAHE+adaptive threshold: handles dim AND bright lighting.
//
// Subscribes:
//   /ascamera_hp60c/camera_publisher/rgb0/image
//
// Publishes:
//   /traffic/crosswalk            (Bool)    — confirmed crosswalk
//   /traffic/crosswalk_distance   (Float32) — meters; -1 if no detection
//   /traffic/crosswalk_debug      (Image)   — annotated bird-eye 128x128
// ============================================================

#include <chrono>
#include <vector>
#include <deque>
#include <cmath>
#include <algorithm>
#include <atomic>

#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#if __has_include(<cv_bridge/cv_bridge.hpp>)
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <image_transport/image_transport.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>

using std::placeholders::_1;

// Same processing dimensions as image_subscriber_dl
constexpr int PROC_WIDTH = 320;
constexpr int PROC_HEIGHT = 240;
constexpr int BIRDEYE_SIZE = 128;  // matches UNET_SIZE

class CrosswalkDetector : public rclcpp::Node {
public:
    CrosswalkDetector() : Node("crosswalk_detector") {
        // --- General ---
        declare_parameter("processing_enabled", false);
        declare_parameter("enable_debug", true);
        declare_parameter("process_every_n", 3);  // throttle to ~5 Hz

        // --- Bird-eye perspective (must match lane node's defaults) ---
        declare_parameter("persp_top_left_pct", 16);
        declare_parameter("persp_top_right_pct", 84);
        declare_parameter("persp_top_y_pct", 80);
        declare_parameter("persp_bot_left_pct", 0);
        declare_parameter("persp_bot_right_pct", 100);
        declare_parameter("persp_bot_y_pct", 95);

        // --- Crosswalk detection on bird-eye 128x128 (calibrated 2026-04-08) ---
        declare_parameter("trans_thresh", 12);   // min transitions/row
        declare_parameter("row_thresh", 25);     // min high-freq rows
        declare_parameter("density_thresh", 0.18);
        declare_parameter("roi_top", 20);
        declare_parameter("roi_bot", 126);       // extended to bird-eye edge
        declare_parameter("roi_left", 10);
        declare_parameter("roi_right", 118);
        declare_parameter("adaptive_block", 25);
        declare_parameter("adaptive_c", -12);    // stricter threshold
        declare_parameter("confirm_window", 5);
        declare_parameter("confirm_frames", 3);

        // --- Distance calibration (linear in bird-eye y) ---
        // y=0 (top) = far, y=BIRDEYE_SIZE-1 (bottom) = near
        declare_parameter("dist_top_m", 0.60);
        declare_parameter("dist_bot_m", 0.10);

        load_params();

        // Build CLAHE (matches lane node settings)
        clahe_ = cv::createCLAHE(3.0, cv::Size(8, 8));

        // Build perspective transform
        init_birdeye_transform();

        // --- Subscriber ---
        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        auto qos = rclcpp::QoS(rclcpp::QoSInitialization(qos_profile.history, 1), qos_profile);
        cam_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/ascamera_hp60c/camera_publisher/rgb0/image", qos,
            std::bind(&CrosswalkDetector::image_cb, this, _1));

        // --- Publishers ---
        cross_pub_ = create_publisher<std_msgs::msg::Bool>("/traffic/crosswalk", 10);
        cross_dist_pub_ = create_publisher<std_msgs::msg::Float32>("/traffic/crosswalk_distance", 10);
        debug_pub_ = image_transport::create_publisher(this, "/traffic/crosswalk_debug");

        param_cb_ = add_on_set_parameters_callback(
            std::bind(&CrosswalkDetector::on_param_change, this, _1));

        RCLCPP_INFO(get_logger(),
            "CrosswalkDetector ready: bird-eye %dx%d, ROI[%d-%d, %d-%d], "
            "trans>=%d rows>=%d density>=%.2f",
            BIRDEYE_SIZE, BIRDEYE_SIZE,
            roi_top_, roi_bot_, roi_left_, roi_right_,
            trans_thresh_, row_thresh_, density_thresh_);
    }

private:
    // ============================================================
    // Image callback
    // ============================================================
    void image_cb(const sensor_msgs::msg::Image::SharedPtr msg) {
        if (!processing_enabled_) return;
        if (++frame_count_ % process_every_n_ != 0) return;
        if (processing_busy_) return;
        processing_busy_ = true;

        try {
            cv::Mat frame = cv_bridge::toCvShare(msg, "bgr8")->image;

            // 1. Resize to processing size (same as lane node)
            cv::Mat proc;
            cv::resize(frame, proc, cv::Size(PROC_WIDTH, PROC_HEIGHT));

            // 2. Bird-eye warp (replicates lane node's persp_matrix_)
            cv::Mat birdeye;
            cv::warpPerspective(proc, birdeye, persp_matrix_,
                                cv::Size(PROC_WIDTH, PROC_HEIGHT));

            // 3. HLS → L channel → CLAHE (replicates lane node's preprocessing)
            cv::Mat hls;
            cv::cvtColor(birdeye, hls, cv::COLOR_BGR2HLS);
            std::vector<cv::Mat> channels;
            cv::split(hls, channels);
            cv::Mat L = channels[1];
            cv::Mat L_clahe;
            clahe_->apply(L, L_clahe);

            // 4. Resize to BIRDEYE_SIZE (128x128) — same as lane node
            cv::Mat gray_128;
            cv::resize(L_clahe, gray_128, cv::Size(BIRDEYE_SIZE, BIRDEYE_SIZE));

            // 5. Detect crosswalk
            float cross_dist;
            int high_freq_rows;
            double density;
            cv::Mat binary_dbg;
            bool cross_raw = detect_crosswalk(
                gray_128, cross_dist, high_freq_rows, density, binary_dbg);

            // Confirmation buffer
            cross_history_.push_back(cross_raw);
            if ((int)cross_history_.size() > confirm_window_) cross_history_.pop_front();
            int cnt = std::count(cross_history_.begin(), cross_history_.end(), true);
            bool cross_confirmed = (cnt >= confirm_frames_);

            // Periodic log every ~3 seconds
            if (++log_counter_ % 15 == 0) {
                RCLCPP_INFO(get_logger(),
                    "[CROSS] freq_rows=%d/%d density=%.2f raw=%d conf=%d dist=%.2fm",
                    high_freq_rows, row_thresh_, density,
                    cross_raw, cross_confirmed, cross_dist);
            }

            // Publish
            std_msgs::msg::Bool b; b.data = cross_confirmed;
            cross_pub_->publish(b);

            std_msgs::msg::Float32 d; d.data = cross_dist;
            cross_dist_pub_->publish(d);

            // Debug image (binary 128x128 with overlays)
            if (enable_debug_) publish_debug(binary_dbg, cross_raw, cross_confirmed,
                                             cross_dist, high_freq_rows, density);
        } catch (const std::exception& e) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
                "image_cb: %s", e.what());
        }
        processing_busy_ = false;
    }

    // ============================================================
    // Crosswalk: frequency + density on bird-eye 128x128
    // ============================================================
    bool detect_crosswalk(const cv::Mat& gray_128,
                          float& out_dist, int& out_freq_rows,
                          double& out_density, cv::Mat& out_binary) {
        // Adaptive threshold (input is already CLAHE-normalized)
        const int blk = (adaptive_block_ % 2 == 1)
                        ? adaptive_block_
                        : (adaptive_block_ + 1);
        cv::Mat binary;
        cv::adaptiveThreshold(gray_128, binary, 255,
                              cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv::THRESH_BINARY,
                              blk, static_cast<double>(adaptive_c_));

        static cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(binary, binary, cv::MORPH_OPEN, kernel);

        const int H = binary.rows;
        const int W = binary.cols;
        const int rt = std::clamp(roi_top_, 0, H - 1);
        const int rb = std::clamp(roi_bot_, rt + 1, H);
        const int cl = std::clamp(roi_left_, 0, W - 2);
        const int cr = std::clamp(roi_right_, cl + 2, W);

        int high_freq_rows = 0;
        int white_pixels = 0;
        int total_pixels = 0;
        int closest_high_freq_row = -1;

        for (int r = rt; r < rb; r++) {
            const uchar* row = binary.ptr<uchar>(r);

            int transitions = 0;
            for (int c = cl + 1; c < cr; c++) {
                if (row[c] != row[c - 1]) transitions++;
            }
            if (transitions > trans_thresh_) {
                high_freq_rows++;
                if (r > closest_high_freq_row) closest_high_freq_row = r;
            }

            for (int c = cl; c < cr; c++) {
                if (row[c] > 0) white_pixels++;
                total_pixels++;
            }
        }

        const double density = (total_pixels > 0)
            ? (double)white_pixels / (double)total_pixels
            : 0.0;
        const bool cross_raw = (high_freq_rows >= row_thresh_)
                            && (density > density_thresh_);

        // Distance: linear in bird-eye y
        float cross_dist = -1.0f;
        if (closest_high_freq_row >= 0) {
            const double t = (double)closest_high_freq_row / (double)(H - 1);
            cross_dist = (float)(dist_top_m_ + t * (dist_bot_m_ - dist_top_m_));
        }

        out_dist = cross_dist;
        out_freq_rows = high_freq_rows;
        out_density = density;
        out_binary = binary;
        return cross_raw;
    }

    // ============================================================
    // Debug image (binary 128x128 + overlays, then upscaled 2x)
    // ============================================================
    void publish_debug(const cv::Mat& binary_128, bool raw, bool confirmed,
                       float dist, int freq_rows, double density) {
        cv::Mat vis;
        cv::cvtColor(binary_128, vis, cv::COLOR_GRAY2BGR);

        // Draw ROI box
        cv::rectangle(vis,
            cv::Point(roi_left_, roi_top_),
            cv::Point(roi_right_, roi_bot_),
            cv::Scalar(0, 200, 200), 1);

        // Upscale 2x for visibility
        cv::Mat vis2;
        cv::resize(vis, vis2, cv::Size(BIRDEYE_SIZE * 2, BIRDEYE_SIZE * 2),
                   0, 0, cv::INTER_NEAREST);

        // Status text
        const char* status = "scanning...";
        cv::Scalar color(200, 200, 200);
        if (confirmed) { status = ">>> CROSSWALK <<<"; color = cv::Scalar(0, 255, 255); }
        else if (raw) { status = "cross? (confirming)"; color = cv::Scalar(0, 200, 200); }
        cv::putText(vis2, status, cv::Point(5, 14),
            cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);

        // Stats line
        char buf[64];
        snprintf(buf, sizeof(buf), "f=%d/%d d=%.2f", freq_rows, row_thresh_, density);
        cv::putText(vis2, buf, cv::Point(5, 28),
            cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(180, 220, 180), 1);

        if (dist > 0.0f) {
            snprintf(buf, sizeof(buf), "%.2fm", dist);
            cv::putText(vis2, buf, cv::Point(5, 42),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 255), 1);
        }

        auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", vis2).toImageMsg();
        debug_pub_.publish(*msg);
    }

    // ============================================================
    // Bird-eye transform (matches image_subscriber_dl exactly)
    // ============================================================
    void init_birdeye_transform() {
        const float tl = PROC_WIDTH * persp_top_left_pct_ / 100.0f;
        const float tr = PROC_WIDTH * persp_top_right_pct_ / 100.0f;
        const float ty = PROC_HEIGHT * persp_top_y_pct_ / 100.0f;
        const float bl = PROC_WIDTH * persp_bot_left_pct_ / 100.0f;
        const float br = PROC_WIDTH * persp_bot_right_pct_ / 100.0f;
        const float by = PROC_HEIGHT * persp_bot_y_pct_ / 100.0f;

        cv::Point2f Source[4] = {
            cv::Point2f(tl, ty), cv::Point2f(tr, ty),
            cv::Point2f(bl, by), cv::Point2f(br, by)
        };
        cv::Point2f Destination[4] = {
            cv::Point2f(bl, 0), cv::Point2f(br, 0),
            cv::Point2f(bl, PROC_HEIGHT), cv::Point2f(br, PROC_HEIGHT)
        };
        persp_matrix_ = cv::getPerspectiveTransform(Source, Destination);
    }

    // ============================================================
    // Parameters
    // ============================================================
    void load_params() {
        processing_enabled_ = get_parameter("processing_enabled").as_bool();
        enable_debug_ = get_parameter("enable_debug").as_bool();
        process_every_n_ = get_parameter("process_every_n").as_int();

        persp_top_left_pct_  = get_parameter("persp_top_left_pct").as_int();
        persp_top_right_pct_ = get_parameter("persp_top_right_pct").as_int();
        persp_top_y_pct_     = get_parameter("persp_top_y_pct").as_int();
        persp_bot_left_pct_  = get_parameter("persp_bot_left_pct").as_int();
        persp_bot_right_pct_ = get_parameter("persp_bot_right_pct").as_int();
        persp_bot_y_pct_     = get_parameter("persp_bot_y_pct").as_int();

        trans_thresh_   = get_parameter("trans_thresh").as_int();
        row_thresh_     = get_parameter("row_thresh").as_int();
        density_thresh_ = get_parameter("density_thresh").as_double();
        roi_top_        = get_parameter("roi_top").as_int();
        roi_bot_        = get_parameter("roi_bot").as_int();
        roi_left_       = get_parameter("roi_left").as_int();
        roi_right_      = get_parameter("roi_right").as_int();
        adaptive_block_ = get_parameter("adaptive_block").as_int();
        adaptive_c_     = get_parameter("adaptive_c").as_int();
        confirm_window_ = get_parameter("confirm_window").as_int();
        confirm_frames_ = get_parameter("confirm_frames").as_int();
        dist_top_m_     = get_parameter("dist_top_m").as_double();
        dist_bot_m_     = get_parameter("dist_bot_m").as_double();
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
                if (!processing_enabled_) cross_history_.clear();
                RCLCPP_INFO(get_logger(), "Processing %s",
                    processing_enabled_ ? "ENABLED" : "DISABLED");
            }
            else if (n == "enable_debug") enable_debug_ = p.as_bool();
            else if (n == "process_every_n") process_every_n_ = p.as_int();
            else if (n == "persp_top_left_pct")  { persp_top_left_pct_  = p.as_int(); persp_changed = true; }
            else if (n == "persp_top_right_pct") { persp_top_right_pct_ = p.as_int(); persp_changed = true; }
            else if (n == "persp_top_y_pct")     { persp_top_y_pct_     = p.as_int(); persp_changed = true; }
            else if (n == "persp_bot_left_pct")  { persp_bot_left_pct_  = p.as_int(); persp_changed = true; }
            else if (n == "persp_bot_right_pct") { persp_bot_right_pct_ = p.as_int(); persp_changed = true; }
            else if (n == "persp_bot_y_pct")     { persp_bot_y_pct_     = p.as_int(); persp_changed = true; }
            else if (n == "trans_thresh")   trans_thresh_   = p.as_int();
            else if (n == "row_thresh")     row_thresh_     = p.as_int();
            else if (n == "density_thresh") density_thresh_ = p.as_double();
            else if (n == "roi_top")        roi_top_        = p.as_int();
            else if (n == "roi_bot")        roi_bot_        = p.as_int();
            else if (n == "roi_left")       roi_left_       = p.as_int();
            else if (n == "roi_right")      roi_right_      = p.as_int();
            else if (n == "adaptive_block") adaptive_block_ = p.as_int();
            else if (n == "adaptive_c")     adaptive_c_     = p.as_int();
            else if (n == "confirm_window") confirm_window_ = p.as_int();
            else if (n == "confirm_frames") confirm_frames_ = p.as_int();
            else if (n == "dist_top_m")     dist_top_m_     = p.as_double();
            else if (n == "dist_bot_m")     dist_bot_m_     = p.as_double();
            RCLCPP_INFO(get_logger(), "Param '%s' updated", n.c_str());
        }
        if (persp_changed) init_birdeye_transform();
        return result;
    }

    // --- ROS ---
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr cam_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr cross_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr cross_dist_pub_;
    image_transport::Publisher debug_pub_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_;

    // --- State ---
    bool processing_enabled_ = false;
    bool enable_debug_ = true;
    int process_every_n_ = 3;
    int frame_count_ = 0;
    int log_counter_ = 0;
    std::atomic<bool> processing_busy_{false};
    std::deque<bool> cross_history_;

    // --- Bird-eye perspective ---
    int persp_top_left_pct_, persp_top_right_pct_, persp_top_y_pct_;
    int persp_bot_left_pct_, persp_bot_right_pct_, persp_bot_y_pct_;
    cv::Mat persp_matrix_;
    cv::Ptr<cv::CLAHE> clahe_;

    // --- Crosswalk detection params ---
    int trans_thresh_ = 12;
    int row_thresh_ = 25;
    double density_thresh_ = 0.18;
    int roi_top_ = 20;
    int roi_bot_ = 126;
    int roi_left_ = 10;
    int roi_right_ = 118;
    int adaptive_block_ = 25;
    int adaptive_c_ = -12;
    int confirm_window_ = 5;
    int confirm_frames_ = 3;
    double dist_top_m_ = 0.60;
    double dist_bot_m_ = 0.10;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CrosswalkDetector>());
    rclcpp::shutdown();
    return 0;
}
