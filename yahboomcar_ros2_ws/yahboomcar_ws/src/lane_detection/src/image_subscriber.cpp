#include <iostream>
#include <math.h>
#include <string>
#include <chrono>
#include <ctime>
#include <vector>
#include <algorithm>
#include <numeric>
#include <atomic>
#include <dirent.h>

// ROS 2 Headers
#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/int16.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/float32.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.hpp>

// OpenCV Headers
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <Eigen/Dense>
#include <random>

using namespace cv;
using namespace std;
using std::placeholders::_1;

static const std::string OPENCV_WINDOW = "LANE DETECTION";

// Processing resolution — all detection runs at this size
static const int PROC_WIDTH  = 320;
static const int PROC_HEIGHT = 240;

class LineDetection : public rclcpp::Node {
private:
    // === ROS publishers & subscribers ===
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<std_msgs::msg::Int16>::SharedPtr center_pub;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr angle_line_pub;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr confidence_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr lane_state_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3>::SharedPtr control_ref_pub_;
    image_transport::Publisher debug_image_pub_;
    bool enable_web_view_;
    bool headless_;
    bool processing_enabled_;
    std::atomic<bool> processing_busy_{false};

    std_msgs::msg::Int16 center_message;
    std_msgs::msg::UInt8 angle_line_message;

    // === Timing ===
    std::chrono::time_point<std::chrono::system_clock> start, end;
    std::chrono::duration<double> elapsed_seconds;
    stringstream ss;

    // === Image processing ===
    Mat frame;
    Mat img_edges;
    Mat birdeye_S_channel_;
    Mat birdeye_L_clahe_;  // saved from Threshold() for auto-labeling
    vector<Point> left_points, right_points;
    vector<Rect> sliding_window_rects_;
    float polyleft[3], polyright[3];
    float polyleft_last[3], polyright_last[3];
    float polyleft_smooth[3], polyright_smooth[3];
    bool has_smooth_left_, has_smooth_right_;
    Point2f Source[4];
    Point2f Destination[4];

    int center_cam;
    int center_lines;
    int distance_center;
    int angle;
    int fps;
    bool detected;
    int frames_since_detection_;
    Ptr<CLAHE> clahe_;

    // === Calibration state (Mejora 1A) ===
    enum class CalibState { CALIBRATING, RUNNING };
    CalibState calib_state_;
    int calib_frame_count_ = 0;
    int calib_frames_needed_;
    std::vector<float> calib_widths_;
    float calibrated_lane_width_ = 0.0f;
    int calib_white_votes_ = 0;
    int calib_color_votes_ = 0;
    bool lines_are_white_ = true;
    std::vector<float> calib_sat_values_;

    // === Illumination adaptation (Mejora 1B) ===
    float illum_ema_ = 0.0f;       // EMA of mean brightness
    bool illum_has_history_ = false;
    float adaptive_c_base_;
    int adaptive_c_user_;           // user-set center value

    // === RANSAC inlier ratios (Mejora 7) ===
    float left_inlier_ratio_ = 0.0f;
    float right_inlier_ratio_ = 0.0f;

    // === Lane state machine (Mejora 8) ===
    enum class LaneState { BOTH_LINES, ONE_LINE, NO_LINES, RECOVERING };
    LaneState lane_state_ = LaneState::BOTH_LINES;
    int frames_no_lines_ = 0;
    int frames_recovering_ = 0;
    float last_good_angle_ = 90.0f;
    float last_good_distance_ = 0.0f;
    float angle_rate_ = 0.0f;
    float angle_rate_smooth_ = 0.0f;
    float prev_angle_ = 90.0f;
    float last_confidence_ = 0.0f;

    // === Jump rejection counters ===
    int jump_reject_left_ = 0;
    int jump_reject_right_ = 0;
    static constexpr int JUMP_REJECT_RESET = 10;

    // === Inertial control_ref memory ===
    float last_cte_ = 0.0f;
    float last_heading_ = 0.0f;
    float last_curvature_ = 0.0f;
    int last_center_lines_ = 0;

    // === Adaptive lane width (Mejora 5) ===
    float width_ema_ = 0.0f;
    bool has_width_history_ = false;

    // === Peak struct for histogram (Mejora 3) ===
    struct Peak {
        int position;
        int strength;
    };

    // === Tunable parameters ===
    int adaptive_block_;
    int adaptive_c_;
    double clahe_clip_;
    int sliding_margin_;
    int sliding_minpix_;
    int ransac_min_points_;
    int ransac_min_inliers_;
    int poly_search_min_;
    int nwindows_;
    double smooth_alpha_;
    int lane_width_px_;
    int persp_top_left_pct_;
    int persp_top_right_pct_;
    int persp_top_y_pct_;
    int persp_bot_left_pct_;
    int persp_bot_right_pct_;
    int persp_bot_y_pct_;
    int center_offset_px_;
    // New tunable params
    double max_curvature_radius_;
    int use_color_filter_;
    int sat_max_white_;
    int sat_max_white_user_;
    int recovery_blend_frames_;
    int max_inertial_frames_;
    bool save_lane_width_requested_;
    double inertial_straighten_rate_;

    // Auto-labeling for U-Net training
    bool auto_label_enabled_;
    std::string auto_label_dir_;
    int auto_label_count_;
    std::chrono::steady_clock::time_point auto_label_last_save_;

    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

    static std::mt19937& get_rng() {
        static std::mt19937 gen(std::random_device{}());
        return gen;
    }

public:
    LineDetection() : Node("line_detection") {
        // --- Static parameters ---
        this->declare_parameter("enable_web_view", true);
        this->declare_parameter("headless", true);
        this->declare_parameter("processing_enabled", false);
        this->declare_parameter("auto_label_enabled", false);
        this->declare_parameter("auto_label_dir", std::string("/home/jetson/lane_data"));
        enable_web_view_ = this->get_parameter("enable_web_view").as_bool();
        headless_ = this->get_parameter("headless").as_bool();
        processing_enabled_ = this->get_parameter("processing_enabled").as_bool();
        auto_label_enabled_ = this->get_parameter("auto_label_enabled").as_bool();
        auto_label_dir_ = this->get_parameter("auto_label_dir").as_string();
        auto_label_count_ = 0;
        auto_label_last_save_ = std::chrono::steady_clock::now();

        // --- Existing tunable parameters ---
        this->declare_parameter("adaptive_block", 51);
        this->declare_parameter("adaptive_c", -35);
        this->declare_parameter("clahe_clip", 3.0);
        this->declare_parameter("sliding_margin", 45);
        this->declare_parameter("sliding_minpix", 15);
        this->declare_parameter("ransac_min_points", 30);
        this->declare_parameter("ransac_min_inliers", 12);
        this->declare_parameter("poly_search_min", 15);
        this->declare_parameter("nwindows", 9);
        this->declare_parameter("smooth_alpha", 0.6);
        this->declare_parameter("lane_width_px", 235);
        this->declare_parameter("persp_top_left_pct", 16);
        this->declare_parameter("persp_top_right_pct", 84);
        this->declare_parameter("persp_top_y_pct", 80);
        this->declare_parameter("persp_bot_left_pct", 0);
        this->declare_parameter("persp_bot_right_pct", 100);
        this->declare_parameter("persp_bot_y_pct", 95);

        // --- New tunable parameters ---
        this->declare_parameter("center_offset_px", 24);
        this->declare_parameter("max_curvature_radius", 50.0);
        this->declare_parameter("use_color_filter", 1);
        this->declare_parameter("sat_max_white", 60);
        this->declare_parameter("recovery_blend_frames", 10);
        this->declare_parameter("max_inertial_frames", 90);
        this->declare_parameter("inertial_straighten_rate", 0.005);
        this->declare_parameter("calib_frames_needed", 0);
        this->declare_parameter("save_lane_width", false);

        load_tunable_params();
        save_lane_width_requested_ = false;

        // Calibration init
        calib_frames_needed_ = this->get_parameter("calib_frames_needed").as_int();
        calib_state_ = (calib_frames_needed_ > 0) ? CalibState::CALIBRATING : CalibState::RUNNING;
        adaptive_c_base_ = (float)adaptive_c_;
        adaptive_c_user_ = adaptive_c_;
        sat_max_white_user_ = sat_max_white_;

        // Register param callback
        param_cb_handle_ = this->add_on_set_parameters_callback(
            std::bind(&LineDetection::on_parameter_change, this, std::placeholders::_1));

        // Publishers — existing (backward compatible)
        center_pub = this->create_publisher<std_msgs::msg::Int16>("/distance_center_line", 10);
        angle_line_pub = this->create_publisher<std_msgs::msg::UInt8>("/angle_line_now", 10);

        // Publishers — new
        confidence_pub_ = this->create_publisher<std_msgs::msg::Float32>(
            "/lane_detection/confidence", 10);
        lane_state_pub_ = this->create_publisher<std_msgs::msg::UInt8>(
            "/lane_detection/lane_state", 10);
        control_ref_pub_ = this->create_publisher<geometry_msgs::msg::Vector3>(
            "/lane_detection/control_ref", 10);

        if (enable_web_view_) {
            debug_image_pub_ = image_transport::create_publisher(this, "/lane_detection/debug_image");
            RCLCPP_INFO(this->get_logger(), "Web view ENABLED");
        }

        // Subscriber — BestEffort + KeepLast(1) to avoid backpressure on camera
        auto sensor_qos = rclcpp::SensorDataQoS();
        sensor_qos.keep_last(1);
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/ascamera_hp60c/camera_publisher/rgb0/image", sensor_qos,
            std::bind(&LineDetection::LineDetectionCb, this, _1));

        if (!headless_) {
            cv::namedWindow(OPENCV_WINDOW, WINDOW_KEEPRATIO);
        }

        // Init state
        distance_center = 0;
        center_cam = 0;
        center_lines = 0;
        angle = 90;
        fps = 0;
        detected = false;
        frames_since_detection_ = 0;
        has_smooth_left_ = false;
        has_smooth_right_ = false;

        memset(polyleft, 0, sizeof(polyleft));
        memset(polyright, 0, sizeof(polyright));
        memset(polyleft_last, 0, sizeof(polyleft_last));
        memset(polyright_last, 0, sizeof(polyright_last));
        memset(polyleft_smooth, 0, sizeof(polyleft_smooth));
        memset(polyright_smooth, 0, sizeof(polyright_smooth));

        clahe_ = createCLAHE(clahe_clip_, Size(8, 8));

        if (calib_state_ == CalibState::CALIBRATING) {
            RCLCPP_INFO(this->get_logger(), "Starting calibration (%d frames)...", calib_frames_needed_);
        }
    }

    void load_tunable_params() {
        adaptive_block_ = this->get_parameter("adaptive_block").as_int();
        adaptive_c_ = this->get_parameter("adaptive_c").as_int();
        clahe_clip_ = this->get_parameter("clahe_clip").as_double();
        sliding_margin_ = this->get_parameter("sliding_margin").as_int();
        sliding_minpix_ = this->get_parameter("sliding_minpix").as_int();
        ransac_min_points_ = this->get_parameter("ransac_min_points").as_int();
        ransac_min_inliers_ = this->get_parameter("ransac_min_inliers").as_int();
        poly_search_min_ = this->get_parameter("poly_search_min").as_int();
        nwindows_ = this->get_parameter("nwindows").as_int();
        smooth_alpha_ = this->get_parameter("smooth_alpha").as_double();
        lane_width_px_ = this->get_parameter("lane_width_px").as_int();
        persp_top_left_pct_ = this->get_parameter("persp_top_left_pct").as_int();
        persp_top_right_pct_ = this->get_parameter("persp_top_right_pct").as_int();
        persp_top_y_pct_ = this->get_parameter("persp_top_y_pct").as_int();
        persp_bot_left_pct_ = this->get_parameter("persp_bot_left_pct").as_int();
        persp_bot_right_pct_ = this->get_parameter("persp_bot_right_pct").as_int();
        persp_bot_y_pct_ = this->get_parameter("persp_bot_y_pct").as_int();
        center_offset_px_ = this->get_parameter("center_offset_px").as_int();
        // New params
        max_curvature_radius_ = this->get_parameter("max_curvature_radius").as_double();
        use_color_filter_ = this->get_parameter("use_color_filter").as_int();
        sat_max_white_ = this->get_parameter("sat_max_white").as_int();
        recovery_blend_frames_ = this->get_parameter("recovery_blend_frames").as_int();
        max_inertial_frames_ = this->get_parameter("max_inertial_frames").as_int();
        inertial_straighten_rate_ = this->get_parameter("inertial_straighten_rate").as_double();

        if (adaptive_block_ % 2 == 0) adaptive_block_++;
        if (adaptive_block_ < 3) adaptive_block_ = 3;
    }

    rcl_interfaces::msg::SetParametersResult on_parameter_change(
        const std::vector<rclcpp::Parameter> &params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        for (const auto &p : params) {
            if (p.get_name() == "clahe_clip") {
                clahe_clip_ = p.as_double();
                clahe_ = createCLAHE(clahe_clip_, Size(8, 8));
            } else if (p.get_name() == "adaptive_block") {
                adaptive_block_ = p.as_int();
                if (adaptive_block_ % 2 == 0) adaptive_block_++;
                if (adaptive_block_ < 3) adaptive_block_ = 3;
            } else if (p.get_name() == "adaptive_c") {
                adaptive_c_ = p.as_int();
                adaptive_c_base_ = (float)adaptive_c_;
                adaptive_c_user_ = adaptive_c_;
            } else if (p.get_name() == "sliding_margin") {
                sliding_margin_ = p.as_int();
            } else if (p.get_name() == "sliding_minpix") {
                sliding_minpix_ = p.as_int();
            } else if (p.get_name() == "ransac_min_points") {
                ransac_min_points_ = p.as_int();
            } else if (p.get_name() == "ransac_min_inliers") {
                ransac_min_inliers_ = p.as_int();
            } else if (p.get_name() == "poly_search_min") {
                poly_search_min_ = p.as_int();
            } else if (p.get_name() == "nwindows") {
                nwindows_ = p.as_int();
            } else if (p.get_name() == "smooth_alpha") {
                smooth_alpha_ = p.as_double();
            } else if (p.get_name() == "lane_width_px") {
                lane_width_px_ = p.as_int();
            } else if (p.get_name() == "persp_top_left_pct") {
                persp_top_left_pct_ = p.as_int();
            } else if (p.get_name() == "persp_top_right_pct") {
                persp_top_right_pct_ = p.as_int();
            } else if (p.get_name() == "persp_top_y_pct") {
                persp_top_y_pct_ = p.as_int();
            } else if (p.get_name() == "persp_bot_left_pct") {
                persp_bot_left_pct_ = p.as_int();
            } else if (p.get_name() == "persp_bot_right_pct") {
                persp_bot_right_pct_ = p.as_int();
            } else if (p.get_name() == "persp_bot_y_pct") {
                persp_bot_y_pct_ = p.as_int();
            } else if (p.get_name() == "center_offset_px") {
                center_offset_px_ = p.as_int();
            } else if (p.get_name() == "max_curvature_radius") {
                max_curvature_radius_ = p.as_double();
            } else if (p.get_name() == "use_color_filter") {
                use_color_filter_ = p.as_int();
            } else if (p.get_name() == "sat_max_white") {
                sat_max_white_ = p.as_int();
                sat_max_white_user_ = sat_max_white_;
            } else if (p.get_name() == "recovery_blend_frames") {
                recovery_blend_frames_ = p.as_int();
            } else if (p.get_name() == "max_inertial_frames") {
                max_inertial_frames_ = p.as_int();
            } else if (p.get_name() == "inertial_straighten_rate") {
                inertial_straighten_rate_ = p.as_double();
            } else if (p.get_name() == "save_lane_width") {
                if (p.as_bool()) save_lane_width_requested_ = true;
            } else if (p.get_name() == "processing_enabled") {
                processing_enabled_ = p.as_bool();
                RCLCPP_INFO(this->get_logger(), "Processing %s",
                    processing_enabled_ ? "ENABLED" : "DISABLED");
            } else if (p.get_name() == "auto_label_enabled") {
                auto_label_enabled_ = p.as_bool();
                RCLCPP_INFO(this->get_logger(), "Auto-labeling %s",
                    auto_label_enabled_ ? "ENABLED" : "DISABLED");
            }
            RCLCPP_INFO(this->get_logger(), "Parameter '%s' updated", p.get_name().c_str());
        }
        return result;
    }

    ~LineDetection() {
        if (!headless_) {
            cv::destroyWindow(OPENCV_WINDOW);
        }
    }

    // ============================================================
    // Main callback
    // ============================================================
    void LineDetectionCb(const sensor_msgs::msg::Image::SharedPtr msg) {
        if (!processing_enabled_) return;
        // Frame throttle: skip if still processing previous frame
        if (processing_busy_) return;
        processing_busy_ = true;
        set_start_time();
        cv_bridge::CvImagePtr cv_ptr;
        try {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
            frame = cv_ptr->image;
        } catch (cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
            return;
        }

        static bool logged_size = false;
        if (!logged_size) {
            RCLCPP_INFO(this->get_logger(), "Frame size: %dx%d -> processing at %dx%d",
                        frame.rows, frame.cols, PROC_HEIGHT, PROC_WIDTH);
            logged_size = true;
        }

        Mat original_frame = frame.clone();

        // Resize for fast processing
        Mat proc_frame;
        cv::resize(frame, proc_frame, Size(PROC_WIDTH, PROC_HEIGHT));

        // Setup perspective points
        float tl = PROC_WIDTH * persp_top_left_pct_ / 100.0f;
        float tr = PROC_WIDTH * persp_top_right_pct_ / 100.0f;
        float ty = PROC_HEIGHT * persp_top_y_pct_ / 100.0f;
        float bl = PROC_WIDTH * persp_bot_left_pct_ / 100.0f;
        float br = PROC_WIDTH * persp_bot_right_pct_ / 100.0f;
        float by = PROC_HEIGHT * persp_bot_y_pct_ / 100.0f;

        Source[0] = Point2f(tl, ty);
        Source[1] = Point2f(tr, ty);
        Source[2] = Point2f(bl, by);
        Source[3] = Point2f(br, by);

        Destination[0] = Point2f(bl, 0);
        Destination[1] = Point2f(br, 0);
        Destination[2] = Point2f(bl, PROC_HEIGHT);
        Destination[3] = Point2f(br, PROC_HEIGHT);

        Mat invertedPerspectiveMatrix;
        Perspective(proc_frame, invertedPerspectiveMatrix);
        img_edges = Threshold(proc_frame);

        Mat lane_mask = Mat::zeros(proc_frame.size(), proc_frame.type());

        if (calib_state_ == CalibState::CALIBRATING) {
            calibration_step(img_edges);
            angle = 90;
            distance_center = 0;
        } else {
            // Skip heavy processing if almost no white pixels (robot lifted, no track)
            int white_count = cv::countNonZero(img_edges);
            float density = (float)white_count / (float)img_edges.total();
            if (density < 0.002f) {
                // Almost nothing detected — skip RANSAC/sliding window
                update_lane_state(false, false);
            } else {
                locate_lanes(img_edges, proc_frame);
            }
            draw_lines(lane_mask);
        }

        // === BUILD COMPOSITE OUTPUT ===
        Mat warped_mask_small;
        warpPerspective(lane_mask, warped_mask_small, invertedPerspectiveMatrix,
                        Size(PROC_WIDTH, PROC_HEIGHT));

        int out_h = original_frame.rows;
        int out_w = original_frame.cols;

        // LEFT PANEL: camera view with lane overlay + trapezoid
        Mat warped_mask;
        cv::resize(warped_mask_small, warped_mask, Size(out_w, out_h));
        addWeighted(original_frame, 1.0, warped_mask, 1.0, 0, frame);

        // Draw perspective trapezoid
        {
            float sx = (float)out_w / PROC_WIDTH;
            float sy = (float)out_h / PROC_HEIGHT;
            Point pts[4] = {
                Point((int)(tl * sx), (int)(ty * sy)),
                Point((int)(tr * sx), (int)(ty * sy)),
                Point((int)(br * sx), (int)(by * sy)),
                Point((int)(bl * sx), (int)(by * sy))
            };
            for (int i = 0; i < 4; i++)
                line(frame, pts[i], pts[(i + 1) % 4], Scalar(0, 255, 255), 2);
        }

        // FPS + angle
        ss.str(" ");
        ss.clear();
        ss << "[ANG]:" << angle << " [FPS]:" << fps;
        putText(frame, ss.str(), Point2f(2, 20), 0, 0.7, Scalar(255, 0, 0), 2);

        // State + confidence overlay
        if (calib_state_ == CalibState::CALIBRATING) {
            char cal_buf[64];
            snprintf(cal_buf, sizeof(cal_buf), "CALIBRATING %d/%d",
                     calib_frame_count_, calib_frames_needed_);
            putText(frame, cal_buf, Point2f(2, 45), 0, 0.6, Scalar(0, 200, 255), 2);
            int progress_w = (int)(200.0f * calib_frame_count_ / calib_frames_needed_);
            rectangle(frame, Point(2, 55), Point(2 + progress_w, 65), Scalar(0, 200, 255), -1);
        } else {
            const char* state_names[] = {"BOTH", "ONE", "NONE", "RECOVER"};
            char state_buf[64];
            snprintf(state_buf, sizeof(state_buf), "[STATE]:%s [CONF]:%.0f%%",
                     state_names[(int)lane_state_], last_confidence_ * 100);
            putText(frame, state_buf, Point2f(2, 45), 0, 0.5, Scalar(255, 128, 0), 1);

            // Illumination bar (brightness 0-255 mapped to bar width)
            int bar_w = (int)(illum_ema_ * 200.0f / 255.0f);
            Scalar bar_color;
            if (illum_ema_ > 160.0f)
                bar_color = Scalar(0, 0, 255);   // bright = red
            else if (illum_ema_ < 80.0f)
                bar_color = Scalar(255, 0, 0);    // dark = blue
            else
                bar_color = Scalar(0, 255, 0);    // normal = green
            rectangle(frame, Point(10, out_h - 30),
                      Point(10 + bar_w, out_h - 20), bar_color, -1);
            char illum_buf[64];
            snprintf(illum_buf, sizeof(illum_buf), "C=%d S=%d brt=%.0f W=%d/%d",
                     adaptive_c_, sat_max_white_, illum_ema_,
                     has_width_history_ ? (int)width_ema_ : 0, lane_width_px_);
            putText(frame, illum_buf, Point(10, out_h - 35),
                    FONT_HERSHEY_SIMPLEX, 0.4, Scalar(255, 255, 255), 1);
        }

        // RIGHT PANEL: bird-eye threshold
        Mat birdeye_bgr;
        cvtColor(img_edges, birdeye_bgr, COLOR_GRAY2BGR);
        for (const auto& r : sliding_window_rects_) {
            rectangle(birdeye_bgr, r, Scalar(255, 255, 255), 1);
        }
        addWeighted(birdeye_bgr, 1.0, lane_mask, 0.8, 0, birdeye_bgr);
        // Draw lane_width_px ruler at bottom of bird-eye
        {
            int cx = birdeye_bgr.cols / 2;
            int half_w = lane_width_px_ / 2;
            int ry = birdeye_bgr.rows - 10;
            line(birdeye_bgr, Point(cx - half_w, ry), Point(cx + half_w, ry),
                 Scalar(0, 255, 255), 2);
            line(birdeye_bgr, Point(cx - half_w, ry - 5), Point(cx - half_w, ry + 5),
                 Scalar(0, 255, 255), 2);
            line(birdeye_bgr, Point(cx + half_w, ry - 5), Point(cx + half_w, ry + 5),
                 Scalar(0, 255, 255), 2);
            char wb[32];
            snprintf(wb, sizeof(wb), "%dpx", lane_width_px_);
            putText(birdeye_bgr, wb, Point(cx - 15, ry - 8),
                    FONT_HERSHEY_SIMPLEX, 0.4, Scalar(0, 255, 255), 1);
        }
        Mat birdeye_panel;
        cv::resize(birdeye_bgr, birdeye_panel, Size(out_w, out_h), 0, 0, INTER_NEAREST);
        putText(birdeye_panel, "BIRD-EYE THRESHOLD", Point(8, 24),
                FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 255), 2);

        // Concatenate
        Mat composite;
        hconcat(frame, birdeye_panel, composite);

        if (enable_web_view_) {
            sensor_msgs::msg::Image::SharedPtr debug_msg =
                cv_bridge::CvImage(msg->header, "bgr8", composite).toImageMsg();
            debug_image_pub_.publish(*debug_msg);
        }

        if (!headless_) {
            resizeWindow(OPENCV_WINDOW, composite.cols, composite.rows);
            cv::imshow(OPENCV_WINDOW, composite);
            cv::waitKey(1);
        }

        // Publish backward-compatible messages
        center_message.data = distance_center;
        center_pub->publish(center_message);
        angle_line_message.data = angle;
        angle_line_pub->publish(angle_line_message);

        set_end_time();
        fps = FPS_subscriber();
        RCLCPP_INFO(this->get_logger(), "[FPS]: %i ", fps);
        processing_busy_ = false;
    }

    // ============================================================
    // Timing
    // ============================================================
    void set_start_time() { start = std::chrono::system_clock::now(); }
    void set_end_time()   { end = std::chrono::system_clock::now(); }

    int FPS_subscriber() {
        elapsed_seconds = end - start;
        double t_ms = elapsed_seconds.count() * 1000.0;
        return (t_ms > 0) ? (int)(1000.0 / t_ms) : 0;
    }

    // ============================================================
    // Perspective transform
    // ============================================================
    void Perspective(Mat &frame, Mat &invertedPerspectiveMatrix) {
        Mat matrixPerspective = getPerspectiveTransform(Source, Destination);
        warpPerspective(frame, frame, matrixPerspective, Size(frame.cols, frame.rows));
        invert(matrixPerspective, invertedPerspectiveMatrix);
    }

    // ============================================================
    // Threshold — Scanline gradient with edge pairing
    // Adapted from FU-Berlin AutoModelCar approach.
    // Instead of Canny (detects ALL edges), detects paired edges:
    //   positive gradient (dark→bright) + negative (bright→dark) = lane marking.
    // Reflections don't form proper pairs at lane marking width.
    // ============================================================
    Mat Threshold(Mat frame) {
        Mat frameHLS;
        cvtColor(frame, frameHLS, COLOR_BGR2HLS);

        std::vector<Mat> channels;
        split(frameHLS, channels);
        Mat L = channels[1];
        birdeye_S_channel_ = channels[2];

        Mat L_clahe;
        clahe_->apply(L, L_clahe);
        birdeye_L_clahe_ = L_clahe;  // save for auto-labeling

        Mat binary = Mat::zeros(L_clahe.size(), CV_8UC1);

        int min_w = 3;    // min lane marking width (px)
        int max_w = 25;   // max — rejects wide reflections
        int nms_dist = 10; // non-maximum suppression distance (FU-Berlin: 10)

        for (int row = 2; row < L_clahe.rows - 2; row++) {
            const uchar* pr = L_clahe.ptr<uchar>(row - 1);
            const uchar* cr = L_clahe.ptr<uchar>(row);
            const uchar* nr = L_clahe.ptr<uchar>(row + 1);

            // Wide horizontal gradient kernel (FU-Berlin style, 9px)
            // [-1,-1,-1,0,+1,+2,+1,0,-1] with 3-row vertical context (1,2,1)
            int cols = L_clahe.cols;
            std::vector<int> grad(cols, 0);

            for (int c = 4; c < cols - 4; c++) {
                int sum = 0;
                const uchar* rows[3] = {pr, cr, nr};
                int weights[3] = {1, 2, 1};
                for (int r = 0; r < 3; r++) {
                    const uchar* rr = rows[r];
                    int w = weights[r];
                    sum += w * (-(int)rr[c-4] - (int)rr[c-3] - (int)rr[c-2]
                               + (int)rr[c+1] + 2*(int)rr[c+2] + (int)rr[c+3]);
                }
                grad[c] = sum / 16;
            }

            // Auto threshold: 2x mean absolute gradient per HALF-row
            int mid = cols / 2;
            float sum_L = 0, sum_R = 0;
            int cnt_L = 0, cnt_R = 0;
            for (int c = 4; c < cols - 4; c++) {
                if (c < mid) { sum_L += std::abs(grad[c]); cnt_L++; }
                else         { sum_R += std::abs(grad[c]); cnt_R++; }
            }
            int thresh_L = std::max(4, (int)(sum_L / std::max(1, cnt_L) * 2.0f));
            int thresh_R = std::max(4, (int)(sum_R / std::max(1, cnt_R) * 2.0f));

            for (int c = 4; c < cols - 4; c++) {
                int t = (c < mid) ? thresh_L : thresh_R;
                if (std::abs(grad[c]) < t) grad[c] = 0;
            }

            // Non-maximum suppression with minimum distance
            int last_pos_i = -nms_dist - 1, last_pos_v = 0;
            int last_neg_i = -nms_dist - 1, last_neg_v = 0;

            for (int c = 1; c < cols - 1; c++) {
                if (grad[c] > 0) {
                    if (grad[c] < grad[c-1] || grad[c] < grad[c+1]) {
                        grad[c] = 0;
                    } else if (c - last_pos_i <= nms_dist) {
                        if (grad[c] > last_pos_v) {
                            grad[last_pos_i] = 0;
                            last_pos_i = c; last_pos_v = grad[c];
                        } else { grad[c] = 0; }
                    } else {
                        last_pos_i = c; last_pos_v = grad[c];
                    }
                } else if (grad[c] < 0) {
                    if (grad[c] > grad[c-1] || grad[c] > grad[c+1]) {
                        grad[c] = 0;
                    } else if (c - last_neg_i <= nms_dist) {
                        if (grad[c] < last_neg_v) {
                            grad[last_neg_i] = 0;
                            last_neg_i = c; last_neg_v = grad[c];
                        } else { grad[c] = 0; }
                    } else {
                        last_neg_i = c; last_neg_v = grad[c];
                    }
                }
            }

            // Collect surviving edges
            struct Edge { int col; int val; };
            std::vector<Edge> edges;
            for (int c = 0; c < cols; c++) {
                if (grad[c] != 0) edges.push_back({c, grad[c]});
            }

            // Pair consecutive positive→negative = lane marking
            for (size_t i = 0; i + 1 < edges.size(); i++) {
                if (edges[i].val > 0 && edges[i+1].val < 0) {
                    int width = edges[i+1].col - edges[i].col;
                    if (width >= min_w && width <= max_w) {
                        int cx = (edges[i].col + edges[i+1].col) / 2;
                        // Paint marking center (3px wide for sliding window)
                        for (int dc = -1; dc <= 1; dc++) {
                            int cc = cx + dc;
                            if (cc >= 0 && cc < cols)
                                binary.at<uchar>(row, cc) = 255;
                        }
                    }
                    i++; // consumed the negative edge
                }
            }
        }

        // Adaptive white color filter: keep only pixels on white markings.
        // Lightness threshold adapts to mean brightness of the scene.
        // Dark scene (mean=60): white threshold ~100. Bright scene (mean=180): ~200.
        if (use_color_filter_ >= 1) {
            float mean_L = cv::mean(L_clahe)[0];
            int L_thresh_val = (int)(mean_L + (255 - mean_L) * 0.4f);
            L_thresh_val = std::clamp(L_thresh_val, 80, 220);

            Mat white_mask;
            Mat L_thresh, S_thresh;
            threshold(L_clahe, L_thresh, L_thresh_val, 255, THRESH_BINARY);
            threshold(birdeye_S_channel_, S_thresh, sat_max_white_, 255, THRESH_BINARY_INV);
            bitwise_and(L_thresh, S_thresh, white_mask);
            // Dilate to cover gradient zone around marking center
            Mat kernel_d = getStructuringElement(MORPH_RECT, Size(7, 7));
            dilate(white_mask, white_mask, kernel_d);
            bitwise_and(binary, white_mask, binary);
        }

        // Illumination adaptation (Mejora 1B)
        float mean_brightness = cv::mean(L_clahe)[0];
        update_illumination(mean_brightness);

        return binary;
    }

    // ============================================================
    // Illumination adaptation (Mejora 1B)
    // Uses mean brightness to scale adaptive_c around user's value.
    // Dark zones → more permissive, bright zones → more strict.
    // ============================================================
    void update_illumination(float mean_brightness) {
        if (!illum_has_history_) {
            illum_ema_ = mean_brightness;
            illum_has_history_ = true;
        } else {
            // Asymmetric EMA: fast when brighter (react to glare), slow when darker
            float alpha = (mean_brightness > illum_ema_) ? 0.4f : 0.12f;
            illum_ema_ = alpha * mean_brightness + (1.0f - alpha) * illum_ema_;
        }

        // Reference brightness ~120 = no adjustment
        // Dark (<40): shift adaptive_c up to +25 (very permissive)
        // Bright (>180): shift adaptive_c down by -10 (more strict)
        float offset = (120.0f - illum_ema_) * 0.25f;
        offset = std::max(-10.0f, std::min(25.0f, offset));
        adaptive_c_base_ = (float)adaptive_c_user_ + offset;
        adaptive_c_ = (int)adaptive_c_base_;

        // Adaptive sat_max_white: same idea
        // Bright (>160): lower sat_max_white (filter glare aggressively)
        // Dark (<60): raise sat_max_white more (keep dim lane lines)
        float sat_offset = (120.0f - illum_ema_) * 0.3f;
        sat_offset = std::max(-25.0f, std::min(30.0f, sat_offset));
        sat_max_white_ = std::max(20, std::min(120, sat_max_white_user_ + (int)sat_offset));
    }

    // ============================================================
    // Robust peak detection (Mejora 3)
    // ============================================================
    std::vector<Peak> find_peaks(const std::vector<int>& histogram,
                                  int min_distance, int min_height) {
        std::vector<Peak> peaks;
        int n = histogram.size();

        for (int i = 1; i < n - 1; i++) {
            if (histogram[i] > min_height &&
                histogram[i] >= histogram[i - 1] &&
                histogram[i] >= histogram[i + 1]) {

                bool is_dominant = true;
                for (auto it = peaks.begin(); it != peaks.end(); ) {
                    if (std::abs(it->position - i) < min_distance) {
                        if (histogram[i] > it->strength) {
                            it = peaks.erase(it);
                        } else {
                            is_dominant = false;
                            break;
                        }
                    } else {
                        ++it;
                    }
                }
                if (is_dominant) {
                    peaks.push_back({i, histogram[i]});
                }
            }
        }

        std::sort(peaks.begin(), peaks.end(),
                  [](const Peak& a, const Peak& b) { return a.strength > b.strength; });
        return peaks;
    }

    // Check if points form a LINE (tall & narrow) or a BLOB (wide & short)
    // A blob/mancha has no line structure — RANSAC fits garbage to it
    bool points_form_line(const std::vector<Point>& pts) {
        if (pts.empty()) return false;
        int min_row = INT_MAX, max_row = 0, min_col = INT_MAX, max_col = 0;
        for (const auto& p : pts) {
            min_row = std::min(min_row, p.x);
            max_row = std::max(max_row, p.x);
            min_col = std::min(min_col, p.y);
            max_col = std::max(max_col, p.y);
        }
        int row_span = max_row - min_row;
        int col_span = max_col - min_col;
        // Real line: spans at least 1/3 of image height and is taller than wide
        return (row_span > PROC_HEIGHT / 3) && (row_span > col_span);
    }

    // ============================================================
    // Histogram — with robust peak detection (Mejora 3)
    // ============================================================
    int *Histogram(Mat &img) {
        static int LanePosition[2];
        vector<int> histogramLane(img.cols, 0);

        int start_row = img.rows * 2 / 3;
        for (int c = 0; c < img.cols; c++) {
            for (int r = start_row; r < img.rows; r++) {
                if (img.at<uchar>(r, c) > 0) {
                    histogramLane[c]++;
                }
            }
        }

        // Smooth histogram
        vector<int> smoothed(img.cols, 0);
        int hw = 5;
        for (int c = hw; c < img.cols - hw; c++) {
            int sum = 0;
            for (int k = -hw; k <= hw; k++) sum += histogramLane[c + k];
            smoothed[c] = sum;
        }

        // Robust peak detection
        int min_distance = img.cols / 4;
        int min_height = 5;
        auto peaks = find_peaks(smoothed, min_distance, min_height);

        if (peaks.size() >= 2) {
            LanePosition[0] = std::min(peaks[0].position, peaks[1].position);
            LanePosition[1] = std::max(peaks[0].position, peaks[1].position);
        } else if (peaks.size() == 1) {
            float w = (calibrated_lane_width_ > 0) ? calibrated_lane_width_ : (float)lane_width_px_;
            if (peaks[0].position < img.cols / 2) {
                LanePosition[0] = peaks[0].position;
                LanePosition[1] = peaks[0].position + (int)w;
            } else {
                LanePosition[1] = peaks[0].position;
                LanePosition[0] = peaks[0].position - (int)w;
            }
        } else {
            LanePosition[0] = img.cols / 4;
            LanePosition[1] = img.cols * 3 / 4;
        }

        return LanePosition;
    }

    // ============================================================
    // Lane location
    // ============================================================
    void locate_lanes(Mat &img, Mat &out_img) {
        (void)out_img;
        // Always use histogram search — search_around_poly depends on
        // the smooth polynomial, which on curves can be corrupted and
        // creates a feedback loop (bad smooth → search wrong area → more noise)
        sliding_window_search(img);
    }

    void search_around_poly(Mat &img) {
        left_points.clear();
        right_points.clear();
        sliding_window_rects_.clear();
        int margin = sliding_margin_;

        int nstripes = nwindows_;
        int stripe_h = img.rows / nstripes;

        for (int s = 0; s < nstripes; s++) {
            int y_low = s * stripe_h;
            int y_high = std::min((s + 1) * stripe_h, img.rows);
            int r_mid = (y_low + y_high) / 2;

            int lc = (int)(polyleft_smooth[0] + polyleft_smooth[1] * r_mid + polyleft_smooth[2] * r_mid * r_mid);
            int rc = (int)(polyright_smooth[0] + polyright_smooth[1] * r_mid + polyright_smooth[2] * r_mid * r_mid);

            int ll = std::max(0, lc - margin);
            int lh = std::min(img.cols, lc + margin);
            int rl = std::max(0, rc - margin);
            int rh = std::min(img.cols, rc + margin);

            sliding_window_rects_.push_back(Rect(ll, y_low, lh - ll, y_high - y_low));
            sliding_window_rects_.push_back(Rect(rl, y_low, rh - rl, y_high - y_low));
        }

        for (int r = 0; r < img.rows; r++) {
            int left_center = (int)(polyleft_smooth[0] + polyleft_smooth[1] * r + polyleft_smooth[2] * r * r);
            int right_center = (int)(polyright_smooth[0] + polyright_smooth[1] * r + polyright_smooth[2] * r * r);

            int left_low  = std::max(0, left_center - margin);
            int left_high = std::min(img.cols - 1, left_center + margin);
            int right_low  = std::max(0, right_center - margin);
            int right_high = std::min(img.cols - 1, right_center + margin);

            for (int c = left_low; c < left_high; c++) {
                if (img.at<uchar>(r, c) > 0) {
                    left_points.push_back(Point(r, c));
                }
            }
            for (int c = right_low; c < right_high; c++) {
                if (img.at<uchar>(r, c) > 0) {
                    right_points.push_back(Point(r, c));
                }
            }
        }

        if ((int)left_points.size() < poly_search_min_ || (int)right_points.size() < poly_search_min_) {
            detected = false;
        }
    }

    void sliding_window_search(Mat &img) {
        left_points.clear();
        right_points.clear();
        sliding_window_rects_.clear();

        int nwindows = nwindows_;
        int window_height = img.rows / nwindows;
        int margin = sliding_margin_;
        int minpix = sliding_minpix_;

        int *locate_histogram = Histogram(img);
        int leftx_current = locate_histogram[0];
        int rightx_current = locate_histogram[1];

        // Auto-calibrate lane_width_px from histogram peaks
        int hist_width = rightx_current - leftx_current;
        if (hist_width > 20 && hist_width < img.cols * 3 / 4) {
            lane_width_px_ = hist_width;
        }

        int consec_bad_left = 0, consec_bad_right = 0;

        // Perpendicular dispersion: mini linear regression per window.
        // Real line: points align tightly (perp stddev <8px).
        // Noise: points scattered (perp stddev >8px).
        auto perp_dispersion = [](const std::vector<Point>& pts, int n) -> float {
            if (n < 3) return 999.0f;
            float sr = 0, sc = 0, srr = 0, src = 0;
            for (auto& p : pts) {
                float r = (float)p.x, c = (float)p.y;
                sr += r; sc += c; srr += r*r; src += r*c;
            }
            float fn = (float)n;
            float denom = fn * srr - sr * sr;
            float b = (denom > 1e-6f) ? (fn * src - sr * sc) / denom : 0.0f;
            float a = (sc - b * sr) / fn;
            float inv_len = 1.0f / std::sqrt(1.0f + b * b);
            float var = 0;
            for (auto& p : pts) {
                float d = ((float)p.y - a - b * (float)p.x) * inv_len;
                var += d * d;
            }
            return std::sqrt(var / fn);
        };
        float max_disp = 8.0f;

        for (int window = 0; window < nwindows; window++) {
            int win_y_low  = img.rows - (window + 1) * window_height;
            int win_y_high = img.rows - window * window_height;

            int win_xleft_low   = std::max(0, leftx_current - margin);
            int win_xleft_high  = std::min(img.cols, leftx_current + margin);
            int win_xright_low  = std::max(0, rightx_current - margin);
            int win_xright_high = std::min(img.cols, rightx_current + margin);

            sliding_window_rects_.push_back(Rect(win_xleft_low, win_y_low,
                win_xleft_high - win_xleft_low, win_y_high - win_y_low));
            sliding_window_rects_.push_back(Rect(win_xright_low, win_y_low,
                win_xright_high - win_xright_low, win_y_high - win_y_low));

            win_y_low  = std::max(0, win_y_low);
            win_y_high = std::min(img.rows, win_y_high);

            int mean_leftx = 0, mean_rightx = 0;
            int count_left = 0, count_right = 0;
            std::vector<Point> tmp_left, tmp_right;

            for (int r = win_y_low; r < win_y_high; r++) {
                for (int c = win_xleft_low; c < win_xleft_high; c++) {
                    if (img.at<uchar>(r, c) > 0) {
                        tmp_left.push_back(Point(r, c));
                        mean_leftx += c;
                        count_left++;
                    }
                }
                for (int c = win_xright_low; c < win_xright_high; c++) {
                    if (img.at<uchar>(r, c) > 0) {
                        tmp_right.push_back(Point(r, c));
                        mean_rightx += c;
                        count_right++;
                    }
                }
            }

            // Only add points if enough AND they align (low perpendicular dispersion)
            if (count_left >= minpix && perp_dispersion(tmp_left, count_left) <= max_disp) {
                left_points.insert(left_points.end(), tmp_left.begin(), tmp_left.end());
                leftx_current = mean_leftx / count_left;
                consec_bad_left = 0;
            } else {
                consec_bad_left++;
            }
            if (count_right >= minpix && perp_dispersion(tmp_right, count_right) <= max_disp) {
                right_points.insert(right_points.end(), tmp_right.begin(), tmp_right.end());
                rightx_current = mean_rightx / count_right;
                consec_bad_right = 0;
            } else {
                consec_bad_right++;
            }
            // >2 consecutive bad windows = noise, discard all collected points
            if (consec_bad_left > 2) left_points.clear();
            if (consec_bad_right > 2) right_points.clear();
        }
    }

    // ============================================================
    // Polynomial regression with RANSAC
    // Modified: outputs inlier_ratio + curvature validation (Mejora 4,7)
    // ============================================================
    bool regression_left() {
        int npts = (int)left_points.size();
        if (npts < ransac_min_points_) {
            left_inlier_ratio_ = 0.0f;
            return false;
        }
        // Reject blobs: points must form a line, not a mancha
        if (!points_form_line(left_points)) {
            left_inlier_ratio_ = 0.0f;
            return false;
        }
        bool ok = polyfit_ransac(left_points, polyleft, 150, 12.0, &left_inlier_ratio_);
        if (ok) {
            // Sanity check: bottom of image
            float bot_col = polyleft[0] + polyleft[1] * (PROC_HEIGHT - 1) +
                           polyleft[2] * (PROC_HEIGHT - 1) * (PROC_HEIGHT - 1);
            if (bot_col < -50 || bot_col > PROC_WIDTH + 50) {
                RCLCPP_INFO(this->get_logger(), "LEFT: rejected (bot_col=%.0f out of range)", bot_col);
                ok = false;
            }
        }
        // Curvature validation (Mejora 4)
        if (ok) {
            ok = validate_curvature(polyleft, "LEFT");
        }
        return ok;
    }

    bool regression_right() {
        int npts = (int)right_points.size();
        if (npts < ransac_min_points_) {
            right_inlier_ratio_ = 0.0f;
            return false;
        }
        // Reject blobs: points must form a line, not a mancha
        if (!points_form_line(right_points)) {
            right_inlier_ratio_ = 0.0f;
            return false;
        }
        bool ok = polyfit_ransac(right_points, polyright, 150, 12.0, &right_inlier_ratio_);
        if (ok) {
            float bot_col = polyright[0] + polyright[1] * (PROC_HEIGHT - 1) +
                           polyright[2] * (PROC_HEIGHT - 1) * (PROC_HEIGHT - 1);
            if (bot_col < -50 || bot_col > PROC_WIDTH + 50) {
                RCLCPP_INFO(this->get_logger(), "RIGHT: rejected (bot_col=%.0f out of range)", bot_col);
                ok = false;
            }
        }
        if (ok) {
            ok = validate_curvature(polyright, "RIGHT");
        }
        return ok;
    }

    bool linear_fit(const std::vector<Point>& points, float* coeffs) {
        if (points.size() < 2) return false;
        float sum_x = 0, sum_y = 0, sum_xy = 0, sum_xx = 0;
        int n = points.size();
        for (const auto& p : points) {
            float row = (float)p.x;
            float col = (float)p.y;
            sum_x += row; sum_y += col;
            sum_xy += row * col; sum_xx += row * row;
        }
        float denom = n * sum_xx - sum_x * sum_x;
        if (std::abs(denom) < 1e-6f) return false;
        coeffs[1] = (n * sum_xy - sum_x * sum_y) / denom;
        coeffs[0] = (sum_y - coeffs[1] * sum_x) / n;
        coeffs[2] = 0.0f;
        return true;
    }

    bool polyfit_ransac(const std::vector<Point>& points, float* coeffs,
                        int iterations, double threshold,
                        float* out_inlier_ratio = nullptr) {
        if (points.size() < 3) return false;

        // Subsample if too many points — keeps RANSAC fast on Jetson
        const int MAX_RANSAC_PTS = 500;
        const std::vector<Point>* pts_ptr = &points;
        std::vector<Point> sampled;
        if ((int)points.size() > MAX_RANSAC_PTS) {
            sampled.reserve(MAX_RANSAC_PTS);
            auto& gen = get_rng();
            std::uniform_int_distribution<> dis(0, (int)points.size() - 1);
            for (int i = 0; i < MAX_RANSAC_PTS; i++) {
                sampled.push_back(points[dis(gen)]);
            }
            pts_ptr = &sampled;
        }

        const auto& pts = *pts_ptr;
        int n = pts.size();
        std::vector<int> best_inliers;
        std::vector<int> current_inliers;
        current_inliers.reserve(n);
        bool found_model = false;

        auto& gen = get_rng();
        std::uniform_int_distribution<> dis(0, n - 1);

        // 80 iterations is sufficient (>99.9% chance with 50%+ inliers)
        int iters = std::min(iterations, 80);
        for (int k = 0; k < iters; ++k) {
            int i0 = dis(gen), i1 = dis(gen), i2 = dis(gen);
            if (i0 == i1 || i1 == i2 || i0 == i2) continue;

            Eigen::Matrix3f A;
            Eigen::Vector3f b;
            const Point* p3[3] = {&pts[i0], &pts[i1], &pts[i2]};
            for (int i = 0; i < 3; ++i) {
                float row = (float)p3[i]->x;
                A(i, 0) = 1.0f;
                A(i, 1) = row;
                A(i, 2) = row * row;
                b(i) = (float)p3[i]->y;
            }

            Eigen::Vector3f x = A.colPivHouseholderQr().solve(b);

            current_inliers.clear();
            for (int i = 0; i < n; ++i) {
                float row = (float)pts[i].x;
                float y_pred = x(0) + x(1) * row + x(2) * row * row;
                if (std::abs(pts[i].y - y_pred) < threshold) {
                    current_inliers.push_back(i);
                }
            }

            if (current_inliers.size() > best_inliers.size()) {
                best_inliers = current_inliers;
                found_model = true;
            }
        }

        if (!found_model || (int)best_inliers.size() < ransac_min_inliers_) return false;

        if (out_inlier_ratio) {
            *out_inlier_ratio = (float)best_inliers.size() / (float)n;
        }

        // Refit on all inliers
        Eigen::MatrixXf A_all(best_inliers.size(), 3);
        Eigen::VectorXf b_all(best_inliers.size());
        for (size_t i = 0; i < best_inliers.size(); ++i) {
            int idx = best_inliers[i];
            float row = (float)pts[idx].x;
            A_all(i, 0) = 1.0f;
            A_all(i, 1) = row;
            A_all(i, 2) = row * row;
            b_all(i) = (float)pts[idx].y;
        }

        Eigen::Vector3f final_coeffs = A_all.colPivHouseholderQr().solve(b_all);
        coeffs[0] = final_coeffs(0);
        coeffs[1] = final_coeffs(1);
        coeffs[2] = final_coeffs(2);

        return true;
    }

    // ============================================================
    // Curvature validation (Mejora 4)
    // ============================================================
    bool validate_curvature(float* coeffs, const char* side) {
        float second_deriv = 2.0f * coeffs[2];
        if (std::abs(second_deriv) > 1e-6f) {
            float mid_row = PROC_HEIGHT / 2.0f;
            float first_deriv = coeffs[1] + 2.0f * coeffs[2] * mid_row;
            float radius = std::pow(1.0f + first_deriv * first_deriv, 1.5f)
                          / std::abs(second_deriv);
            if (radius < max_curvature_radius_) {
                RCLCPP_INFO(this->get_logger(),
                    "%s: curvature rejected R=%.1f px < min %.1f",
                    side, radius, max_curvature_radius_);
                return false;
            }
        }
        return true;
    }

    // ============================================================
    // Temporal smoothing — EMA
    // ============================================================
    void smooth_polynomial(float* raw, float* smooth, bool& has_history) {
        float alpha = (float)smooth_alpha_;
        if (!has_history) {
            for (int i = 0; i < 3; i++) smooth[i] = raw[i];
            has_history = true;
        } else {
            for (int i = 0; i < 3; i++) {
                smooth[i] = alpha * raw[i] + (1.0f - alpha) * smooth[i];
            }
        }
    }

    // ============================================================
    // Calibration (Mejora 1A)
    // ============================================================
    void calibration_step(Mat& birdeye_binary) {
        // Measure width between histogram peaks
        int* peaks = Histogram(birdeye_binary);
        float width = (float)(peaks[1] - peaks[0]);
        if (width > 20 && width < PROC_WIDTH * 0.8f) {
            calib_widths_.push_back(width);
        }

        // Collect saturation values of detected pixels
        for (int r = PROC_HEIGHT / 2; r < PROC_HEIGHT; r += 4) {
            for (int c = 0; c < PROC_WIDTH; c += 4) {
                if (birdeye_binary.at<uchar>(r, c) > 0) {
                    float s = (float)birdeye_S_channel_.at<uchar>(r, c);
                    calib_sat_values_.push_back(s);
                    if (s > 40) {
                        calib_color_votes_++;
                    } else {
                        calib_white_votes_++;
                    }
                }
            }
        }

        calib_frame_count_++;
        if (calib_frame_count_ >= calib_frames_needed_) {
            finalize_calibration();
        }
    }

    void finalize_calibration() {
        // Lane width: median
        if (!calib_widths_.empty()) {
            std::sort(calib_widths_.begin(), calib_widths_.end());
            calibrated_lane_width_ = calib_widths_[calib_widths_.size() / 2];
            lane_width_px_ = (int)calibrated_lane_width_;
        }

        // Saturation threshold: mean + 2*std
        if (!calib_sat_values_.empty()) {
            float mean_s = 0, var_s = 0;
            for (float s : calib_sat_values_) mean_s += s;
            mean_s /= calib_sat_values_.size();
            for (float s : calib_sat_values_) var_s += (s - mean_s) * (s - mean_s);
            var_s = std::sqrt(var_s / calib_sat_values_.size());
            sat_max_white_ = (int)(mean_s + 2.0f * var_s);
            sat_max_white_ = std::clamp(sat_max_white_, 30, 120);
        }

        lines_are_white_ = (calib_white_votes_ > calib_color_votes_);
        calib_state_ = CalibState::RUNNING;

        RCLCPP_INFO(this->get_logger(),
            "CALIBRATION COMPLETE: lane_width=%d px, sat_max=%d, lines=%s",
            lane_width_px_, sat_max_white_, lines_are_white_ ? "white" : "colored");
    }

    // ============================================================
    // Lane state machine (Mejora 8)
    // ============================================================
    void update_lane_state(bool left_ok, bool right_ok) {
        LaneState prev_state = lane_state_;

        if (left_ok && right_ok) {
            if (prev_state == LaneState::NO_LINES ||
                prev_state == LaneState::ONE_LINE) {
                lane_state_ = LaneState::RECOVERING;
                frames_recovering_ = 0;
            } else if (prev_state == LaneState::RECOVERING) {
                frames_recovering_++;
                if (frames_recovering_ >= recovery_blend_frames_) {
                    lane_state_ = LaneState::BOTH_LINES;
                }
            } else {
                lane_state_ = LaneState::BOTH_LINES;
            }
            frames_no_lines_ = 0;

        } else if (left_ok || right_ok) {
            lane_state_ = LaneState::ONE_LINE;
            frames_no_lines_ = 0;

        } else {
            lane_state_ = LaneState::NO_LINES;
            frames_no_lines_++;
        }
    }

    void navigate_inertial(Mat &img) {
        float blend = std::min(1.0f,
            frames_no_lines_ * (float)inertial_straighten_rate_);

        // Keep last good steering — on curves we must keep turning
        // Only CTE decays (centering is unreliable without lines)
        float inertial_cte = last_cte_ * (1.0f - blend);
        float inertial_heading = last_heading_;
        float inertial_curvature = last_curvature_;

        // Publish inertial control_ref so Master continues the curve
        geometry_msgs::msg::Vector3 ref;
        ref.x = inertial_cte;
        ref.y = inertial_heading;
        ref.z = inertial_curvature;
        control_ref_pub_->publish(ref);

        // Red line: keep center_lines from draw_lanes_dim (matches green dots)
        // draw_lanes_dim already set center_lines from last known polynomials
        distance_center = center_cam - center_lines;

        // Legacy angle (for old interface) — keep last good angle
        angle = (int)std::clamp(last_good_angle_, 45.0f, 135.0f);

        // Visual indicators
        putText(img, "INERTIAL NAV", Point(10, img.rows - 20),
                FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 165, 255), 2);

        float fuel = 1.0f - (float)frames_no_lines_ / max_inertial_frames_;
        fuel = std::max(0.0f, fuel);
        int bar_width = (int)(fuel * 100);
        rectangle(img, Point(10, img.rows - 10),
                  Point(10 + bar_width, img.rows - 5),
                  Scalar(0, (int)(fuel * 255), (int)((1-fuel) * 255)), -1);
    }

    void blend_recovery(float new_angle, float new_distance) {
        float t = (float)frames_recovering_ / recovery_blend_frames_;
        t = t * t * (3.0f - 2.0f * t);  // Smoothstep

        angle = (int)(last_good_angle_ * (1.0f - t) + new_angle * t);
        distance_center = (int)(last_good_distance_ * (1.0f - t)
                              + new_distance * t);
    }

    // ============================================================
    // Adaptive lane width (Mejora 5)
    // ============================================================
    void update_adaptive_width(float* dl, float* dr, Mat &img) {
        float total_w = 0;
        float weights[] = {0.5f, 0.3f, 0.2f};
        float rows[] = {(float)(img.rows - 1), (float)(img.rows / 2), 0.0f};

        for (int i = 0; i < 3; i++) {
            float r = rows[i];
            float lc = dl[0] + dl[1]*r + dl[2]*r*r;
            float rc = dr[0] + dr[1]*r + dr[2]*r*r;
            total_w += (rc - lc) * weights[i];
        }

        if (!has_width_history_) {
            width_ema_ = total_w;
            has_width_history_ = true;
        } else {
            width_ema_ = 0.7f * total_w + 0.3f * width_ema_;
        }
    }

    float get_effective_width() {
        if (has_width_history_) return width_ema_;
        if (calibrated_lane_width_ > 0) return calibrated_lane_width_;
        return (float)lane_width_px_;
    }

    // ============================================================
    // Confidence computation (Mejora 7)
    // ============================================================
    float compute_confidence(bool left_ok, bool right_ok,
                              int n_left_pts, int n_right_pts) {
        float conf = 0.0f;

        // Factor 1: inlier ratio (40%)
        float ir = 0.0f;
        int count = 0;
        if (left_ok)  { ir += left_inlier_ratio_;  count++; }
        if (right_ok) { ir += right_inlier_ratio_; count++; }
        if (count > 0) ir /= count;
        conf += ir * 0.4f;

        // Factor 2: point count (30%)
        float pt_score = std::min(1.0f, (n_left_pts + n_right_pts) / 400.0f);
        conf += pt_score * 0.3f;

        // Factor 3: both detected (30%)
        conf += (left_ok && right_ok) ? 0.3f : 0.15f;

        // Multiply by state factor
        conf *= state_confidence_factor();

        return std::clamp(conf, 0.0f, 1.0f);
    }

    float state_confidence_factor() {
        switch (lane_state_) {
            case LaneState::BOTH_LINES:  return 1.0f;
            case LaneState::ONE_LINE:    return 0.7f;
            case LaneState::NO_LINES: {
                float fuel = 1.0f - (float)frames_no_lines_ / max_inertial_frames_;
                return std::max(0.1f, 0.5f * fuel);
            }
            case LaneState::RECOVERING: {
                float t = (float)frames_recovering_ / recovery_blend_frames_;
                return 0.5f + 0.5f * t;
            }
        }
        return 0.0f;
    }

    // ============================================================
    // Control reference publishing (Mejora 10)
    // ============================================================
    void publish_control_ref(float* dl, float* dr) {
        // CTE: cross-track error at bottom (near robot)
        float bot = PROC_HEIGHT - 1;
        float colL_bot = dl[0] + dl[1] * bot + dl[2] * bot * bot;
        float colR_bot = dr[0] + dr[1] * bot + dr[2] * bot * bot;
        float center_lines_bot = (colL_bot + colR_bot) / 2.0f;
        float half_width = (float)lane_width_px_ / 2.0f;
        float cte = ((float)center_cam - center_lines_bot) / half_width;
        cte = std::clamp(cte, -1.0f, 1.0f);

        // Heading error
        float row_near = PROC_HEIGHT - 1;
        float row_far  = PROC_HEIGHT * 0.15f;
        float center_near = 0.5f * (dl[0] + dl[1]*row_near + dl[2]*row_near*row_near
                                  + dr[0] + dr[1]*row_near + dr[2]*row_near*row_near);
        float center_far  = 0.5f * (dl[0] + dl[1]*row_far + dl[2]*row_far*row_far
                                  + dr[0] + dr[1]*row_far + dr[2]*row_far*row_far);
        float lane_dx = center_far - center_near;
        float lane_dy = row_far - row_near;
        float lane_angle = atan2f(lane_dx, -lane_dy);
        float heading_error = std::clamp(-lane_angle / 0.7854f, -1.0f, 1.0f);

        // Curvature anticipada (negated: positive curvature = turn right)
        float avg_p2 = 0.5f * (dl[2] + dr[2]);
        float curvature = std::clamp(-avg_p2 / 0.003f, -1.0f, 1.0f);

        // Save for inertial fallback — EMA smooths out noise jumps
        // Real curve: heading consistently changes → EMA follows
        // Noise: heading jumps one frame → EMA barely moves
        last_cte_ = cte;
        last_heading_ = 0.4f * heading_error + 0.6f * last_heading_;
        last_curvature_ = 0.4f * curvature + 0.6f * last_curvature_;

        geometry_msgs::msg::Vector3 ref;
        ref.x = cte;
        ref.y = heading_error;
        ref.z = curvature;
        control_ref_pub_->publish(ref);
    }

    // ============================================================
    // Draw helpers
    // ============================================================
    void draw_and_compute_steering(Mat &img, float* dl, float* dr,
                                    bool left_inferred, bool right_inferred) {
        float columnL, columnR, row;
        Scalar colorL = left_inferred  ? Scalar(255, 255, 0) : Scalar(0, 255, 0);
        Scalar colorR = right_inferred ? Scalar(255, 255, 0) : Scalar(0, 255, 0);

        for (row = img.rows - 1; row >= 0; row -= 4) {
            columnR = dr[0] + dr[1] * row + dr[2] * row * row;
            columnL = dl[0] + dl[1] * row + dl[2] * row * row;
            circle(img, cv::Point((int)columnR, (int)row), 2, colorR, 2);
            circle(img, cv::Point((int)columnL, (int)row), 2, colorL, 2);
        }

        center_lines = (int)((columnR + columnL) / 2);
        distance_center = center_cam - center_lines;

        if (distance_center == 0) {
            angle = 90;
        } else {
            float angle_to_mid_radian = atan2f((float)(img.rows - 1),
                                                (float)(center_lines - center_cam));
            angle = (int)(angle_to_mid_radian * 57.295779f);
            if (angle < 0) angle = -angle;
            if (angle > 90 && angle < 180) angle = 180 - angle;
        }
    }

    void draw_lanes_dim(Mat &img, float* dl, float* dr) {
        float columnL, columnR, row;
        for (row = img.rows - 1; row >= 0; row -= 4) {
            columnR = dr[0] + dr[1] * row + dr[2] * row * row;
            columnL = dl[0] + dl[1] * row + dl[2] * row * row;
            circle(img, cv::Point((int)columnR, (int)row), 2, Scalar(0, 150, 0), 2);
            circle(img, cv::Point((int)columnL, (int)row), 2, Scalar(0, 150, 0), 2);
        }
        center_lines = (int)((columnR + columnL) / 2);
    }

    // ============================================================
    // Draw lines and compute steering — with state machine
    // ============================================================
    void draw_lines(Mat &img) {
        // Save point counts before clearing
        int n_left_pts = (int)left_points.size();
        int n_right_pts = (int)right_points.size();

        bool find_line_right = regression_right();
        bool find_line_left = regression_left();

        // Diagnostics
        static int diag_counter = 0;
        if (++diag_counter % 30 == 0) {
            float lb = polyleft[0] + polyleft[1] * (PROC_HEIGHT-1) +
                      polyleft[2] * (PROC_HEIGHT-1)*(PROC_HEIGHT-1);
            float rb = polyright[0] + polyright[1] * (PROC_HEIGHT-1) +
                      polyright[2] * (PROC_HEIGHT-1)*(PROC_HEIGHT-1);
            RCLCPP_INFO(this->get_logger(),
                "[DIAG] L_pts=%d R_pts=%d L_ok=%d R_ok=%d L_bot=%.0f R_bot=%.0f",
                n_left_pts, n_right_pts, find_line_left, find_line_right, lb, rb);
        }

        // Sanity check: lines must not converge/cross at any height
        if (find_line_left && find_line_right) {
            bool lines_cross = false;
            for (int check_row : {img.rows - 1, img.rows / 2, img.rows / 4}) {
                float r = (float)check_row;
                float lx = polyleft[0] + polyleft[1] * r + polyleft[2] * r * r;
                float rx = polyright[0] + polyright[1] * r + polyright[2] * r * r;
                if (rx < lx + 10) {
                    lines_cross = true;
                    break;
                }
            }
            if (lines_cross) {
                // Reject the line without smooth history (recently reset = suspect),
                // or the one that changed more vs its smooth history
                bool reject_right;
                if (has_smooth_left_ && !has_smooth_right_) {
                    reject_right = true;  // RIGHT has no history, it's the suspect
                } else if (!has_smooth_left_ && has_smooth_right_) {
                    reject_right = false;  // LEFT has no history
                } else {
                    float dev_left = 0, dev_right = 0;
                    for (int i = 0; i < 3; i++) {
                        if (has_smooth_left_)
                            dev_left += std::abs(polyleft[i] - polyleft_smooth[i]);
                        if (has_smooth_right_)
                            dev_right += std::abs(polyright[i] - polyright_smooth[i]);
                    }
                    reject_right = (dev_right >= dev_left);
                }
                if (reject_right) {
                    RCLCPP_INFO(this->get_logger(), "CROSS: rejecting RIGHT");
                    find_line_right = false;
                    has_smooth_right_ = false;
                } else {
                    RCLCPP_INFO(this->get_logger(), "CROSS: rejecting LEFT");
                    find_line_left = false;
                    has_smooth_left_ = false;
                }
            }
        }

        // Jump rejection: if line base jumps too far from smoothed, reject it
        // But reset smooth after JUMP_REJECT_RESET consecutive rejections
        float max_jump = PROC_WIDTH * 0.25f;  // max 25% of image width per frame
        if (find_line_left && has_smooth_left_) {
            float y = (float)(img.rows - 1);
            float new_x = polyleft[0] + polyleft[1]*y + polyleft[2]*y*y;
            float old_x = polyleft_smooth[0] + polyleft_smooth[1]*y + polyleft_smooth[2]*y*y;
            if (std::abs(new_x - old_x) > max_jump) {
                jump_reject_left_++;
                if (jump_reject_left_ >= JUMP_REJECT_RESET) {
                    RCLCPP_INFO(this->get_logger(),
                        "JUMP reset LEFT smooth after %d rejects", jump_reject_left_);
                    has_smooth_left_ = false;
                    jump_reject_left_ = 0;
                } else {
                    find_line_left = false;
                }
            } else {
                jump_reject_left_ = 0;
            }
        }
        if (find_line_right && has_smooth_right_) {
            float y = (float)(img.rows - 1);
            float new_x = polyright[0] + polyright[1]*y + polyright[2]*y*y;
            float old_x = polyright_smooth[0] + polyright_smooth[1]*y + polyright_smooth[2]*y*y;
            if (std::abs(new_x - old_x) > max_jump) {
                jump_reject_right_++;
                if (jump_reject_right_ >= JUMP_REJECT_RESET) {
                    RCLCPP_INFO(this->get_logger(),
                        "JUMP reset RIGHT smooth after %d rejects", jump_reject_right_);
                    has_smooth_right_ = false;
                    jump_reject_right_ = 0;
                } else {
                    find_line_right = false;
                }
            } else {
                jump_reject_right_ = 0;
            }
        }

        // Temporal smoothing
        if (find_line_left)
            smooth_polynomial(polyleft, polyleft_smooth, has_smooth_left_);
        if (find_line_right)
            smooth_polynomial(polyright, polyright_smooth, has_smooth_right_);

        // Update lane state machine (Mejora 8)
        update_lane_state(find_line_left, find_line_right);

        // Update detection for locate_lanes
        detected = (lane_state_ == LaneState::BOTH_LINES ||
                    lane_state_ == LaneState::RECOVERING);
        if (detected) frames_since_detection_ = 0;
        else frames_since_detection_++;

        // Track angle rate before modifying angle (smoothed EMA)
        angle_rate_ = (float)angle - prev_angle_;
        angle_rate_smooth_ = 0.3f * angle_rate_ + 0.7f * angle_rate_smooth_;
        prev_angle_ = (float)angle;

        // Clear points and set center
        right_points.clear();
        left_points.clear();
        center_cam = img.cols / 2 + center_offset_px_;

        // Choose smoothed or last polynomials
        float* draw_left  = has_smooth_left_  ? polyleft_smooth  : polyleft_last;
        float* draw_right = has_smooth_right_ ? polyright_smooth : polyright_last;

        // Final crossing guard: if drawn lines converge anywhere, kill the right
        for (int cr : {PROC_HEIGHT - 1, PROC_HEIGHT / 2, PROC_HEIGHT / 4, 0}) {
            float r = (float)cr;
            float lx = draw_left[0] + draw_left[1]*r + draw_left[2]*r*r;
            float rx = draw_right[0] + draw_right[1]*r + draw_right[2]*r*r;
            if (rx < lx + 10) {
                has_smooth_right_ = false;
                find_line_right = false;
                draw_right = draw_left;  // fallback: infer from left
                // Shift right by lane width
                static float inferred_r[3];
                inferred_r[0] = draw_left[0] + lane_width_px_;
                inferred_r[1] = draw_left[1];
                inferred_r[2] = draw_left[2];
                draw_right = inferred_r;
                break;
            }
        }

        // State-dependent processing
        float inferred_left[3], inferred_right[3];
        bool left_inferred = false, right_inferred = false;
        bool have_valid_polys = false;

        switch (lane_state_) {
            case LaneState::BOTH_LINES: {
                // Adaptive width (Mejora 5) — track live width
                update_adaptive_width(draw_left, draw_right, img);
                // Only save when user presses calibrate button
                if (save_lane_width_requested_ && has_width_history_) {
                    lane_width_px_ = (int)width_ema_;
                    calibrated_lane_width_ = width_ema_;
                    save_lane_width_requested_ = false;
                    RCLCPP_INFO(this->get_logger(),
                        "LANE WIDTH CALIBRATED: %d px", lane_width_px_);
                }
                // Draw and compute steering
                draw_and_compute_steering(img, draw_left, draw_right, false, false);
                // Save as last good
                last_good_angle_ = (float)angle;
                last_good_distance_ = (float)distance_center;
                last_center_lines_ = center_lines;
                have_valid_polys = true;
                break;
            }

            case LaneState::ONE_LINE: {
                float ew = get_effective_width();
                if (find_line_left && !find_line_right) {
                    inferred_right[0] = draw_left[0] + ew;
                    inferred_right[1] = draw_left[1];
                    inferred_right[2] = draw_left[2];
                    draw_right = inferred_right;
                    right_inferred = true;
                    smooth_polynomial(inferred_right, polyright_smooth, has_smooth_right_);
                } else if (find_line_right && !find_line_left) {
                    inferred_left[0] = draw_right[0] - ew;
                    inferred_left[1] = draw_right[1];
                    inferred_left[2] = draw_right[2];
                    draw_left = inferred_left;
                    left_inferred = true;
                    smooth_polynomial(inferred_left, polyleft_smooth, has_smooth_left_);
                }
                draw_and_compute_steering(img, draw_left, draw_right,
                                          left_inferred, right_inferred);
                last_good_angle_ = (float)angle;
                last_good_distance_ = (float)distance_center;
                last_center_lines_ = center_lines;
                have_valid_polys = true;
                break;
            }

            case LaneState::NO_LINES: {
                draw_lanes_dim(img, polyleft_last, polyright_last);
                navigate_inertial(img);
                have_valid_polys = false;
                break;
            }

            case LaneState::RECOVERING: {
                // Both lines detected during recovery — draw normally then blend
                draw_and_compute_steering(img, draw_left, draw_right, false, false);
                float new_angle = (float)angle;
                float new_dist = (float)distance_center;
                blend_recovery(new_angle, new_dist);
                have_valid_polys = true;
                break;
            }
        }

        // Navigation vector: draw midline of both polynomials (follows curve)
        {
            float prev_cx = -1, prev_row = -1;
            for (float r = img.rows - 1; r >= 0; r -= 4) {
                float cl = draw_left[0] + draw_left[1]*r + draw_left[2]*r*r;
                float cr = draw_right[0] + draw_right[1]*r + draw_right[2]*r*r;
                float cx = (cl + cr) / 2.0f;
                if (prev_cx >= 0) {
                    line(img, Point((int)prev_cx, (int)prev_row),
                         Point((int)cx, (int)r), Scalar(0, 0, 255), 2);
                }
                prev_cx = cx;
                prev_row = r;
            }
            // Arrow tip at the far end to show direction
            if (prev_cx >= 0) {
                float r1 = img.rows * 0.2f;
                float r2 = img.rows * 0.1f;
                float cx1 = (draw_left[0]+draw_left[1]*r1+draw_left[2]*r1*r1
                           + draw_right[0]+draw_right[1]*r1+draw_right[2]*r1*r1) / 2.0f;
                float cx2 = (draw_left[0]+draw_left[1]*r2+draw_left[2]*r2*r2
                           + draw_right[0]+draw_right[1]*r2+draw_right[2]*r2*r2) / 2.0f;
                arrowedLine(img, Point((int)cx1, (int)r1),
                            Point((int)cx2, (int)r2), Scalar(0, 0, 255), 2, 8, 0, 0.3);
            }
        }

        // Save last polynomials
        for (int k = 0; k < 3; k++) {
            polyleft_last[k] = draw_left[k];
            polyright_last[k] = draw_right[k];
        }

        // Publish control reference (Mejora 10)
        // NO_LINES publishes from navigate_inertial; others from here
        if (have_valid_polys) {
            publish_control_ref(draw_left, draw_right);
        } else if (lane_state_ != LaneState::NO_LINES) {
            geometry_msgs::msg::Vector3 ref;
            ref.x = 0.0; ref.y = 0.0; ref.z = 0.0;
            control_ref_pub_->publish(ref);
        }

        // Auto-labeling: save bird-eye image + mask from real polynomials
        if (auto_label_enabled_ && have_valid_polys &&
            (lane_state_ == LaneState::BOTH_LINES || lane_state_ == LaneState::ONE_LINE)) {
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - auto_label_last_save_).count();
            if (elapsed >= 1.0) {
                save_auto_label(draw_left, draw_right);
                auto_label_last_save_ = now;
            }
        }

        // Publish confidence (Mejora 7)
        last_confidence_ = compute_confidence(find_line_left, find_line_right,
                                               n_left_pts, n_right_pts);
        std_msgs::msg::Float32 conf_msg;
        conf_msg.data = last_confidence_;
        confidence_pub_->publish(conf_msg);

        // Publish lane state (Mejora 8)
        std_msgs::msg::UInt8 state_msg;
        state_msg.data = static_cast<uint8_t>(lane_state_);
        lane_state_pub_->publish(state_msg);
    }

    // ============================================================
    // Auto-labeling: save bird-eye image + segmentation mask
    // Uses the REAL smoothed polynomials from the classical detector
    // ============================================================
    void save_auto_label(float* poly_left, float* poly_right) {
        if (birdeye_L_clahe_.empty()) return;

        static bool dirs_created = false;
        if (!dirs_created) {
            std::string cmd = "mkdir -p " + auto_label_dir_ + "/images " +
                              auto_label_dir_ + "/masks";
            system(cmd.c_str());
            // Count existing files to continue numbering
            std::string img_dir = auto_label_dir_ + "/images";
            auto dir = opendir(img_dir.c_str());
            if (dir) {
                while (readdir(dir)) auto_label_count_++;
                closedir(dir);
                auto_label_count_ -= 2;  // . and ..
                if (auto_label_count_ < 0) auto_label_count_ = 0;
            }
            dirs_created = true;
        }

        const int NET_SIZE = 128;

        // Resize bird-eye L channel to network size
        Mat img_net;
        cv::resize(birdeye_L_clahe_, img_net, Size(NET_SIZE, NET_SIZE));

        // Generate mask from polynomials at full res, then resize
        Mat mask_full = Mat::zeros(PROC_HEIGHT, PROC_WIDTH, CV_8UC1);
        for (int row = 0; row < PROC_HEIGHT; row++) {
            float r = (float)row;
            int lc = (int)(poly_left[0] + poly_left[1] * r + poly_left[2] * r * r);
            int rc = (int)(poly_right[0] + poly_right[1] * r + poly_right[2] * r * r);
            // Draw left line (class 1), 3px wide
            for (int dx = -3; dx <= 3; dx++) {
                int c = lc + dx;
                if (c >= 0 && c < PROC_WIDTH) mask_full.at<uchar>(row, c) = 1;
            }
            // Draw right line (class 2), 3px wide
            for (int dx = -3; dx <= 3; dx++) {
                int c = rc + dx;
                if (c >= 0 && c < PROC_WIDTH) mask_full.at<uchar>(row, c) = 2;
            }
        }

        Mat mask_net;
        cv::resize(mask_full, mask_net, Size(NET_SIZE, NET_SIZE), 0, 0, INTER_NEAREST);

        // Save
        char fname[64];
        snprintf(fname, sizeof(fname), "frame_%06d.png", auto_label_count_);
        cv::imwrite(auto_label_dir_ + "/images/" + fname, img_net);
        cv::imwrite(auto_label_dir_ + "/masks/" + fname, mask_net);
        auto_label_count_++;

        if (auto_label_count_ % 50 == 0) {
            RCLCPP_INFO(this->get_logger(), "Auto-label: %d frames saved", auto_label_count_);
        }
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<LineDetection>());
    rclcpp::shutdown();
    return 0;
}
