#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>
#include <deque>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/int16.hpp>
#include <std_msgs/msg/int8.hpp>
#include <image_transport/image_transport.hpp>
#include <cv_bridge/cv_bridge.h>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>

#include "unet_engine.hpp"

using std::placeholders::_1;

// Processing dimensions
constexpr int PROC_WIDTH = 320;
constexpr int PROC_HEIGHT = 240;
constexpr int POLY_DEGREE = 2;

// Lane state enum
enum LaneState {
    BOTH_LINES = 0,
    ONE_LINE = 1,
    NO_LINES = 2,
    RECOVERING = 3
};

// Polynomial coefficients: col = a + b*row + c*row^2
struct Polynomial {
    double coef[POLY_DEGREE + 1];
};

class ImageSubscriber : public rclcpp::Node {
public:
    ImageSubscriber() : Node("line_detection") {
        // Declare parameters — names match classical image_subscriber.cpp
        declare_parameter<std::string>("engine_path", "/home/jetson/lane_model/unet_v43_lane_fp16.engine");
        declare_parameter<bool>("processing_enabled", false);
        declare_parameter<bool>("enable_web_view", true);
        declare_parameter<bool>("headless", true);
        declare_parameter<int>("lane_width_px", 235);
        declare_parameter<double>("smooth_alpha", 0.6);
        declare_parameter<double>("max_poly_jump", 50.0);
        declare_parameter<double>("min_confidence_threshold", 0.3);
        declare_parameter<double>("inferred_line_confidence_penalty", 0.6);
        declare_parameter<double>("blend_recovery_factor", 0.8);
        declare_parameter<int>("recovery_blend_frames", 10);
        declare_parameter<double>("one_line_survival_frames", 15);
        declare_parameter<double>("confidence_ema_alpha", 0.9);
        declare_parameter<int>("max_inertial_frames", 20);
        declare_parameter<double>("inertial_straighten_rate", 0.005);
        // Bird-eye perspective parameters (same defaults as classical)
        declare_parameter<int>("persp_top_left_pct", 16);
        declare_parameter<int>("persp_top_right_pct", 84);
        declare_parameter<int>("persp_top_y_pct", 80);
        declare_parameter<int>("persp_bot_left_pct", 0);
        declare_parameter<int>("persp_bot_right_pct", 100);
        declare_parameter<int>("persp_bot_y_pct", 95);

        get_parameter("engine_path", engine_path_);
        processing_enabled_ = get_parameter("processing_enabled").as_bool();
        publish_debug_image_ = get_parameter("enable_web_view").as_bool();
        get_parameter("lane_width_px", lane_width_px_);
        get_parameter("smooth_alpha", poly_smooth_factor_);
        get_parameter("max_poly_jump", max_poly_jump_);
        get_parameter("min_confidence_threshold", min_confidence_threshold_);
        get_parameter("inferred_line_confidence_penalty", inferred_line_confidence_penalty_);
        get_parameter("blend_recovery_factor", blend_recovery_factor_);
        max_recovery_frames_ = get_parameter("recovery_blend_frames").as_int();
        get_parameter("one_line_survival_frames", one_line_survival_frames_);
        get_parameter("confidence_ema_alpha", confidence_ema_alpha_);
        max_inertial_frames_ = get_parameter("max_inertial_frames").as_int();
        inertial_straighten_rate_ = get_parameter("inertial_straighten_rate").as_double();
        get_parameter("persp_top_left_pct", persp_top_left_pct_);
        get_parameter("persp_top_right_pct", persp_top_right_pct_);
        get_parameter("persp_top_y_pct", persp_top_y_pct_);
        get_parameter("persp_bot_left_pct", persp_bot_left_pct_);
        get_parameter("persp_bot_right_pct", persp_bot_right_pct_);
        get_parameter("persp_bot_y_pct", persp_bot_y_pct_);

        // Load TensorRT engine
        try {
            unet_engine_.load(engine_path_);
            clahe_ = cv::createCLAHE(3.0, cv::Size(8, 8));
            RCLCPP_INFO(get_logger(), "U-Net engine loaded from: %s", engine_path_.c_str());
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "Failed to load U-Net engine: %s", e.what());
            throw;
        }

        // Initialize subscribers
        rmw_qos_profile_t custom_qos = rmw_qos_profile_sensor_data;
        auto qos = rclcpp::QoS(rclcpp::QoSInitialization(custom_qos.history, 1), custom_qos);

        subscription_ = create_subscription<sensor_msgs::msg::Image>(
            "/ascamera_hp60c/camera_publisher/rgb0/image",
            qos,
            std::bind(&ImageSubscriber::LineDetectionCb, this, _1)
        );

        fps_subscription_ = create_subscription<std_msgs::msg::Float32>(
            "/fps",
            rclcpp::SensorDataQoS(),
            std::bind(&ImageSubscriber::FPS_subscriber, this, _1)
        );

        // Initialize publishers
        control_ref_pub_ = create_publisher<geometry_msgs::msg::Vector3>(
            "/lane_detection/control_ref", 10
        );
        lane_state_pub_ = create_publisher<std_msgs::msg::UInt8>(
            "/lane_detection/lane_state", 10
        );
        confidence_pub_ = create_publisher<std_msgs::msg::Float32>(
            "/lane_detection/confidence", 10
        );
        distance_center_pub_ = create_publisher<std_msgs::msg::Int16>(
            "/distance_center_line", 10
        );
        angle_line_pub_ = create_publisher<std_msgs::msg::UInt8>(
            "/angle_line_now", 10
        );
        // Recovery: -1 = ghost LEFT (steer right), 0 = none, +1 = ghost RIGHT (steer left)
        recovery_pub_ = create_publisher<std_msgs::msg::Int8>(
            "/lane_detection/recovery_side", 10
        );
        debug_image_pub_ = image_transport::create_publisher(this, "/lane_detection/debug_image");

        // Parameter callback
        on_set_parameters_callback_ = add_on_set_parameters_callback(
            std::bind(&ImageSubscriber::on_parameter_change, this, _1)
        );

        // Initialize state (same as classical: start as BOTH_LINES)
        lane_state_ = BOTH_LINES;
        prev_lane_state_ = BOTH_LINES;
        recovery_frame_count_ = 0;
        one_line_frame_count_ = 0;
        confidence_ = 0.0;
        ema_confidence_ = 0.0;
        inferred_left_ = false;
        inferred_right_ = false;
        dl_left_ok_ = false;
        dl_right_ok_ = false;
        dl_left_conf_ = 0.0f;
        dl_right_conf_ = 0.0f;
        n_left_pts_ = 0;
        n_right_pts_ = 0;
        current_fps_ = 0.0;
        inertial_frames_ = 0;
        last_cte_ = 0.0f;
        last_heading_ = 0.0f;
        last_curvature_ = 0.0f;
        center_cam = PROC_WIDTH / 2;
        center_lines = PROC_WIDTH / 2;
        distance_center = 0;
        angle = 90;
        last_good_angle_ = 90.0f;
        last_good_distance_ = 0.0f;

        // Initialize polynomials
        for (int i = 0; i <= POLY_DEGREE; i++) {
            polyleft[i] = 0.0;
            polyright[i] = 0.0;
            prev_polyleft[i] = 0.0;
            prev_polyright[i] = 0.0;
            smooth_polyleft[i] = 0.0;
            smooth_polyright[i] = 0.0;
        }

        // Smooth buffers — use deque (queue has no clear())
        smooth_left_deque_.clear();
        smooth_right_deque_.clear();

        // Bird-eye transform matrices (for debug visualization)
        init_birdeye_transform();

        start_time_ = std::chrono::high_resolution_clock::now();
        last_frame_time_ = std::chrono::steady_clock::now();
        watchdog_recovering_ = false;
        inertial_active_ = false;
        master_stopped_for_recovery_ = false;

        // Inertial timer: 100ms (10Hz) — publishes last steering when camera drops
        inertial_timer_ = create_wall_timer(
            std::chrono::milliseconds(100),
            std::bind(&ImageSubscriber::inertial_tick, this)
        );

        // Camera watchdog: checks every 1s, restarts camera if no frame for 3s
        watchdog_timer_ = create_wall_timer(
            std::chrono::seconds(1),
            std::bind(&ImageSubscriber::watchdog_check, this)
        );
        RCLCPP_INFO(get_logger(), "Camera watchdog + inertial fallback enabled");
    }

    ~ImageSubscriber() {
        processing_enabled_ = false;
        RCLCPP_INFO(get_logger(), "Shutting down — processing disabled");
    }

private:
    // TensorRT engine
    UNetEngine unet_engine_;
    std::string engine_path_;
    cv::Ptr<cv::CLAHE> clahe_;
    cv::Mat last_proc_frame_;  // original camera view for debug visualization

    // ROS subscriptions and publishers
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr fps_subscription_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3>::SharedPtr control_ref_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr lane_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr confidence_pub_;
    rclcpp::Publisher<std_msgs::msg::Int16>::SharedPtr distance_center_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr angle_line_pub_;
    rclcpp::Publisher<std_msgs::msg::Int8>::SharedPtr recovery_pub_;
    std::deque<int> recovery_hist_;     // temporal buffer for majority vote
    int recovery_hold_side_ = 0;        // currently held recovery direction
    int recovery_hold_frames_ = 0;      // frames left holding recovery
    image_transport::Publisher debug_image_pub_;

    // Parameters (names match classical image_subscriber.cpp)
    bool processing_enabled_;
    int lane_width_px_;
    double poly_smooth_factor_;    // classical: smooth_alpha
    double max_poly_jump_;
    double min_confidence_threshold_;
    bool publish_debug_image_;     // classical: enable_web_view
    double inferred_line_confidence_penalty_;
    double blend_recovery_factor_;
    int max_recovery_frames_;      // classical: recovery_blend_frames
    double one_line_survival_frames_;
    double confidence_ema_alpha_;
    int max_inertial_frames_;
    double inertial_straighten_rate_;

    // Lane state tracking
    LaneState lane_state_;
    LaneState prev_lane_state_;
    int recovery_frame_count_;
    int one_line_frame_count_;

    // Polynomial coefficients (col = a + b*row + c*row^2)
    double polyleft[POLY_DEGREE + 1];
    double polyright[POLY_DEGREE + 1];
    double prev_polyleft[POLY_DEGREE + 1];
    double prev_polyright[POLY_DEGREE + 1];
    double smooth_polyleft[POLY_DEGREE + 1];
    double smooth_polyright[POLY_DEGREE + 1];
    double inferred_polyleft[POLY_DEGREE + 1];
    double inferred_polyright[POLY_DEGREE + 1];

    // ImageTransport for debug image publishing
    // image_transport used via static create_publisher()

    // Smoothing deques (std::queue has no clear())
    std::deque<std::vector<double>> smooth_left_deque_;
    std::deque<std::vector<double>> smooth_right_deque_;

    // DL detection results
    bool dl_left_ok_;
    bool dl_right_ok_;
    float dl_left_conf_;
    float dl_right_conf_;
    int n_left_pts_;
    int n_right_pts_;
    bool inferred_left_;
    bool inferred_right_;

    // Inertial navigation state
    int inertial_frames_;
    float last_cte_;
    float last_heading_;
    float last_curvature_;

    // Legacy steering variables (AVIM backward compatibility)
    int center_cam;
    int center_lines;
    int distance_center;
    int angle;
    float last_good_angle_;
    float last_good_distance_;

    // Confidence tracking
    double confidence_;
    double ema_confidence_;

    // Frame throttle (same as classical — prevents DDS/USB backpressure)
    std::atomic<bool> processing_busy_{false};

    // Camera watchdog + inertial fallback
    rclcpp::TimerBase::SharedPtr watchdog_timer_;
    rclcpp::TimerBase::SharedPtr inertial_timer_;
    std::chrono::steady_clock::time_point last_frame_time_;
    std::chrono::steady_clock::time_point watchdog_recovery_start_;
    bool watchdog_recovering_;
    bool inertial_active_;
    bool master_stopped_for_recovery_;

    // FPS tracking
    double current_fps_;
    std::chrono::high_resolution_clock::time_point start_time_;
    std::chrono::high_resolution_clock::time_point end_time_;

    // Bird-eye perspective (same parameters as APEX)
    int persp_top_left_pct_;
    int persp_top_right_pct_;
    int persp_top_y_pct_;
    int persp_bot_left_pct_;
    int persp_bot_right_pct_;
    int persp_bot_y_pct_;
    cv::Mat persp_matrix_;       // perspective → bird-eye
    cv::Mat persp_matrix_inv_;   // bird-eye → perspective

    // Parameter callback
    OnSetParametersCallbackHandle::SharedPtr on_set_parameters_callback_;

    // ========== Inertial Fallback (frame dropout) ==========
    // Strategy: <2s → keep driving with last steering (covers Level 1 / jitter)
    //           >2s → STOP robot, let watchdog recover, resume when camera returns
    void inertial_tick() {
        if (!processing_enabled_) return;

        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - last_frame_time_).count();

        // If frames are arriving normally, do nothing
        if (elapsed_ms < 500) {
            if (inertial_active_) {
                RCLCPP_INFO(get_logger(), "Camera recovered — exiting inertial mode");
                inertial_active_ = false;
                inertial_frames_ = 0;
                // Re-enable master if we stopped it
                if (master_stopped_for_recovery_) {
                    RCLCPP_INFO(get_logger(), "Re-enabling master — resuming driving");
                    std::system("ros2 param set /master_control enabled true > /dev/null 2>&1 &");
                    master_stopped_for_recovery_ = false;
                }
            }
            return;
        }

        // No frames for 500ms+ → inertial navigation
        if (!inertial_active_) {
            RCLCPP_WARN(get_logger(), "Frame dropout — entering inertial navigation");
            inertial_active_ = true;
            inertial_frames_ = 0;
        }

        inertial_frames_++;

        // Phase 1 (<2s): keep driving with last steering values
        if (inertial_frames_ <= max_inertial_frames_) {
            float blend = std::min(1.0f,
                (float)inertial_frames_ * (float)inertial_straighten_rate_);

            geometry_msgs::msg::Vector3 ref;
            ref.x = last_cte_ * (1.0f - blend);    // CTE decays
            ref.y = last_heading_;                   // heading preserved
            ref.z = last_curvature_;                 // curvature preserved
            control_ref_pub_->publish(ref);

            std_msgs::msg::Float32 conf_msg;
            conf_msg.data = std::max(0.0f, (float)ema_confidence_ * (1.0f - blend));
            confidence_pub_->publish(conf_msg);

            std_msgs::msg::UInt8 state_msg;
            state_msg.data = RECOVERING;
            lane_state_pub_->publish(state_msg);
            return;
        }

        // Phase 2 (>2s): stop robot — recovery is handling it
        if (!master_stopped_for_recovery_) {
            RCLCPP_WARN(get_logger(), "Dropout > 2s — stopping robot for safe recovery");
            std::system("ros2 param set /master_control enabled false > /dev/null 2>&1 &");
            master_stopped_for_recovery_ = true;
        }
    }

    // ========== Camera Watchdog ==========
    void watchdog_check() {
        if (!processing_enabled_) return;

        auto now = std::chrono::steady_clock::now();
        auto no_frame_secs = std::chrono::duration_cast<std::chrono::seconds>(
            now - last_frame_time_).count();

        // If recovering, check if recovery failed (>15s) and retry
        if (watchdog_recovering_) {
            auto recovery_secs = std::chrono::duration_cast<std::chrono::seconds>(
                now - watchdog_recovery_start_).count();
            if (recovery_secs > 10) {
                RCLCPP_ERROR(get_logger(),
                    "WATCHDOG: Recovery failed after %lds, retrying", recovery_secs);
                watchdog_recovering_ = false;  // allow retry
            } else {
                return;
            }
        }

        if (no_frame_secs < 2) return;

        watchdog_recovering_ = true;
        watchdog_recovery_start_ = now;
        RCLCPP_WARN(get_logger(), "WATCHDOG: No frame for %lds — launching recovery", no_frame_secs);

        std::system("nohup /home/jetson/camera_recovery.sh >> /tmp/camera_recovery.log 2>&1 &");

        RCLCPP_WARN(get_logger(), "WATCHDOG: Recovery script launched in background");
    }

    // ========== U-Net Detection ==========
    void dl_detect(const cv::Mat& proc_birdeye) {
        try {
            // Bird-eye → HLS L channel → CLAHE (same as classical detector)
            cv::Mat hls, L, L_clahe;
            cv::cvtColor(proc_birdeye, hls, cv::COLOR_BGR2HLS);
            std::vector<cv::Mat> channels;
            cv::split(hls, channels);
            L = channels[1];
            clahe_->apply(L, L_clahe);

            // Resize to U-Net input size
            cv::Mat net_input;
            cv::resize(L_clahe, net_input, cv::Size(UNET_SIZE, UNET_SIZE));

            // Run U-Net inference → polynomials in PROC_WIDTH x PROC_HEIGHT space
            auto poly = unet_engine_.detect(net_input, PROC_WIDTH, PROC_HEIGHT);

            // Extract detection flags
            dl_left_ok_ = poly.left_ok;
            dl_right_ok_ = poly.right_ok;
            dl_left_conf_ = poly.left_ok ? 0.9f : 0.0f;
            dl_right_conf_ = poly.right_ok ? 0.9f : 0.0f;
            n_left_pts_ = poly.left_points;
            n_right_pts_ = poly.right_points;

            // Recovery signal: if either lane had significant outlier
            // contamination, publish the side that needs correction.
            // Combine: if both agree → use that; if one non-zero → use it;
            // if they disagree → prefer the side with more raw points.
            int rec = 0;
            if (poly.left_recovery_side != 0 && poly.right_recovery_side != 0) {
                rec = (poly.left_points >= poly.right_points)
                      ? poly.left_recovery_side : poly.right_recovery_side;
            } else if (poly.left_recovery_side != 0) {
                rec = poly.left_recovery_side;
            } else if (poly.right_recovery_side != 0) {
                rec = poly.right_recovery_side;
            }
            // Temporal filter with persistence: 2-of-last-4 triggers the
            // recovery hold; once triggered, hold for ~10 frames (~2s)
            // before releasing. Prevents flicker cancellation and gives
            // the controller time to steer away from the ghost.
            recovery_hist_.push_back(rec);
            if (recovery_hist_.size() > 4) recovery_hist_.pop_front();
            int cnt_pos = 0, cnt_neg = 0;
            for (int v : recovery_hist_) {
                if (v > 0) cnt_pos++;
                else if (v < 0) cnt_neg++;
            }
            if (cnt_pos >= 2) {
                recovery_hold_side_ = +1;
                recovery_hold_frames_ = 4;
            } else if (cnt_neg >= 2) {
                recovery_hold_side_ = -1;
                recovery_hold_frames_ = 4;
            } else if (recovery_hold_frames_ > 0) {
                recovery_hold_frames_--;
                if (recovery_hold_frames_ == 0) recovery_hold_side_ = 0;
            }

            std_msgs::msg::Int8 rec_msg;
            rec_msg.data = static_cast<int8_t>(recovery_hold_side_);
            recovery_pub_->publish(rec_msg);
            if (rec != 0 || recovery_hold_side_ != 0) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 500,
                    "RECOVERY raw=%+d hold=%+d frames=%d (pos=%d neg=%d/4)",
                    rec, recovery_hold_side_, recovery_hold_frames_,
                    cnt_pos, cnt_neg);
            }

            // Copy polynomial coefficients (float → double)
            if (poly.left_ok) {
                for (int i = 0; i <= POLY_DEGREE; i++)
                    polyleft[i] = (double)poly.left[i];
            }
            if (poly.right_ok) {
                for (int i = 0; i <= POLY_DEGREE; i++)
                    polyright[i] = (double)poly.right[i];
            }
        } catch (const std::exception& e) {
            RCLCPP_WARN(get_logger(), "U-Net detection failed: %s", e.what());
            dl_left_ok_ = false;
            dl_right_ok_ = false;
            n_left_pts_ = 0;
            n_right_pts_ = 0;
        }
    }

    // ========== Main Detection Callback ==========
    void LineDetectionCb(const sensor_msgs::msg::Image::SharedPtr msg) {
        last_frame_time_ = std::chrono::steady_clock::now();
        watchdog_recovering_ = false;
        if (!processing_enabled_) return;
        if (processing_busy_) return;
        processing_busy_ = true;
        set_start_time();

        try {
            auto frame = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8)->image;

            // Resize to processing size
            cv::Mat proc_frame;
            cv::resize(frame, proc_frame, cv::Size(PROC_WIDTH, PROC_HEIGHT));
            last_proc_frame_ = proc_frame.clone();  // save for debug visualization

            // Bird-eye transform (same as classical detector)
            cv::Mat birdeye;
            cv::warpPerspective(proc_frame, birdeye, persp_matrix_,
                                cv::Size(PROC_WIDTH, PROC_HEIGHT));

            // Run U-Net on bird-eye image
            dl_detect(birdeye);

            // Process detections through the existing state machine
            draw_lines(last_proc_frame_);

            set_end_time();
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(get_logger(), "cv_bridge exception: %s", e.what());
        }
        processing_busy_ = false;
    }

    // ========== Draw Lines State Machine (KEPT FROM ORIGINAL) ==========
    void draw_lines(const cv::Mat& frame) {
        inferred_left_ = false;
        inferred_right_ = false;

        bool find_line_left = dl_left_ok_;
        bool find_line_right = dl_right_ok_;

        // Validate curvatures
        if (find_line_left) {
            if (!validate_curvature(polyleft, prev_polyleft)) {
                find_line_left = false;
            }
        }
        if (find_line_right) {
            if (!validate_curvature(polyright, prev_polyright)) {
                find_line_right = false;
            }
        }

        // Crossing guard: 3-point check + smart rejection (same as classical)
        if (find_line_left && find_line_right) {
            bool lines_cross = false;
            for (int check_row : {PROC_HEIGHT - 1, PROC_HEIGHT / 2, PROC_HEIGHT / 4}) {
                double r = (double)check_row;
                double lx = polyleft[0] + polyleft[1] * r + polyleft[2] * r * r;
                double rx = polyright[0] + polyright[1] * r + polyright[2] * r * r;
                if (rx < lx + 10) {
                    lines_cross = true;
                    break;
                }
            }
            if (lines_cross) {
                // Reject the line that deviated more from its smooth history
                double dev_left = 0, dev_right = 0;
                for (int i = 0; i <= POLY_DEGREE; i++) {
                    dev_left += std::abs(polyleft[i] - smooth_polyleft[i]);
                    dev_right += std::abs(polyright[i] - smooth_polyright[i]);
                }
                if (dev_right >= dev_left) {
                    find_line_right = false;
                } else {
                    find_line_left = false;
                }
            }
        }

        // Update state
        prev_lane_state_ = lane_state_;
        update_lane_state(find_line_left, find_line_right);

        // Handle inference
        if (lane_state_ == ONE_LINE) {
            one_line_frame_count_++;
            if (one_line_frame_count_ > one_line_survival_frames_) {
                lane_state_ = NO_LINES;
                one_line_frame_count_ = 0;
            } else {
                infer_missing_line();
            }
        } else {
            one_line_frame_count_ = 0;
        }

        if (lane_state_ == RECOVERING) {
            recovery_frame_count_++;
            if (recovery_frame_count_ > max_recovery_frames_) {
                lane_state_ = NO_LINES;
                recovery_frame_count_ = 0;
            } else {
                blend_recovery();
            }
        } else {
            recovery_frame_count_ = 0;
        }

        // Smooth polynomials
        smooth_polynomial(polyleft, smooth_polyleft);
        smooth_polynomial(polyright, smooth_polyright);

        // Save previous for next frame
        if (find_line_left) {
            memcpy(prev_polyleft, polyleft, sizeof(polyleft));
        }
        if (find_line_right) {
            memcpy(prev_polyright, polyright, sizeof(polyright));
        }

        // Compute steering and publish
        draw_and_compute_steering(frame);
    }

    // ========== Update Lane State ==========
    void update_lane_state(bool find_left, bool find_right) {
        if (find_left && find_right) {
            lane_state_ = BOTH_LINES;
        } else if (find_left || find_right) {
            lane_state_ = ONE_LINE;
        } else {
            if (lane_state_ == BOTH_LINES || lane_state_ == ONE_LINE) {
                lane_state_ = RECOVERING;
                recovery_frame_count_ = 0;
            } else if (lane_state_ != RECOVERING) {
                lane_state_ = NO_LINES;
            }
        }
    }

    // ========== Infer Missing Line ==========
    void infer_missing_line() {
        if (dl_left_ok_ && !dl_right_ok_) {
            memcpy(polyright, polyleft, sizeof(polyright));
            polyright[0] += lane_width_px_;
            inferred_right_ = true;
        } else if (!dl_left_ok_ && dl_right_ok_) {
            memcpy(polyleft, polyright, sizeof(polyleft));
            polyleft[0] -= lane_width_px_;
            inferred_left_ = true;
        }
    }

    // ========== Blend Recovery (KEPT FROM ORIGINAL) ==========
    void blend_recovery() {
        // Use previous polynomials with exponential decay during recovery
        double t = (double)recovery_frame_count_ / (double)max_recovery_frames_;
        double blend = blend_recovery_factor_ * (1.0 - t);  // decays over time
        for (int i = 0; i <= POLY_DEGREE; i++) {
            polyleft[i] = blend * prev_polyleft[i] + (1.0 - blend) * polyleft[i];
            polyright[i] = blend * prev_polyright[i] + (1.0 - blend) * polyright[i];
        }
    }

    // ========== Smooth Polynomial (KEPT FROM ORIGINAL) ==========
    void smooth_polynomial(double* poly, double* smooth_poly) {
        std::vector<double> current(poly, poly + POLY_DEGREE + 1);

        auto& dq = (poly == polyleft) ? smooth_left_deque_ : smooth_right_deque_;

        dq.push_back(current);
        if (dq.size() > 5) dq.pop_front();

        std::vector<double> avg(POLY_DEGREE + 1, 0.0);
        for (const auto& v : dq) {
            for (int i = 0; i <= POLY_DEGREE; i++) {
                avg[i] += v[i];
            }
        }
        for (int i = 0; i <= POLY_DEGREE; i++) {
            avg[i] /= (double)dq.size();
            smooth_poly[i] = poly_smooth_factor_ * poly[i] + (1.0 - poly_smooth_factor_) * avg[i];
        }
    }

    // ========== Validate Curvature (KEPT FROM ORIGINAL) ==========
    bool validate_curvature(double* poly, double* prev_poly) {
        if (prev_poly[2] == 0.0 && poly[2] == 0.0) return true;
        if (std::abs(poly[2] - prev_poly[2]) > 0.005) {
            return false;
        }
        return true;
    }

    // ========== Draw and Compute Steering (MATCHED TO APEX ORIGINAL) ==========
    void draw_and_compute_steering(const cv::Mat& frame) {
        compute_confidence();
        center_cam = PROC_WIDTH / 2;

        if (lane_state_ == NO_LINES) {
            navigate_inertial(frame);
        } else {
            inertial_frames_ = 0;

            // Compute distance_center and angle exactly as APEX original
            double* dl = smooth_polyleft;
            double* dr = smooth_polyright;

            // Evaluate polynomials at last row for center_lines (same as APEX draw_and_compute_steering)
            float row_last = (float)(PROC_HEIGHT - 1);
            float columnL = (float)(dl[0] + dl[1] * row_last + dl[2] * row_last * row_last);
            float columnR = (float)(dr[0] + dr[1] * row_last + dr[2] * row_last * row_last);
            center_lines = (int)((columnR + columnL) / 2.0f);

            // distance_center: POSITIVE when lane center is LEFT of camera center
            // This is the SIGN convention that AVIM Master.cpp expects
            distance_center = center_cam - center_lines;

            // angle: atan-based degree computation (same as AVIM/APEX)
            if (distance_center == 0) {
                angle = 90;
            } else {
                float angle_to_mid_radian = atan2f((float)(PROC_HEIGHT - 1),
                                                    (float)(center_lines - center_cam));
                angle = (int)(angle_to_mid_radian * 57.295779f);
                if (angle < 0) angle = -angle;
                if (angle > 90 && angle < 180) angle = 180 - angle;
            }

            // Publish normalized control_ref (matched to APEX publish_control_ref)
            publish_control_ref(dl, dr);

            // Update adaptive lane width
            update_adaptive_width();

            // Save last good values for inertial fallback
            last_good_angle_ = (float)angle;
            last_good_distance_ = (float)distance_center;
        }

        // Publish legacy topics (AVIM backward compatibility)
        publish_legacy_topics();

        // Publish state and confidence
        std_msgs::msg::UInt8 state_msg;
        state_msg.data = lane_state_;
        lane_state_pub_->publish(state_msg);

        std_msgs::msg::Float32 conf_msg;
        conf_msg.data = (float)confidence_;
        confidence_pub_->publish(conf_msg);

        if (publish_debug_image_) {
            draw_lanes_dim(frame);
        }
    }

    // ========== Draw Lanes and Debug Visualization ==========
    // Shows CAMERA VIEW with lane overlay (same as classical detector)
    void draw_lanes_dim(const cv::Mat& frame) {
        cv::Mat debug_vis = cv::Mat::zeros(PROC_HEIGHT, PROC_WIDTH * 2, CV_8UC3);

        // Left panel: ORIGINAL CAMERA view (not bird-eye)
        last_proc_frame_.copyTo(debug_vis(cv::Rect(0, 0, PROC_WIDTH, PROC_HEIGHT)));

        // Draw lane lines on bird-eye mask, then warp back to camera view
        cv::Mat lane_overlay = cv::Mat::zeros(PROC_HEIGHT, PROC_WIDTH, CV_8UC3);
        for (int row = 0; row < PROC_HEIGHT; row++) {
            double r = (double)row;
            // Left line
            int cl = (int)(polyleft[0] + polyleft[1]*r + polyleft[2]*r*r);
            if (cl >= 0 && cl < PROC_WIDTH) {
                cv::Scalar color = inferred_left_ ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 255, 0);
                for (int dx = -2; dx <= 2; dx++) {
                    int c = cl + dx;
                    if (c >= 0 && c < PROC_WIDTH)
                        lane_overlay.at<cv::Vec3b>(row, c) = cv::Vec3b((uchar)color[0], (uchar)color[1], (uchar)color[2]);
                }
            }
            // Right line
            int cr = (int)(polyright[0] + polyright[1]*r + polyright[2]*r*r);
            if (cr >= 0 && cr < PROC_WIDTH) {
                cv::Scalar color = inferred_right_ ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 0, 255);
                for (int dx = -2; dx <= 2; dx++) {
                    int c = cr + dx;
                    if (c >= 0 && c < PROC_WIDTH)
                        lane_overlay.at<cv::Vec3b>(row, c) = cv::Vec3b((uchar)color[0], (uchar)color[1], (uchar)color[2]);
                }
            }
            // Center line (red dots)
            if (cl >= 0 && cr >= 0 && cl < PROC_WIDTH && cr < PROC_WIDTH) {
                int cx = (cl + cr) / 2;
                if (cx >= 0 && cx < PROC_WIDTH && row % 4 == 0)
                    lane_overlay.at<cv::Vec3b>(row, cx) = cv::Vec3b(0, 0, 255);
            }
        }

        // Navigation vector: center line with arrow (same as classical)
        {
            float prev_cx = -1, prev_row = -1;
            for (float r = PROC_HEIGHT - 1; r >= 0; r -= 4) {
                float cl_f = (float)(polyleft[0] + polyleft[1]*r + polyleft[2]*r*r);
                float cr_f = (float)(polyright[0] + polyright[1]*r + polyright[2]*r*r);
                float cx = (cl_f + cr_f) / 2.0f;
                if (prev_cx >= 0) {
                    cv::line(lane_overlay, cv::Point((int)prev_cx, (int)prev_row),
                             cv::Point((int)cx, (int)r), cv::Scalar(0, 0, 255), 2);
                }
                prev_cx = cx;
                prev_row = r;
            }
            // Arrow tip at far end
            if (prev_cx >= 0) {
                float r1 = PROC_HEIGHT * 0.2f, r2 = PROC_HEIGHT * 0.1f;
                float cx1 = 0.5f*(float)(polyleft[0]+polyleft[1]*r1+polyleft[2]*r1*r1
                                        +polyright[0]+polyright[1]*r1+polyright[2]*r1*r1);
                float cx2 = 0.5f*(float)(polyleft[0]+polyleft[1]*r2+polyleft[2]*r2*r2
                                        +polyright[0]+polyright[1]*r2+polyright[2]*r2*r2);
                float dx = cx2-cx1, dy = r2-r1;
                float len = std::sqrt(dx*dx+dy*dy);
                if (len > 1) {
                    dx/=len; dy/=len;
                    float px=-dy, py=dx;
                    cv::Point tip((int)cx2,(int)r2);
                    cv::line(lane_overlay, tip, cv::Point((int)(cx2-8*dx+5*px),(int)(r2-8*dy+5*py)), cv::Scalar(0,0,255), 2);
                    cv::line(lane_overlay, tip, cv::Point((int)(cx2-8*dx-5*px),(int)(r2-8*dy-5*py)), cv::Scalar(0,0,255), 2);
                }
            }
        }

        // Warp lane overlay from bird-eye back to camera perspective
        cv::Mat warped_overlay;
        cv::warpPerspective(lane_overlay, warped_overlay, persp_matrix_inv_,
                            cv::Size(PROC_WIDTH, PROC_HEIGHT));

        // Blend onto camera view
        cv::Mat left_panel = debug_vis(cv::Rect(0, 0, PROC_WIDTH, PROC_HEIGHT));
        for (int r = 0; r < PROC_HEIGHT; r++) {
            for (int c = 0; c < PROC_WIDTH; c++) {
                auto& pix = warped_overlay.at<cv::Vec3b>(r, c);
                if (pix[0] > 0 || pix[1] > 0 || pix[2] > 0) {
                    left_panel.at<cv::Vec3b>(r, c) = pix;
                }
            }
        }

        // Right panel: U-Net segmentation mask (colored)
        cv::Mat mask = unet_engine_.last_mask();
        if (!mask.empty()) {
            cv::Mat mask_color = cv::Mat::zeros(UNET_SIZE, UNET_SIZE, CV_8UC3);
            for (int r = 0; r < UNET_SIZE; r++) {
                for (int c = 0; c < UNET_SIZE; c++) {
                    uchar v = mask.at<uchar>(r, c);
                    if (v == 1) mask_color.at<cv::Vec3b>(r, c) = cv::Vec3b(0, 255, 0);
                    else if (v == 2) mask_color.at<cv::Vec3b>(r, c) = cv::Vec3b(0, 0, 255);
                }
            }
            cv::Mat mask_resized;
            cv::resize(mask_color, mask_resized, cv::Size(PROC_WIDTH, PROC_HEIGHT),
                       0, 0, cv::INTER_NEAREST);
            mask_resized.copyTo(debug_vis(cv::Rect(PROC_WIDTH, 0, PROC_WIDTH, PROC_HEIGHT)));
        }

        // Text overlays
        std::string state_str = lane_state_ == BOTH_LINES ? "BOTH" :
                                lane_state_ == ONE_LINE ? "ONE" :
                                lane_state_ == RECOVERING ? "RECOVERING" : "NONE";

        cv::putText(debug_vis, "U-Net | " + state_str, cv::Point(10, 20),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        cv::putText(debug_vis, "Conf: " + std::to_string(confidence_).substr(0, 4), cv::Point(10, 40),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);

        char ctrl_text[64];
        snprintf(ctrl_text, sizeof(ctrl_text), "CTE=%.2f H=%.2f C=%.2f",
                 last_cte_, last_heading_, last_curvature_);
        cv::putText(debug_vis, ctrl_text, cv::Point(10, 60),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 255), 1);

        // Publish debug image
        auto debug_msg = cv_bridge::CvImage(
            std_msgs::msg::Header(),
            sensor_msgs::image_encodings::BGR8,
            debug_vis
        ).toImageMsg();
        debug_image_pub_.publish(debug_msg);
    }

    // ========== Publish Control Reference (MATCHED TO APEX ORIGINAL) ==========
    // Vector3: x=CTE [-1,1], y=heading [-1,1], z=curvature [-1,1]
    // NORMALIZED values — this is what APEX Master.cpp expects
    void publish_control_ref(double* dl, double* dr) {
        // CTE: cross-track error at bottom (near robot), normalized by half_width
        float bot = (float)(PROC_HEIGHT - 1);
        float colL_bot = (float)(dl[0] + dl[1] * bot + dl[2] * bot * bot);
        float colR_bot = (float)(dr[0] + dr[1] * bot + dr[2] * bot * bot);
        float center_lines_bot = (colL_bot + colR_bot) / 2.0f;
        float half_width = (float)lane_width_px_ / 2.0f;
        float cte = ((float)center_cam - center_lines_bot) / half_width;
        cte = std::clamp(cte, -1.0f, 1.0f);

        // Heading error: atan2 between near and far lane center
        float row_near = (float)(PROC_HEIGHT - 1);
        float row_far  = PROC_HEIGHT * 0.15f;
        float center_near = 0.5f * (float)(dl[0] + dl[1]*row_near + dl[2]*row_near*row_near
                                          + dr[0] + dr[1]*row_near + dr[2]*row_near*row_near);
        float center_far  = 0.5f * (float)(dl[0] + dl[1]*row_far + dl[2]*row_far*row_far
                                          + dr[0] + dr[1]*row_far + dr[2]*row_far*row_far);
        float lane_dx = center_far - center_near;
        float lane_dy = row_far - row_near;
        float lane_angle = atan2f(lane_dx, -lane_dy);
        float heading_error = std::clamp(-lane_angle / 0.7854f, -1.0f, 1.0f);

        // Curvature (negated: positive curvature = turn right)
        float avg_p2 = 0.5f * (float)(dl[2] + dr[2]);
        float curvature = std::clamp(-avg_p2 / 0.003f, -1.0f, 1.0f);

        // EMA smoothing for inertial fallback (same as APEX original)
        last_cte_ = cte;
        last_heading_ = 0.4f * heading_error + 0.6f * last_heading_;
        last_curvature_ = 0.4f * curvature + 0.6f * last_curvature_;

        geometry_msgs::msg::Vector3 ref;
        ref.x = cte;
        ref.y = heading_error;
        ref.z = curvature;
        control_ref_pub_->publish(ref);
    }

    // ========== Publish Legacy Topics (AVIM backward compatibility) ==========
    void publish_legacy_topics() {
        std_msgs::msg::Int16 dist_msg;
        dist_msg.data = (int16_t)distance_center;
        distance_center_pub_->publish(dist_msg);

        std_msgs::msg::UInt8 angle_msg;
        angle_msg.data = (uint8_t)std::clamp(angle, 0, 180);
        angle_line_pub_->publish(angle_msg);
    }

    // ========== Compute Confidence (KEPT FROM ORIGINAL) ==========
    void compute_confidence() {
        double left_conf = 0.0, right_conf = 0.0;

        if (dl_left_ok_) {
            left_conf = std::min(1.0, (double)n_left_pts_ / 50.0);
        } else if (inferred_left_) {
            left_conf = inferred_line_confidence_penalty_ * std::min(1.0, (double)n_right_pts_ / 50.0);
        }

        if (dl_right_ok_) {
            right_conf = std::min(1.0, (double)n_right_pts_ / 50.0);
        } else if (inferred_right_) {
            right_conf = inferred_line_confidence_penalty_ * std::min(1.0, (double)n_left_pts_ / 50.0);
        }

        double raw_confidence = (left_conf + right_conf) / 2.0;
        raw_confidence *= state_confidence_factor();

        ema_confidence_ = confidence_ema_alpha_ * raw_confidence + (1.0 - confidence_ema_alpha_) * ema_confidence_;
        confidence_ = std::max(min_confidence_threshold_, ema_confidence_);
    }

    // ========== State Confidence Factor (KEPT FROM ORIGINAL) ==========
    double state_confidence_factor() {
        switch (lane_state_) {
            case BOTH_LINES:
                return 1.0;
            case ONE_LINE:
                return 0.7;
            case RECOVERING:
                return 0.4;
            case NO_LINES:
            default:
                return 0.0;
        }
    }

    // ========== Update Adaptive Width (same as classical) ==========
    bool has_width_history_ = false;
    float width_ema_ = 235.0f;

    void update_adaptive_width() {
        float weights[] = {0.5f, 0.3f, 0.2f};
        float rows[] = {(float)(PROC_HEIGHT - 1), (float)(PROC_HEIGHT / 2), 0.0f};
        float total_w = 0;

        for (int i = 0; i < 3; i++) {
            float r = rows[i];
            float lc = (float)(polyleft[0] + polyleft[1]*r + polyleft[2]*r*r);
            float rc = (float)(polyright[0] + polyright[1]*r + polyright[2]*r*r);
            total_w += (rc - lc) * weights[i];
        }

        if (!has_width_history_) {
            width_ema_ = total_w;
            has_width_history_ = true;
        } else {
            width_ema_ = 0.7f * total_w + 0.3f * width_ema_;
        }
    }

    // ========== Get Effective Width (KEPT FROM ORIGINAL) ==========
    double get_effective_width() {
        if (has_width_history_) return (double)width_ema_;
        return (double)lane_width_px_;
    }

    // ========== Navigate Inertial (MATCHED TO APEX ORIGINAL) ==========
    // When NO_LINES: keep heading + curvature, only CTE decays
    // This preserves curve-following behavior on blind spots
    void navigate_inertial(const cv::Mat& frame) {
        inertial_frames_++;

        // Use parameter-driven decay rate (same as classical: default 0.005)
        float blend = std::min(1.0f,
            (float)inertial_frames_ * (float)inertial_straighten_rate_);

        // CTE decays toward zero (centering is unreliable without lines)
        float inertial_cte = last_cte_ * (1.0f - blend);
        // Heading and curvature preserved (road direction reliable from memory)
        float inertial_heading = last_heading_;
        float inertial_curvature = last_curvature_;

        // Publish inertial control_ref so Master continues the curve
        geometry_msgs::msg::Vector3 ref;
        ref.x = inertial_cte;
        ref.y = inertial_heading;
        ref.z = inertial_curvature;
        control_ref_pub_->publish(ref);

        // Legacy: keep last good values for distance_center/angle
        distance_center = center_cam - center_lines;
        angle = (int)std::clamp(last_good_angle_, 45.0f, 135.0f);

        // Visual indicators (same as classical)
        cv::putText(const_cast<cv::Mat&>(frame), "INERTIAL NAV",
                    cv::Point(10, PROC_HEIGHT - 20),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 165, 255), 2);

        // Fuel bar (same as classical)
        float fuel = 1.0f - (float)inertial_frames_ / (float)max_inertial_frames_;
        fuel = std::max(0.0f, fuel);
        int bar_width = (int)(fuel * 100);
        cv::rectangle(const_cast<cv::Mat&>(frame),
                      cv::Point(10, PROC_HEIGHT - 10),
                      cv::Point(10 + bar_width, PROC_HEIGHT - 5),
                      cv::Scalar(0, (int)(fuel * 255), (int)((1-fuel) * 255)), -1);
    }

    // ========== Points Form Line (KEPT FROM ORIGINAL) ==========
    bool points_form_line(const std::vector<cv::Point>& points) {
        if (points.size() < 5) return false;

        double sum_x = 0, sum_y = 0, sum_xx = 0, sum_xy = 0, sum_yy = 0;
        int n = points.size();

        for (const auto& pt : points) {
            sum_x += pt.x;
            sum_y += pt.y;
            sum_xx += pt.x * pt.x;
            sum_xy += pt.x * pt.y;
            sum_yy += pt.y * pt.y;
        }

        double r_num = n * sum_xy - sum_x * sum_y;
        double r_den = std::sqrt((n * sum_xx - sum_x * sum_x) * (n * sum_yy - sum_y * sum_y));

        if (r_den < 1e-6) return false;

        double r = r_num / r_den;
        return r * r > 0.8;  // R-squared > 0.8
    }

    // ========== FPS Subscriber (KEPT FROM ORIGINAL) ==========
    void FPS_subscriber(const std_msgs::msg::Float32::SharedPtr msg) {
        current_fps_ = msg->data;
    }

    // ========== Set Start/End Time (KEPT FROM ORIGINAL) ==========
    void set_start_time() {
        start_time_ = std::chrono::high_resolution_clock::now();
    }

    void set_end_time() {
        end_time_ = std::chrono::high_resolution_clock::now();
    }

    // ========== Initialize Bird-Eye Transform (MATCHED TO APEX) ==========
    // Replicates APEX Perspective() setup: Source[] → Destination[]
    void init_birdeye_transform() {
        float tl = PROC_WIDTH * persp_top_left_pct_ / 100.0f;
        float tr = PROC_WIDTH * persp_top_right_pct_ / 100.0f;
        float ty = PROC_HEIGHT * persp_top_y_pct_ / 100.0f;
        float bl = PROC_WIDTH * persp_bot_left_pct_ / 100.0f;
        float br = PROC_WIDTH * persp_bot_right_pct_ / 100.0f;
        float by = PROC_HEIGHT * persp_bot_y_pct_ / 100.0f;

        cv::Point2f Source[4] = {
            cv::Point2f(tl, ty),   // top-left
            cv::Point2f(tr, ty),   // top-right
            cv::Point2f(bl, by),   // bottom-left
            cv::Point2f(br, by)    // bottom-right
        };
        cv::Point2f Destination[4] = {
            cv::Point2f(bl, 0),
            cv::Point2f(br, 0),
            cv::Point2f(bl, PROC_HEIGHT),
            cv::Point2f(br, PROC_HEIGHT)
        };

        persp_matrix_ = cv::getPerspectiveTransform(Source, Destination);
        cv::invert(persp_matrix_, persp_matrix_inv_);

        RCLCPP_INFO(get_logger(),
            "Bird-eye transform: tl=%.0f tr=%.0f ty=%.0f bl=%.0f br=%.0f by=%.0f",
            tl, tr, ty, bl, br, by);
    }

    // ========== Parameter Change Callback (KEPT FROM ORIGINAL) ==========
    rcl_interfaces::msg::SetParametersResult on_parameter_change(
        const std::vector<rclcpp::Parameter>& parameters)
    {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;

        for (const auto& param : parameters) {
            if (param.get_name() == "processing_enabled") {
                processing_enabled_ = param.as_bool();
                RCLCPP_INFO(get_logger(), "Processing %s",
                    processing_enabled_ ? "ENABLED" : "DISABLED");
            } else if (param.get_name() == "smooth_alpha") {
                poly_smooth_factor_ = param.as_double();
            } else if (param.get_name() == "max_poly_jump") {
                max_poly_jump_ = param.as_double();
            } else if (param.get_name() == "lane_width_px") {
                lane_width_px_ = param.as_int();
            } else if (param.get_name() == "min_confidence_threshold") {
                min_confidence_threshold_ = param.as_double();
            } else if (param.get_name() == "enable_web_view") {
                publish_debug_image_ = param.as_bool();
            } else if (param.get_name() == "recovery_blend_frames") {
                max_recovery_frames_ = param.as_int();
            } else if (param.get_name() == "max_inertial_frames") {
                max_inertial_frames_ = param.as_int();
            } else if (param.get_name() == "inertial_straighten_rate") {
                inertial_straighten_rate_ = param.as_double();
            } else if (param.get_name() == "persp_top_left_pct") {
                persp_top_left_pct_ = param.as_int();
                init_birdeye_transform();
            } else if (param.get_name() == "persp_top_right_pct") {
                persp_top_right_pct_ = param.as_int();
                init_birdeye_transform();
            } else if (param.get_name() == "persp_top_y_pct") {
                persp_top_y_pct_ = param.as_int();
                init_birdeye_transform();
            } else if (param.get_name() == "persp_bot_left_pct") {
                persp_bot_left_pct_ = param.as_int();
                init_birdeye_transform();
            } else if (param.get_name() == "persp_bot_right_pct") {
                persp_bot_right_pct_ = param.as_int();
                init_birdeye_transform();
            } else if (param.get_name() == "persp_bot_y_pct") {
                persp_bot_y_pct_ = param.as_int();
                init_birdeye_transform();
            }
        }

        return result;
    }
};

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ImageSubscriber>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
