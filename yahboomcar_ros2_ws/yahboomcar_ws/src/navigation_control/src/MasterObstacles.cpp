// ============================================================
// MasterObstacles.cpp — APEX Controller v3 (Lane Following + Obstacle Avoidance)
//
// Subscribes:
//   /lane_detection/control_ref (Vector3) — CTE, heading, curvature [-1,1]
//   /lane_detection/lane_state  (UInt8)   — 0=BOTH, 1=ONE, 2=NONE, 3=RECOVERING
//   /lane_detection/confidence  (Float32) — detection confidence [0,1]
//   /obstacle_summary (Vector3)           — min dist per zone: x=FRONT, y=LEFT, z=RIGHT
//   /obstacle_zones (Float32MultiArray)   — full cluster data (8 floats per cluster)
//
// Publishes:
//   /cmd_vel (Twist)            — steering + velocity
//   /direccionales/cmd (UInt8)  — turn signals: 0=OFF 1=L 2=R 3=HAZARD
//                                 (CW: L on PASSING, R on RETURNING; CCW: mirrored)
//                                 reglamento: -1m per missing/incorrect signal in P2/P3
//
// State machine:
//   LANE_DRIVING → SLOWING → STOPPED → PASSING → RETURNING → LANE_DRIVING
//
// PASSING/RETURNING use open-loop steering during lane change phase,
// then resume lane following once in the new lane.
//
// Zones (front=180°): RIGHT=70-150°, FRONT=150-210°, LEFT=210-290°
// CW (clockwise, default): circula DERECHA, rebasa por IZQUIERDA
// CCW (counter-clockwise): circula IZQUIERDA, rebasa por DERECHA
// ============================================================

#include <cmath>
#include <algorithm>
#include <chrono>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/int8.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>

// Direccionales (turn-signal) protocol — matches direccionales_node.py
static constexpr uint8_t DIR_OFF    = 0;
static constexpr uint8_t DIR_LEFT   = 1;
static constexpr uint8_t DIR_RIGHT  = 2;
static constexpr uint8_t DIR_HAZARD = 3;

enum class DriveState {
    LANE_DRIVING,
    SLOWING,
    STOPPED,
    PASSING,
    RETURNING
};

static const char* stateToStr(DriveState s) {
    switch (s) {
        case DriveState::LANE_DRIVING: return "LANE_DRIVING";
        case DriveState::SLOWING:      return "SLOWING";
        case DriveState::STOPPED:      return "STOPPED";
        case DriveState::PASSING:      return "PASSING";
        case DriveState::RETURNING:    return "RETURNING";
    }
    return "UNKNOWN";
}

class MasterObstacles : public rclcpp::Node {
private:
    // Subscribers
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr ref_sub_;
    rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr lane_state_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr confidence_sub_;
    rclcpp::Subscription<std_msgs::msg::Int8>::SharedPtr recovery_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr obstacle_summary_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr obstacle_zones_sub_;

    // Publishers
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr direccional_pub_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;
    uint8_t last_direccional_ = DIR_OFF;

    // State from lane detection
    float cte_ = 0.0f;
    float heading_ = 0.0f;
    float curvature_ = 0.0f;
    float confidence_ = 0.0f;
    uint8_t lane_state_ = 0;
    int8_t recovery_side_ = 0;  // -1: ghost LEFT, 0: none, +1: ghost RIGHT
    bool enabled_ = false;

    // === Lane following gains ===
    double kp_cte_;
    double kp_heading_;
    double kff_;
    double max_speed_;
    double min_speed_;
    double kv_curve_;
    double max_angular_;
    double steer_bias_;
    double cw_steer_bias_;   // saved bias for CW mode
    double ccw_steer_bias_;  // saved bias for CCW mode
    bool clockwise_;         // true=CW (drive right, pass left), false=CCW (mirror)

    // === Obstacle avoidance state ===
    DriveState drive_state_ = DriveState::LANE_DRIVING;
    float front_dist_ = 999.0f;
    float left_dist_ = 999.0f;
    float right_dist_ = 999.0f;
    float nearest_front_angle_ = 180.0f;
    float tracked_angle_ = 180.0f;
    int left_clear_count_ = 0;
    std::chrono::steady_clock::time_point state_entry_time_;
    double obstacle_passed_time_ = -1.0;  // time (in state) when obstacle was detected as passed
    std::chrono::steady_clock::time_point obstacle_last_seen_time_;  // last time tracked obstacle was matched
    std::vector<float> zones_data_;  // raw cluster data from /obstacle_zones

    // Lane change progress (handles blocking by oncoming traffic)
    double lc_progress_ = 0.0;       // accumulated open-loop seconds
    bool lc_blocked_ = false;         // paused: obstacle in front during lane change
    bool lc_complete_ = false;        // open-loop phase fully done
    std::chrono::steady_clock::time_point lc_seg_start_;   // current unblocked segment start
    std::chrono::steady_clock::time_point post_lc_start_;  // when open-loop completed
    int front_clear_count_ = 0;
    double block_clear_time_ = -1.0;  // when front cleared (for 2s wait)

    // === Obstacle avoidance params ===
    double slow_dist_;
    double stop_dist_;
    double clear_dist_;
    double min_pass_time_;
    double lane_change_time_;   // seconds of open-loop steering per lane change
    double lane_change_steer_;  // angular vel during open-loop (rad/s, positive=left)
    double return_lane_change_time_; // seconds of open-loop steering for RETURNING (separate from PASSING)
    double return_lane_change_steer_; // angular vel for RETURNING (separate from PASSING)
    double post_pass_delay_;    // seconds to keep driving after detecting obstacle passed
    double obstacle_lost_timeout_; // s without seeing tracked obstacle -> force RETURNING
    bool   dynamic_passing_;       // skip SLOWING/STOPPED when pass lane clear
    double passing_boost_speed_;   // m/s burst in pass lane after lane change
    double passing_boost_delay_;    // seconds to hold boost speed
    double boost_homeward_steer_;  // open-loop steer toward home lane during boost
    double lane_change_speed_;     // m/s during open-loop lane change (literal)
    double recovery_bias_;      // steer bias when ghost lane detected (overlapping curves)
    double center_bias_;        // open-loop bias toward loop center when lost
    double heading_center_thresh_; // |heading| above this triggers center bias

public:
    MasterObstacles() : Node("master_control") {
        // Lane following params
        this->declare_parameter("kp_cte", 1.7);
        this->declare_parameter("kp_heading", 0.35);
        this->declare_parameter("kff", 0.0);
        this->declare_parameter("max_speed", 0.30);
        this->declare_parameter("min_speed", 0.08);
        this->declare_parameter("kv_curve", 0.85);
        this->declare_parameter("max_angular", 1.0);
        this->declare_parameter("steer_bias", -0.01);
        this->declare_parameter("ccw_steer_bias", 0.08);
        this->declare_parameter("clockwise", true);
        this->declare_parameter("enabled", false);

        // Obstacle avoidance params
        this->declare_parameter("slow_dist", 0.60);
        this->declare_parameter("stop_dist", 0.6);
        this->declare_parameter("clear_dist", 0.65);
        this->declare_parameter("min_pass_time", 7.0);
        this->declare_parameter("lane_change_time", 3.0);
        this->declare_parameter("lane_change_steer", 0.37);
        this->declare_parameter("return_lane_change_time", 2.5);
        this->declare_parameter("return_lane_change_steer", 0.37);
        this->declare_parameter("post_pass_delay", 0.0);
        // While PASSING: if the tracked obstacle isn't matched for this
        // many seconds, force transition to RETURNING (lost-sight fallback).
        this->declare_parameter("obstacle_lost_timeout", 4.0);
        // Dynamic mode: skip SLOWING/STOPPED when pass lane is clear and
        // boost speed in the pass lane so we overtake moving obstacles.
        // Sequence after lane-change open-loop completes:
        //   t < passing_boost_delay  → cruise at max_speed (settle)
        //   t >= passing_boost_delay → boost to passing_boost_speed
        this->declare_parameter("dynamic_passing", true);
        this->declare_parameter("passing_boost_speed", 0.68);
        this->declare_parameter("passing_boost_delay", 2.5);
        // While in the boost phase, add a small steer toward the home lane
        // (CW=right, CCW=left). Helps keep the robot centered while the
        // lane-following PID has to compensate for the acceleration.
        this->declare_parameter("boost_homeward_steer", 0.05);
        // Open-loop lane-change speed (literal, NOT scaled with max_speed).
        // Same value used for PASSING entry and RETURNING entry so the
        // geometry of the swerve stays constant when cruise speed changes.
        this->declare_parameter("lane_change_speed", 0.125);

        // Recovery bias: extra steer when ghost lane is detected
        // (overlapping track curves). Positive=steer LEFT when ghost RIGHT.
        this->declare_parameter("recovery_bias", 0.12);
        // Open-loop center bias: extra push toward loop center when the
        // lane is lost or heading is extreme. Direction side: CW→right,
        // CCW→left. Helps on external curves where outer line leaves view.
        this->declare_parameter("center_bias", 0.20);
        this->declare_parameter("heading_center_thresh", 0.65);

        load_params();

        param_cb_handle_ = this->add_on_set_parameters_callback(
            std::bind(&MasterObstacles::on_param_change, this, std::placeholders::_1));

        // Lane detection subscriptions
        ref_sub_ = this->create_subscription<geometry_msgs::msg::Vector3>(
            "/lane_detection/control_ref", 1,
            [this](const geometry_msgs::msg::Vector3::SharedPtr msg) {
                cte_ = msg->x;
                heading_ = msg->y;
                curvature_ = msg->z;
                control_loop();
            });

        lane_state_sub_ = this->create_subscription<std_msgs::msg::UInt8>(
            "/lane_detection/lane_state", 1,
            [this](const std_msgs::msg::UInt8::SharedPtr msg) {
                lane_state_ = msg->data;
            });

        confidence_sub_ = this->create_subscription<std_msgs::msg::Float32>(
            "/lane_detection/confidence", 1,
            [this](const std_msgs::msg::Float32::SharedPtr msg) {
                confidence_ = msg->data;
            });

        recovery_sub_ = this->create_subscription<std_msgs::msg::Int8>(
            "/lane_detection/recovery_side", 1,
            [this](const std_msgs::msg::Int8::SharedPtr msg) {
                recovery_side_ = msg->data;
            });

        // Obstacle detection subscriptions
        obstacle_summary_sub_ = this->create_subscription<geometry_msgs::msg::Vector3>(
            "/obstacle_summary", 1,
            [this](const geometry_msgs::msg::Vector3::SharedPtr msg) {
                front_dist_ = msg->x;
                left_dist_ = msg->y;
                right_dist_ = msg->z;
                obstacle_update();
            });

        obstacle_zones_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
            "/obstacle_zones", 1,
            [this](const std_msgs::msg::Float32MultiArray::SharedPtr msg) {
                zones_data_ = msg->data;
                update_tracked_obstacle(msg);
            });

        cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
        direccional_pub_ = this->create_publisher<std_msgs::msg::UInt8>("/direccionales/cmd", 10);

        state_entry_time_ = std::chrono::steady_clock::now();

        RCLCPP_INFO(this->get_logger(),
            "Master v3 (Obstacles): speed=%.2f slow=%.2f stop=%.2f "
            "lc_time=%.1f lc_steer=%.2f min_pass=%.1f dir=%s",
            max_speed_, slow_dist_, stop_dist_,
            lane_change_time_, lane_change_steer_, min_pass_time_,
            clockwise_ ? "CW" : "CCW");
    }

    ~MasterObstacles() {
        geometry_msgs::msg::Twist stop;
        stop.linear.x = 0.0;
        stop.angular.z = 0.0;
        cmd_vel_pub_->publish(stop);
        publish_direccional(DIR_OFF);
        RCLCPP_INFO(get_logger(), "Shutting down — stop command sent");
    }

private:
    void load_params() {
        kp_cte_ = this->get_parameter("kp_cte").as_double();
        kp_heading_ = this->get_parameter("kp_heading").as_double();
        kff_ = this->get_parameter("kff").as_double();
        max_speed_ = this->get_parameter("max_speed").as_double();
        min_speed_ = this->get_parameter("min_speed").as_double();
        kv_curve_ = this->get_parameter("kv_curve").as_double();
        max_angular_ = this->get_parameter("max_angular").as_double();
        steer_bias_ = this->get_parameter("steer_bias").as_double();
        ccw_steer_bias_ = this->get_parameter("ccw_steer_bias").as_double();
        cw_steer_bias_ = steer_bias_;  // initial steer_bias is the CW value
        clockwise_ = this->get_parameter("clockwise").as_bool();
        enabled_ = this->get_parameter("enabled").as_bool();

        slow_dist_ = this->get_parameter("slow_dist").as_double();
        stop_dist_ = this->get_parameter("stop_dist").as_double();
        clear_dist_ = this->get_parameter("clear_dist").as_double();
        min_pass_time_ = this->get_parameter("min_pass_time").as_double();
        lane_change_time_ = this->get_parameter("lane_change_time").as_double();
        lane_change_steer_ = this->get_parameter("lane_change_steer").as_double();
        return_lane_change_time_ = this->get_parameter("return_lane_change_time").as_double();
        return_lane_change_steer_ = this->get_parameter("return_lane_change_steer").as_double();
        post_pass_delay_ = this->get_parameter("post_pass_delay").as_double();
        obstacle_lost_timeout_ = this->get_parameter("obstacle_lost_timeout").as_double();
        dynamic_passing_ = this->get_parameter("dynamic_passing").as_bool();
        passing_boost_speed_ = this->get_parameter("passing_boost_speed").as_double();
        passing_boost_delay_ = this->get_parameter("passing_boost_delay").as_double();
        boost_homeward_steer_ = this->get_parameter("boost_homeward_steer").as_double();
        lane_change_speed_ = this->get_parameter("lane_change_speed").as_double();
        recovery_bias_ = this->get_parameter("recovery_bias").as_double();
        center_bias_ = this->get_parameter("center_bias").as_double();
        heading_center_thresh_ = this->get_parameter("heading_center_thresh").as_double();
    }

    rcl_interfaces::msg::SetParametersResult on_param_change(
            const std::vector<rclcpp::Parameter> &params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        for (const auto &p : params) {
            const auto &name = p.get_name();
            if (name == "kp_cte") kp_cte_ = p.as_double();
            else if (name == "kp_heading") kp_heading_ = p.as_double();
            else if (name == "kff") kff_ = p.as_double();
            else if (name == "max_speed") max_speed_ = p.as_double();
            else if (name == "min_speed") min_speed_ = p.as_double();
            else if (name == "kv_curve") kv_curve_ = p.as_double();
            else if (name == "max_angular") max_angular_ = p.as_double();
            else if (name == "steer_bias") {
                steer_bias_ = p.as_double();
                // Keep per-direction storage in sync so pass-lane logic uses the latest value
                if (clockwise_) cw_steer_bias_ = steer_bias_;
                else            ccw_steer_bias_ = steer_bias_;
            }
            else if (name == "ccw_steer_bias") {
                ccw_steer_bias_ = p.as_double();
                // If currently CCW, also update active steer_bias_
                if (!clockwise_) steer_bias_ = ccw_steer_bias_;
            }
            else if (name == "clockwise") {
                bool new_cw = p.as_bool();
                if (new_cw != clockwise_) {
                    // Save current bias for current direction
                    if (clockwise_) cw_steer_bias_ = steer_bias_;
                    else ccw_steer_bias_ = steer_bias_;
                    // Switch and load the other direction's bias
                    clockwise_ = new_cw;
                    steer_bias_ = clockwise_ ? cw_steer_bias_ : ccw_steer_bias_;
                    RCLCPP_INFO(this->get_logger(), "Direction: %s — steer_bias=%.3f",
                                clockwise_ ? "CLOCKWISE" : "COUNTER-CLOCKWISE", steer_bias_);
                }
            }
            else if (name == "enabled") {
                enabled_ = p.as_bool();
                if (!enabled_) {
                    publish_stop();
                    publish_direccional(DIR_OFF);
                    change_state(DriveState::LANE_DRIVING);
                }
            }
            else if (name == "slow_dist") slow_dist_ = p.as_double();
            else if (name == "stop_dist") stop_dist_ = p.as_double();
            else if (name == "clear_dist") clear_dist_ = p.as_double();
            else if (name == "min_pass_time") min_pass_time_ = p.as_double();
            else if (name == "lane_change_time") lane_change_time_ = p.as_double();
            else if (name == "lane_change_steer") lane_change_steer_ = p.as_double();
            else if (name == "return_lane_change_time") return_lane_change_time_ = p.as_double();
            else if (name == "return_lane_change_steer") return_lane_change_steer_ = p.as_double();
            else if (name == "post_pass_delay") post_pass_delay_ = p.as_double();
            else if (name == "obstacle_lost_timeout") obstacle_lost_timeout_ = p.as_double();
            else if (name == "dynamic_passing") dynamic_passing_ = p.as_bool();
            else if (name == "passing_boost_speed") passing_boost_speed_ = p.as_double();
            else if (name == "passing_boost_delay") passing_boost_delay_ = p.as_double();
            else if (name == "boost_homeward_steer") boost_homeward_steer_ = p.as_double();
            else if (name == "lane_change_speed") lane_change_speed_ = p.as_double();
            else if (name == "recovery_bias") recovery_bias_ = p.as_double();
            else if (name == "center_bias") center_bias_ = p.as_double();
            else if (name == "heading_center_thresh") heading_center_thresh_ = p.as_double();

            RCLCPP_INFO(this->get_logger(), "Param '%s' = %s",
                        name.c_str(), p.value_to_string().c_str());
        }
        return result;
    }

    void publish_stop() {
        geometry_msgs::msg::Twist stop;
        for (int i = 0; i < 5; i++) {
            cmd_vel_pub_->publish(stop);
        }
        RCLCPP_INFO(this->get_logger(), "STOPPED");
    }

    // Publish direccional command (only when value changes — Arduino state is persistent)
    void publish_direccional(uint8_t cmd) {
        if (cmd == last_direccional_) return;
        std_msgs::msg::UInt8 msg;
        msg.data = cmd;
        direccional_pub_->publish(msg);
        last_direccional_ = cmd;
    }

    // Choose pass/return signal based on driving direction
    // CW: drive right, pass on the LEFT  → PASSING=L  RETURNING=R
    // CCW: drive left, pass on the RIGHT → PASSING=R  RETURNING=L
    uint8_t pass_signal()   const { return clockwise_ ? DIR_LEFT  : DIR_RIGHT; }
    uint8_t return_signal() const { return clockwise_ ? DIR_RIGHT : DIR_LEFT;  }

    // Check if the passing lane has oncoming traffic
    // CW: left lane (200-220°), CCW: right lane (140-160°)
    bool passLaneBusy() const {
        float lo = clockwise_ ? 200.0f : 140.0f;
        float hi = clockwise_ ? 220.0f : 160.0f;
        for (size_t i = 0; i + 8 <= zones_data_.size(); i += 8) {
            float dist = zones_data_[i];
            float angle = zones_data_[i + 1];
            if (angle >= lo && angle <= hi && dist < 0.9f)
                return true;
        }
        return false;
    }

    // Distance to pass side (CW: left, CCW: right)
    float pass_side_dist() const { return clockwise_ ? left_dist_ : right_dist_; }
    // Distance to return side (CW: right, CCW: left)
    float return_side_dist() const { return clockwise_ ? right_dist_ : left_dist_; }

    // Open-loop steer toward home lane during PASSING boost phase.
    // CW: home lane on RIGHT → negative steer.  CCW: opposite.
    // Active only after the post-LC settle (during boost phase) so the
    // robot starts drifting back as it accelerates and the lane PID
    // gets a head start on re-centering.
    double compute_passing_homeward_bias() const {
        if (drive_state_ != DriveState::PASSING) return 0.0;
        if (!lc_complete_ || lc_blocked_) return 0.0;
        auto now = std::chrono::steady_clock::now();
        double pt = std::chrono::duration<double>(now - post_lc_start_).count();
        if (pt < passing_boost_delay_) return 0.0;  // settle phase: no bias
        return clockwise_ ? -boost_homeward_steer_ : boost_homeward_steer_;
    }

    // Open-loop bias toward loop center (same logic as MasterSignals).
    // CW → center is on the RIGHT  → negative steer.
    // CCW → center is on the LEFT   → positive steer.
    // Active when lane is NO_LINES (2) or RECOVERING (3), or when heading
    // is extreme (|heading| > heading_center_thresh_). Scales with excess.
    double compute_center_bias() const {
        double sign = clockwise_ ? -1.0 : 1.0;
        if (lane_state_ == 2 || lane_state_ == 3) {
            return sign * center_bias_;
        }
        double h = std::abs(heading_);
        if (h > heading_center_thresh_) {
            double excess = (h - heading_center_thresh_) /
                            std::max(1e-3, 1.0 - heading_center_thresh_);
            return sign * center_bias_ * std::min(1.0, excess);
        }
        return 0.0;
    }

    // Steer bias depends on which lane we're in:
    //  - Home lane (default): current direction's bias (steer_bias_)
    //  - Pass lane (PASSING after open-loop complete): opposite-direction bias.
    // Reason: in the pass lane the robot is on the mirror side of the road,
    // so the lane-detection / motor-drift correction inverts.
    double active_steer_bias() const {
        bool in_pass_lane = (drive_state_ == DriveState::PASSING && lc_complete_);
        if (in_pass_lane) {
            return clockwise_ ? ccw_steer_bias_ : cw_steer_bias_;
        }
        return steer_bias_;
    }


    double seconds_in_state() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(now - state_entry_time_).count();
    }

    void change_state(DriveState new_state) {
        if (new_state == drive_state_) return;
        DriveState old_state = drive_state_;
        RCLCPP_INFO(this->get_logger(), "STATE: %s -> %s",
                    stateToStr(old_state), stateToStr(new_state));
        drive_state_ = new_state;
        state_entry_time_ = std::chrono::steady_clock::now();

        // Returning to home lane — bias reverts to steer_bias_ (logged for clarity)
        if (new_state == DriveState::LANE_DRIVING && old_state == DriveState::RETURNING) {
            RCLCPP_INFO(this->get_logger(), "Back in home lane — bias=%.3f", steer_bias_);
        }

        if (new_state == DriveState::PASSING) {
            tracked_angle_ = nearest_front_angle_;
            obstacle_passed_time_ = -1.0;
            obstacle_last_seen_time_ = std::chrono::steady_clock::now();
            lc_progress_ = 0.0;
            lc_blocked_ = false;
            lc_complete_ = false;
            lc_seg_start_ = std::chrono::steady_clock::now();
            front_clear_count_ = 0;
            block_clear_time_ = -1.0;
            RCLCPP_INFO(this->get_logger(), "Tracking obstacle at %.1f deg", tracked_angle_);
        }
        if (new_state == DriveState::LANE_DRIVING) {
            left_clear_count_ = 0;
        }

        // Direccionales: signal lane changes (reglamento P2/P3)
        switch (new_state) {
            case DriveState::PASSING:
                publish_direccional(pass_signal());
                break;
            case DriveState::RETURNING:
                publish_direccional(return_signal());
                break;
            case DriveState::LANE_DRIVING:
            case DriveState::SLOWING:
            case DriveState::STOPPED:
                publish_direccional(DIR_OFF);
                break;
        }
    }

    // ============================================================
    // Obstacle state machine — runs on each /obstacle_summary (~10Hz)
    // ============================================================
    void obstacle_update() {
        if (!enabled_) return;

        // === EMERGENCY STOP ===
        // During PASSING open-loop phase: 15cm (robot is moving diagonally)
        // Other states: 25cm
        double t = seconds_in_state();
        bool in_lane_change = (drive_state_ == DriveState::PASSING && !lc_complete_)
                           || (drive_state_ == DriveState::RETURNING && t < return_lane_change_time_);
        float e_thresh = in_lane_change ? 0.15f : 0.25f;
        if (front_dist_ <= e_thresh && drive_state_ != DriveState::STOPPED && !lc_blocked_) {
            RCLCPP_WARN(this->get_logger(), "EMERGENCY STOP: front=%.2fm (thresh=%.2f)",
                        front_dist_, e_thresh);
            publish_stop();
            change_state(DriveState::STOPPED);
            return;
        }

        switch (drive_state_) {
        case DriveState::LANE_DRIVING:
            if (front_dist_ < slow_dist_) {
                if (dynamic_passing_ &&
                    pass_side_dist() > clear_dist_ && !passLaneBusy()) {
                    RCLCPP_INFO(this->get_logger(),
                        "DYNAMIC: front=%.2f, %s clear (%.2f) -> IMMEDIATE PASSING",
                        front_dist_, clockwise_ ? "left" : "right", pass_side_dist());
                    change_state(DriveState::PASSING);
                } else {
                    change_state(DriveState::SLOWING);
                }
            }
            break;

        case DriveState::SLOWING:
            if (front_dist_ > slow_dist_ + 0.1) {
                change_state(DriveState::LANE_DRIVING);
            } else if (front_dist_ < stop_dist_) {
                change_state(DriveState::STOPPED);
            } else if (t > 5.0) {
                change_state(DriveState::STOPPED);
            }
            break;

        case DriveState::STOPPED:
            // Only pass if pass-side is clear AND no oncoming AND FRONT still blocked
            if (front_dist_ < slow_dist_) {
                if (pass_side_dist() > clear_dist_ && !passLaneBusy()) {
                    left_clear_count_++;
                    if (left_clear_count_ >= 3) {
                        RCLCPP_INFO(this->get_logger(),
                            "%s clear (%.2fm > %.2fm), initiating pass",
                            clockwise_ ? "Left" : "Right", pass_side_dist(), clear_dist_);
                        change_state(DriveState::PASSING);
                    }
                } else {
                    left_clear_count_ = 0;
                }
            }
            // If obstacle disappeared, resume
            if (front_dist_ > slow_dist_ + 0.1) {
                change_state(DriveState::LANE_DRIVING);
            }
            // Timeout: if stuck too long and front is not dangerous, resume
            if (t > 8.0 && front_dist_ > stop_dist_) {
                RCLCPP_WARN(this->get_logger(),
                    "STOPPED timeout (%.1fs), front=%.2f > stop=%.2f, resuming",
                    t, front_dist_, stop_dist_);
                change_state(DriveState::LANE_DRIVING);
            }
            break;

        case DriveState::PASSING:
            // ── Still in open-loop: handled in control_loop ──
            if (!lc_complete_) break;
            // ── Post lane-change: blocked by car in pass lane ──
            if (lc_blocked_) {
                if (front_dist_ > clear_dist_) {
                    front_clear_count_++;
                    if (front_clear_count_ >= 3 && block_clear_time_ < 0.0) {
                        block_clear_time_ = t;
                        RCLCPP_INFO(this->get_logger(),
                            "PASSING: pass lane clearing, waiting 2s");
                    }
                    if (block_clear_time_ > 0.0 && (t - block_clear_time_) >= 2.0) {
                        lc_blocked_ = false;
                        front_clear_count_ = 0;
                        block_clear_time_ = -1.0;
                        post_lc_start_ = std::chrono::steady_clock::now();
                        obstacle_passed_time_ = -1.0;
                        RCLCPP_INFO(this->get_logger(),
                            "PASSING: resuming overtake after 2s wait");
                    }
                } else {
                    front_clear_count_ = 0;
                    block_clear_time_ = -1.0;
                }
                if (t > 15.0) {
                    RCLCPP_WARN(this->get_logger(), "PASSING blocked timeout, returning");
                    change_state(DriveState::RETURNING);
                }
                break;
            }
            // ── In pass lane, lane following ──
            {
                double pt = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - post_lc_start_).count();
                // Car in pass lane? Check FRONT
                if (front_dist_ < stop_dist_) {
                    lc_blocked_ = true;
                    front_clear_count_ = 0;
                    block_clear_time_ = -1.0;
                    RCLCPP_WARN(this->get_logger(),
                        "PASSING: obstacle in pass lane F=%.2f pass=%.2f, pausing",
                        front_dist_, pass_side_dist());
                    break;
                }
                double min_drive = min_pass_time_ - lane_change_time_;
                if (pt > min_drive) {
                    // Dynamic mode: convention 180=front, 90=right, 270=left.
                    // CW overtake (pass lane LEFT) → obstacle on robot's RIGHT
                    //   passes through ~135° → 90° → <90° (right-rear).
                    //   Trigger as soon as the obstacle drops below 90°
                    //   (more lateral / earlier than the old 70-75° window).
                    // CCW mirror → trigger at >270° (left-rear).
                    bool angle_passed = clockwise_
                        ? (tracked_angle_ > 0.0f  && tracked_angle_ < 90.0f)
                        : (tracked_angle_ > 270.0f && tracked_angle_ < 360.0f);
                    bool return_clear = (return_side_dist() > clear_dist_);
                    if ((angle_passed || return_clear) && obstacle_passed_time_ < 0.0) {
                        obstacle_passed_time_ = pt;
                        RCLCPP_INFO(this->get_logger(),
                            "Obstacle passed (trk=%.0f, ret=%.2f), driving %.1fs more",
                            tracked_angle_, return_side_dist(), post_pass_delay_);
                    }
                    if (obstacle_passed_time_ > 0.0 && (pt - obstacle_passed_time_) >= post_pass_delay_) {
                        RCLCPP_INFO(this->get_logger(),
                            "Post-pass delay done (%.1fs), returning", post_pass_delay_);
                        change_state(DriveState::RETURNING);
                    }
                    // Lost-sight fallback: tracked obstacle hasn't been
                    // matched for obstacle_lost_timeout_ seconds — assume
                    // we've passed it, force RETURNING.
                    double lost_dt = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - obstacle_last_seen_time_).count();
                    if (lost_dt >= obstacle_lost_timeout_ && obstacle_passed_time_ < 0.0) {
                        RCLCPP_WARN(this->get_logger(),
                            "PASSING: obstacle lost from sight for %.1fs — forcing RETURNING",
                            lost_dt);
                        change_state(DriveState::RETURNING);
                    }
                }
                if (pt > 15.0) {
                    RCLCPP_WARN(this->get_logger(), "PASSING timeout, forcing RETURNING");
                    change_state(DriveState::RETURNING);
                }
            }
            break;

        case DriveState::RETURNING:
            // During open-loop lane change phase: no checks
            if (t > return_lane_change_time_) {
                // Back in right lane, resume
                change_state(DriveState::LANE_DRIVING);
            }
            if (t > 5.0) {
                change_state(DriveState::LANE_DRIVING);
            }
            break;
        }
    }

    // ============================================================
    // Track obstacles via /obstacle_zones
    // ============================================================
    void update_tracked_obstacle(const std_msgs::msg::Float32MultiArray::SharedPtr& msg) {
        const size_t stride = 8;

        // Always find the nearest front obstacle's angle (zone==1)
        float nearest_front_d = 999.0f;
        for (size_t i = 0; i + stride <= msg->data.size(); i += stride) {
            float dist = msg->data[i];
            float angle = msg->data[i + 1];
            int zone = static_cast<int>(msg->data[i + 2]);
            if (zone == 1 && dist < nearest_front_d) {
                nearest_front_d = dist;
                nearest_front_angle_ = angle;
            }
        }

        // During PASSING: track the obstacle being overtaken
        if (drive_state_ != DriveState::PASSING) return;

        float best_angle_diff = 360.0f;
        float best_angle = tracked_angle_;

        for (size_t i = 0; i + stride <= msg->data.size(); i += stride) {
            float angle = msg->data[i + 1];
            float diff = std::abs(angle - tracked_angle_);
            if (diff > 180.0f) diff = 360.0f - diff;

            if (diff < 90.0f && diff < best_angle_diff) {
                best_angle_diff = diff;
                best_angle = angle;
            }
        }

        if (best_angle_diff < 90.0f) {
            tracked_angle_ = best_angle;
            obstacle_last_seen_time_ = std::chrono::steady_clock::now();
        }
    }

    // ============================================================
    // Control loop — runs on each /lane_detection/control_ref (~20Hz)
    //
    // During lane changes (first lane_change_time_ seconds of
    // PASSING/RETURNING): OPEN-LOOP steering, ignoring lane detection.
    // After lane change complete: normal lane following.
    // ============================================================
    void control_loop() {
        if (!enabled_) return;

        double t = seconds_in_state();

        // === OPEN-LOOP LANE CHANGE: steer without lane detection ===
        if (drive_state_ == DriveState::PASSING && !lc_complete_) {
            // Steer toward pass lane: CW=left(+), CCW=right(-)
            geometry_msgs::msg::Twist twist;
            twist.linear.x = lane_change_speed_;
            twist.angular.z = (clockwise_ ? 1.0 : -1.0) * lane_change_steer_;
            cmd_vel_pub_->publish(twist);
            auto now = std::chrono::steady_clock::now();
            double seg = std::chrono::duration<double>(now - lc_seg_start_).count();
            if (seg >= lane_change_time_) {
                lc_complete_ = true;
                post_lc_start_ = std::chrono::steady_clock::now();
                RCLCPP_INFO(this->get_logger(),
                    "PASSING: lane change complete — bias %.3f -> %.3f (pass lane)",
                    steer_bias_, active_steer_bias());
            }
            log_control(t, twist.angular.z, twist.linear.x);
            return;
        }
        // Post-lane-change: blocked by car in pass lane → pause in place
        if (drive_state_ == DriveState::PASSING && lc_blocked_) {
            geometry_msgs::msg::Twist stop;
            cmd_vel_pub_->publish(stop);
            log_control(t, 0.0, 0.0);
            return;
        }
        if (drive_state_ == DriveState::RETURNING && t < return_lane_change_time_) {
            // Steer back to home lane: CW=right(-), CCW=left(+)
            geometry_msgs::msg::Twist twist;
            twist.linear.x = lane_change_speed_;
            twist.angular.z = (clockwise_ ? -1.0 : 1.0) * return_lane_change_steer_;
            cmd_vel_pub_->publish(twist);
            log_control(t, twist.angular.z, twist.linear.x);
            return;
        }

        // === NORMAL LANE FOLLOWING ===
        // Per-term weights based on lane state
        // Heading = road direction (reliable even with one line)
        // CTE = centering (depends on accurate lane positions)
        double cte_w = 1.0, head_w = 1.0, curv_w = 1.0;
        if (drive_state_ == DriveState::LANE_DRIVING || drive_state_ == DriveState::SLOWING) {
            switch (lane_state_) {
                case 0: break;  // BOTH_LINES: normal weights
                case 1:         // ONE_LINE: heading dominates, CTE still centers
                    cte_w = 0.55;
                    head_w = 1.5;
                    break;
                case 2:         // NO_LINES: mostly heading
                    cte_w = 0.15;
                    head_w = 1.0;
                    curv_w = 0.5;
                    break;
                case 3:         // RECOVERING: blending back
                    cte_w = 0.65;
                    head_w = 1.15;
                    curv_w = 0.9;
                    break;
            }
        }

        double bias = active_steer_bias();

        // Ghost-lane recovery: overlapping track curves contaminate the mask.
        // Steer AWAY from ghost side:
        //   recovery_side = +1 (ghost RIGHT) → steer LEFT (positive angular)
        //   recovery_side = -1 (ghost LEFT)  → steer RIGHT (negative angular)
        double rec_bias = static_cast<double>(recovery_side_) * recovery_bias_;
        double ctr_bias = compute_center_bias();
        double pho_bias = compute_passing_homeward_bias();

        double steer = kp_cte_ * cte_ * cte_w
                     + kp_heading_ * heading_ * head_w
                     + kff_ * curvature_ * curv_w
                     + bias + rec_bias + ctr_bias + pho_bias;

        // Confidence scaling (open-loop biases excluded — always active)
        float conf_scale = std::max(0.3f, confidence_);
        double open_loop = bias + rec_bias + ctr_bias + pho_bias;
        steer = (steer - open_loop) * conf_scale + open_loop;

        steer = std::clamp(steer, -max_angular_, max_angular_);

        // Speed based on drive state
        double speed = max_speed_;

        switch (drive_state_) {
        case DriveState::LANE_DRIVING:
            speed *= (1.0 - kv_curve_ * std::abs(curvature_));
            if (lane_state_ == 2) speed *= 0.6;
            else if (lane_state_ == 3) speed *= 0.8;
            speed = std::max(min_speed_, speed);
            break;

        case DriveState::SLOWING:
            {
                double ratio = (front_dist_ - stop_dist_) / (slow_dist_ - stop_dist_);
                ratio = std::clamp(ratio, 0.0, 1.0);
                speed *= ratio;
            }
            break;

        case DriveState::STOPPED:
            speed = 0.0;
            steer = 0.0;
            break;

        case DriveState::PASSING:
            // After lane change: in pass lane with lane following.
            // Phase A: settle for passing_boost_delay seconds at max_speed.
            // Phase B: boost to passing_boost_speed (overtake the obstacle).
            if (lc_complete_ && !lc_blocked_) {
                auto now = std::chrono::steady_clock::now();
                double pt = std::chrono::duration<double>(now - post_lc_start_).count();
                speed = (pt < passing_boost_delay_) ? max_speed_ : passing_boost_speed_;
                speed *= (1.0 - kv_curve_ * std::abs(curvature_));
                speed = std::max(min_speed_, speed);
            } else if (lc_blocked_) {
                speed = 0.0;  // paused (other branch publishes stop already)
            }
            break;

        case DriveState::RETURNING:
            // After lane change: driving back to home lane with lane following
            // (dynamic mode — full speed, no slow-down).
            speed *= (1.0 - kv_curve_ * std::abs(curvature_));
            speed = std::max(min_speed_, speed);
            break;
        }

        speed = std::max(0.0, speed);

        geometry_msgs::msg::Twist twist;
        twist.linear.x = speed;
        twist.angular.z = steer;
        cmd_vel_pub_->publish(twist);

        log_control(t, steer, speed);
    }

    void log_control(double t, double steer, double speed) {
        static int log_cnt = 0;
        if (++log_cnt % 30 == 0) {
            RCLCPP_INFO(this->get_logger(),
                "[%s t=%.1f] az=%.3f vx=%.3f F=%.2f L=%.2f R=%.2f trk=%.0f",
                stateToStr(drive_state_), t, steer, speed,
                front_dist_, left_dist_, right_dist_, tracked_angle_);
        }
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MasterObstacles>());
    rclcpp::shutdown();
    return 0;
}
