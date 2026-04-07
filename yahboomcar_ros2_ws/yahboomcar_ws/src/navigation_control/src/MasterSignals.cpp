// ============================================================
// MasterSignals.cpp — APEX Controller for Prueba 1 (Señales de tránsito)
//
// Lane following (same as Master.cpp) + stop at traffic signals.
// When a stop sign or crosswalk is confirmed, the robot:
//   1. Stops completely
//   2. Waits 5 seconds (per reglamento)
//   3. Resumes lane following
//   4. Enters cooldown to prevent re-triggering on same element
//
// NO obstacles in Prueba 1 — only lane following + signal response.
//
// Subscribes:
//   /lane_detection/control_ref (Vector3)  — CTE, heading, curvature
//   /lane_detection/lane_state  (UInt8)    — lane state
//   /lane_detection/confidence  (Float32)  — detection confidence
//   /traffic/stop_sign          (Bool)     — stop sign detected
//   /traffic/crosswalk          (Bool)     — crosswalk detected
//
// Publishes:
//   /cmd_vel (Twist)               — steering + velocity
//   /direccionales/cmd (UInt8)     — turn signals: 0=OFF 1=L 2=R 3=HAZARD
//                                    HAZARD on APPROACHING+WAITING for stop signs
//                                    (reglamento: -5s reward for hazards at stop)
//
// States:
//   DRIVING → STOPPING → WAITING → RESUMING → DRIVING
//
// CW/CCW direction supported (steer_bias per direction).
// ============================================================

#include <cmath>
#include <algorithm>
#include <chrono>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/bool.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>

enum class SignalState {
    DRIVING,      // Normal lane following
    APPROACHING,  // Detected sign — crawl forward to get closer
    WAITING,      // Stopped, counting 5 seconds
    RESUMING      // Back to cruise (cooldown, ignoring detections)
};

static const char* stateStr(SignalState s) {
    switch (s) {
        case SignalState::DRIVING:     return "DRIVING";
        case SignalState::APPROACHING: return "APPROACHING";
        case SignalState::WAITING:     return "WAITING";
        case SignalState::RESUMING:    return "RESUMING";
    }
    return "?";
}

class MasterSignals : public rclcpp::Node {
private:
    // --- Subscribers ---
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr ref_sub_;
    rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr lane_state_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr confidence_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr stop_sign_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr crosswalk_sub_;

    // --- Publishers ---
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr direccional_pub_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

    // --- Direccionales (turn-signal) protocol ---
    static constexpr uint8_t DIR_OFF    = 0;
    static constexpr uint8_t DIR_LEFT   = 1;
    static constexpr uint8_t DIR_RIGHT  = 2;
    static constexpr uint8_t DIR_HAZARD = 3;
    uint8_t last_direccional_ = DIR_OFF;

    // --- Lane detection state ---
    float cte_ = 0.0f;
    float heading_ = 0.0f;
    float curvature_ = 0.0f;
    float confidence_ = 0.0f;
    uint8_t lane_state_ = 0;
    bool enabled_ = false;

    // --- Lane following gains (same as Master.cpp) ---
    double kp_cte_;
    double kp_heading_;
    double kff_;
    double max_speed_;
    double min_speed_;
    double kv_curve_;
    double max_angular_;
    double steer_bias_;
    double cw_steer_bias_;
    double ccw_steer_bias_;
    bool clockwise_;

    // --- Signal detection state ---
    bool stop_sign_detected_ = false;
    bool crosswalk_detected_ = false;
    SignalState signal_state_ = SignalState::DRIVING;
    std::chrono::steady_clock::time_point state_entry_time_;
    std::string current_trigger_;  // "STOP" or "CROSSWALK"

    // --- Signal params ---
    double wait_time_;       // seconds to wait at signal (reglamento: 5s)
    double cooldown_time_;   // seconds after resume before next detection
    double resume_ramp_;     // seconds to ramp back to full speed
    double approach_time_;   // seconds to crawl forward after detection
    double approach_speed_;  // speed during approach (slow crawl)

    // --- Counters (for scoring info) ---
    int stop_sign_count_ = 0;
    int crosswalk_count_ = 0;

public:
    MasterSignals() : Node("master_control") {
        // Lane following params
        declare_parameter("kp_cte", 1.7);
        declare_parameter("kp_heading", 0.35);
        declare_parameter("kff", 0.0);
        declare_parameter("max_speed", 0.20);
        declare_parameter("min_speed", 0.08);
        declare_parameter("kv_curve", 0.85);
        declare_parameter("max_angular", 1.0);
        declare_parameter("steer_bias", -0.04);
        declare_parameter("ccw_steer_bias", 0.08);
        declare_parameter("clockwise", true);
        declare_parameter("enabled", false);

        // Signal params
        declare_parameter("wait_time", 5.0);
        declare_parameter("cooldown_time", 5.0);
        declare_parameter("resume_ramp", 1.0);
        declare_parameter("approach_time", 2.0);   // seconds crawling toward sign
        declare_parameter("approach_speed", 0.15);  // m/s during approach

        load_params();

        param_cb_handle_ = add_on_set_parameters_callback(
            std::bind(&MasterSignals::on_param_change, this, std::placeholders::_1));

        // --- Lane detection subscriptions ---
        ref_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            "/lane_detection/control_ref", 1,
            [this](const geometry_msgs::msg::Vector3::SharedPtr msg) {
                cte_ = msg->x;
                heading_ = msg->y;
                curvature_ = msg->z;
                control_loop();
            });

        lane_state_sub_ = create_subscription<std_msgs::msg::UInt8>(
            "/lane_detection/lane_state", 1,
            [this](const std_msgs::msg::UInt8::SharedPtr msg) {
                lane_state_ = msg->data;
            });

        confidence_sub_ = create_subscription<std_msgs::msg::Float32>(
            "/lane_detection/confidence", 1,
            [this](const std_msgs::msg::Float32::SharedPtr msg) {
                confidence_ = msg->data;
            });

        // --- Traffic detection subscriptions (latch: only set true, never clear) ---
        stop_sign_sub_ = create_subscription<std_msgs::msg::Bool>(
            "/traffic/stop_sign", 1,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                if (msg->data) stop_sign_detected_ = true;
            });

        crosswalk_sub_ = create_subscription<std_msgs::msg::Bool>(
            "/traffic/crosswalk", 1,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                if (msg->data) crosswalk_detected_ = true;
            });

        cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
        direccional_pub_ = create_publisher<std_msgs::msg::UInt8>("/direccionales/cmd", 10);

        state_entry_time_ = std::chrono::steady_clock::now();

        RCLCPP_INFO(get_logger(),
            "MasterSignals (Prueba 1): speed=%.2f wait=%.1fs cooldown=%.1fs dir=%s",
            max_speed_, wait_time_, cooldown_time_, clockwise_ ? "CW" : "CCW");
    }

    ~MasterSignals() {
        geometry_msgs::msg::Twist stop;
        cmd_vel_pub_->publish(stop);
        publish_direccional(DIR_OFF);
        RCLCPP_INFO(get_logger(), "Shutting down — stop sent. Detections: STOP=%d CROSS=%d",
                    stop_sign_count_, crosswalk_count_);
    }

private:
    double seconds_in_state() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(now - state_entry_time_).count();
    }

    // Publish direccional command (only when value changes)
    void publish_direccional(uint8_t cmd) {
        if (cmd == last_direccional_) return;
        std_msgs::msg::UInt8 msg;
        msg.data = cmd;
        direccional_pub_->publish(msg);
        last_direccional_ = cmd;
    }

    void change_state(SignalState new_state) {
        RCLCPP_INFO(get_logger(), "State: %s -> %s (STOP=%d CROSS=%d)",
                    stateStr(signal_state_), stateStr(new_state),
                    stop_sign_count_, crosswalk_count_);
        signal_state_ = new_state;
        state_entry_time_ = std::chrono::steady_clock::now();

        // Hazard ON during APPROACHING + WAITING (reglamento: -5s reward
        // for activating intermittentes when stopping at stop sign).
        // OFF for normal driving and resume.
        switch (new_state) {
            case SignalState::APPROACHING:
            case SignalState::WAITING:
                publish_direccional(DIR_HAZARD);
                break;
            case SignalState::DRIVING:
            case SignalState::RESUMING:
                publish_direccional(DIR_OFF);
                break;
        }
    }

    // ============================================================
    // Control loop — same lane-following as Master.cpp + signal FSM
    // ============================================================
    void control_loop() {
        if (!enabled_) return;

        auto now_time = seconds_in_state();

        switch (signal_state_) {
        case SignalState::DRIVING: {
            // Check for latched detections
            if (stop_sign_detected_) {
                stop_sign_detected_ = false;
                current_trigger_ = "STOP";
                stop_sign_count_++;
                RCLCPP_WARN(get_logger(), "STOP SIGN #%d — approaching (%.1fs at %.2f m/s)",
                            stop_sign_count_, approach_time_, approach_speed_);
                change_state(SignalState::APPROACHING);
                return;
            }
            if (crosswalk_detected_) {
                crosswalk_detected_ = false;
                current_trigger_ = "CROSSWALK";
                crosswalk_count_++;
                RCLCPP_WARN(get_logger(), "CROSSWALK #%d — approaching (%.1fs at %.2f m/s)",
                            crosswalk_count_, approach_time_, approach_speed_);
                change_state(SignalState::APPROACHING);
                return;
            }
            lane_follow();
            break;
        }

        case SignalState::APPROACHING: {
            // Crawl forward slowly to get closer to the sign
            if (now_time < approach_time_) {
                // Keep lane following but at approach_speed_
                lane_follow_at(approach_speed_);
            } else {
                // Close enough — full stop
                publish_stop();
                RCLCPP_WARN(get_logger(), "Stopped at %s — waiting %.1fs",
                            current_trigger_.c_str(), wait_time_);
                change_state(SignalState::WAITING);
            }
            break;
        }

        case SignalState::WAITING: {
            publish_stop();
            if (now_time >= wait_time_) {
                RCLCPP_INFO(get_logger(), "%.1fs waited at %s — resuming",
                            wait_time_, current_trigger_.c_str());
                change_state(SignalState::RESUMING);
            }
            break;
        }

        case SignalState::RESUMING: {
            double ramp = std::min(1.0, now_time / std::max(0.1, resume_ramp_));
            lane_follow(ramp);

            // Drain latched detections during cooldown
            stop_sign_detected_ = false;
            crosswalk_detected_ = false;

            if (now_time >= cooldown_time_) {
                RCLCPP_INFO(get_logger(), "Cooldown done — back to DRIVING");
                change_state(SignalState::DRIVING);
            }
            break;
        }
        }
    }

    // ============================================================
    // Lane following — identical to Master.cpp
    // ============================================================
    void lane_follow(double speed_scale = 1.0) {
        double cte_w = 1.0, head_w = 1.0, curv_w = 1.0;
        switch (lane_state_) {
            case 0: break;
            case 1: cte_w = 0.55; head_w = 1.5; break;
            case 2: cte_w = 0.15; head_w = 1.0; curv_w = 0.5; break;
            case 3: cte_w = 0.65; head_w = 1.15; curv_w = 0.9; break;
        }

        double steer = kp_cte_ * cte_ * cte_w
                     + kp_heading_ * heading_ * head_w
                     + kff_ * curvature_ * curv_w
                     + steer_bias_;

        float conf_scale = std::max(0.3f, confidence_);
        steer = (steer - steer_bias_) * conf_scale + steer_bias_;
        steer = std::clamp(steer, -max_angular_, max_angular_);

        double speed = max_speed_;
        speed *= (1.0 - kv_curve_ * std::abs(curvature_));
        if (lane_state_ == 2) speed *= 0.6;
        else if (lane_state_ == 3) speed *= 0.8;
        speed = std::max(min_speed_, speed);

        // Apply speed scale (for ramp-up during RESUMING)
        speed *= speed_scale;

        geometry_msgs::msg::Twist twist;
        twist.linear.x = speed;
        twist.angular.z = steer;
        cmd_vel_pub_->publish(twist);
    }

    // Lane follow at a fixed speed (for approaching signs)
    void lane_follow_at(double fixed_speed) {
        double cte_w = 1.0, head_w = 1.0, curv_w = 1.0;
        switch (lane_state_) {
            case 0: break;
            case 1: cte_w = 0.55; head_w = 1.5; break;
            case 2: cte_w = 0.15; head_w = 1.0; curv_w = 0.5; break;
            case 3: cte_w = 0.65; head_w = 1.15; curv_w = 0.9; break;
        }

        double steer = kp_cte_ * cte_ * cte_w
                     + kp_heading_ * heading_ * head_w
                     + kff_ * curvature_ * curv_w
                     + steer_bias_;

        float conf_scale = std::max(0.3f, confidence_);
        steer = (steer - steer_bias_) * conf_scale + steer_bias_;
        steer = std::clamp(steer, -max_angular_, max_angular_);

        geometry_msgs::msg::Twist twist;
        twist.linear.x = fixed_speed;
        twist.angular.z = steer;
        cmd_vel_pub_->publish(twist);
    }

    void publish_stop() {
        geometry_msgs::msg::Twist stop;
        cmd_vel_pub_->publish(stop);
    }

    // ============================================================
    // Parameters
    // ============================================================
    void load_params() {
        kp_cte_ = get_parameter("kp_cte").as_double();
        kp_heading_ = get_parameter("kp_heading").as_double();
        kff_ = get_parameter("kff").as_double();
        max_speed_ = get_parameter("max_speed").as_double();
        min_speed_ = get_parameter("min_speed").as_double();
        kv_curve_ = get_parameter("kv_curve").as_double();
        max_angular_ = get_parameter("max_angular").as_double();
        steer_bias_ = get_parameter("steer_bias").as_double();
        ccw_steer_bias_ = get_parameter("ccw_steer_bias").as_double();
        cw_steer_bias_ = steer_bias_;
        clockwise_ = get_parameter("clockwise").as_bool();
        enabled_ = get_parameter("enabled").as_bool();

        // Apply direction-specific bias
        if (!clockwise_) steer_bias_ = ccw_steer_bias_;

        wait_time_ = get_parameter("wait_time").as_double();
        cooldown_time_ = get_parameter("cooldown_time").as_double();
        resume_ramp_ = get_parameter("resume_ramp").as_double();
        approach_time_ = get_parameter("approach_time").as_double();
        approach_speed_ = get_parameter("approach_speed").as_double();
    }

    rcl_interfaces::msg::SetParametersResult on_param_change(
            const std::vector<rclcpp::Parameter>& params) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;
        for (const auto& p : params) {
            const auto& n = p.get_name();
            if (n == "kp_cte") kp_cte_ = p.as_double();
            else if (n == "kp_heading") kp_heading_ = p.as_double();
            else if (n == "kff") kff_ = p.as_double();
            else if (n == "max_speed") max_speed_ = p.as_double();
            else if (n == "min_speed") min_speed_ = p.as_double();
            else if (n == "kv_curve") kv_curve_ = p.as_double();
            else if (n == "max_angular") max_angular_ = p.as_double();
            else if (n == "steer_bias") {
                steer_bias_ = p.as_double();
                if (clockwise_) cw_steer_bias_ = steer_bias_;
                else ccw_steer_bias_ = steer_bias_;
            }
            else if (n == "ccw_steer_bias") ccw_steer_bias_ = p.as_double();
            else if (n == "clockwise") {
                clockwise_ = p.as_bool();
                steer_bias_ = clockwise_ ? cw_steer_bias_ : ccw_steer_bias_;
            }
            else if (n == "enabled") {
                enabled_ = p.as_bool();
                if (!enabled_) {
                    publish_stop();
                    publish_direccional(DIR_OFF);
                }
            }
            else if (n == "wait_time") wait_time_ = p.as_double();
            else if (n == "cooldown_time") cooldown_time_ = p.as_double();
            else if (n == "resume_ramp") resume_ramp_ = p.as_double();
            else if (n == "approach_time") approach_time_ = p.as_double();
            else if (n == "approach_speed") approach_speed_ = p.as_double();
            RCLCPP_INFO(get_logger(), "Param '%s' = %s", n.c_str(), p.value_to_string().c_str());
        }
        return result;
    }
};

// ============================================================
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MasterSignals>());
    rclcpp::shutdown();
    return 0;
}
