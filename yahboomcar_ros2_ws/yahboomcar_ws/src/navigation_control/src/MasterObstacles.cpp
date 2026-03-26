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
//   /cmd_vel (Twist) — steering + velocity
//
// State machine:
//   LANE_DRIVING → SLOWING → STOPPED → PASSING → RETURNING → LANE_DRIVING
//
// PASSING/RETURNING use open-loop steering during lane change phase,
// then resume lane following once in the new lane.
//
// Zones (front=180°): RIGHT=70-150°, FRONT=150-210°, LEFT=210-290°
// Flow: circula DERECHA, rebasa por IZQUIERDA (como en Mexico)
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
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>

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
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr obstacle_summary_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr obstacle_zones_sub_;

    // Publisher
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

    // State from lane detection
    float cte_ = 0.0f;
    float heading_ = 0.0f;
    float curvature_ = 0.0f;
    float confidence_ = 0.0f;
    uint8_t lane_state_ = 0;
    bool enabled_ = false;

    // === Kalman filter for steering (Rojas kinematic model) ===
    // State: expected steering. Prediction: steering stays same.
    // Low confidence → trust prediction (previous steer), ignore noisy measurement.
    // High confidence → trust measurement (lane detection).
    float kalman_steer_ = 0.0f;
    float kalman_P_ = 1.0f;

    // === Lane following gains ===
    double kp_cte_;
    double kp_heading_;
    double kff_;
    double max_speed_;
    double kv_curve_;
    double max_angular_;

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

    // === Obstacle avoidance params ===
    double slow_dist_;
    double stop_dist_;
    double clear_dist_;
    double min_pass_time_;
    double lane_change_time_;   // seconds of open-loop steering per lane change
    double lane_change_steer_;  // angular vel during open-loop (rad/s, positive=left)
    double return_lane_change_time_; // seconds of open-loop steering for RETURNING (separate from PASSING)
    double post_pass_delay_;    // seconds to keep driving after detecting obstacle passed

public:
    MasterObstacles() : Node("master_control") {
        // Lane following params
        this->declare_parameter("kp_cte", 1.3);
        this->declare_parameter("kp_heading", 0.6);
        this->declare_parameter("kff", 0.5);
        this->declare_parameter("max_speed", 0.26);
        this->declare_parameter("kv_curve", 0.85);
        this->declare_parameter("max_angular", 1.0);
        this->declare_parameter("enabled", false);

        // Obstacle avoidance params
        this->declare_parameter("slow_dist", 1.0);
        this->declare_parameter("stop_dist", 0.6);
        this->declare_parameter("clear_dist", 0.8);
        this->declare_parameter("min_pass_time", 7.0);
        this->declare_parameter("lane_change_time", 3.0);
        this->declare_parameter("lane_change_steer", 0.4);
        this->declare_parameter("return_lane_change_time", 3.0);
        this->declare_parameter("post_pass_delay", 1.0);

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
                update_tracked_obstacle(msg);
            });

        cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);

        state_entry_time_ = std::chrono::steady_clock::now();

        RCLCPP_INFO(this->get_logger(),
            "Master v3 (Obstacles): speed=%.2f slow=%.2f stop=%.2f "
            "lc_time=%.1f lc_steer=%.2f min_pass=%.1f",
            max_speed_, slow_dist_, stop_dist_,
            lane_change_time_, lane_change_steer_, min_pass_time_);
    }

private:
    void load_params() {
        kp_cte_ = this->get_parameter("kp_cte").as_double();
        kp_heading_ = this->get_parameter("kp_heading").as_double();
        kff_ = this->get_parameter("kff").as_double();
        max_speed_ = this->get_parameter("max_speed").as_double();
        kv_curve_ = this->get_parameter("kv_curve").as_double();
        max_angular_ = this->get_parameter("max_angular").as_double();
        enabled_ = this->get_parameter("enabled").as_bool();

        slow_dist_ = this->get_parameter("slow_dist").as_double();
        stop_dist_ = this->get_parameter("stop_dist").as_double();
        clear_dist_ = this->get_parameter("clear_dist").as_double();
        min_pass_time_ = this->get_parameter("min_pass_time").as_double();
        lane_change_time_ = this->get_parameter("lane_change_time").as_double();
        lane_change_steer_ = this->get_parameter("lane_change_steer").as_double();
        return_lane_change_time_ = this->get_parameter("return_lane_change_time").as_double();
        post_pass_delay_ = this->get_parameter("post_pass_delay").as_double();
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
            else if (name == "kv_curve") kv_curve_ = p.as_double();
            else if (name == "max_angular") max_angular_ = p.as_double();
            else if (name == "enabled") {
                enabled_ = p.as_bool();
                if (!enabled_) {
                    publish_stop();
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
            else if (name == "post_pass_delay") post_pass_delay_ = p.as_double();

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

    double seconds_in_state() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(now - state_entry_time_).count();
    }

    void change_state(DriveState new_state) {
        if (new_state == drive_state_) return;
        RCLCPP_INFO(this->get_logger(), "STATE: %s -> %s",
                    stateToStr(drive_state_), stateToStr(new_state));
        drive_state_ = new_state;
        state_entry_time_ = std::chrono::steady_clock::now();

        if (new_state == DriveState::PASSING) {
            tracked_angle_ = nearest_front_angle_;
            obstacle_passed_time_ = -1.0;
            RCLCPP_INFO(this->get_logger(), "Tracking obstacle at %.1f deg", tracked_angle_);
        }
        if (new_state == DriveState::LANE_DRIVING) {
            left_clear_count_ = 0;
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
        bool in_lane_change = (drive_state_ == DriveState::PASSING && t < lane_change_time_)
                           || (drive_state_ == DriveState::RETURNING && t < return_lane_change_time_);
        float e_thresh = in_lane_change ? 0.15f : 0.25f;
        if (front_dist_ <= e_thresh && drive_state_ != DriveState::STOPPED) {
            RCLCPP_WARN(this->get_logger(), "EMERGENCY STOP: front=%.2fm (thresh=%.2f)",
                        front_dist_, e_thresh);
            publish_stop();
            change_state(DriveState::STOPPED);
            return;
        }

        switch (drive_state_) {
        case DriveState::LANE_DRIVING:
            if (front_dist_ < slow_dist_) {
                change_state(DriveState::SLOWING);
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
            // Only pass if LEFT is clear AND FRONT still blocked
            if (front_dist_ < slow_dist_) {
                if (left_dist_ > clear_dist_) {
                    left_clear_count_++;
                    if (left_clear_count_ >= 3) {
                        RCLCPP_INFO(this->get_logger(),
                            "Left clear (%.2fm > %.2fm), initiating pass", left_dist_, clear_dist_);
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
            // During open-loop lane change phase: no checks (just let robot steer left)
            if (t > lane_change_time_) {
                // Now in left lane, driving with lane following
                // Check if min_pass_time has elapsed before allowing return
                if (t > min_pass_time_) {
                    // NEW obstacle in front? stop
                    if (front_dist_ < stop_dist_) {
                        RCLCPP_WARN(this->get_logger(), "Obstacle in front during PASSING, stopping");
                        publish_stop();
                        change_state(DriveState::STOPPED);
                        break;
                    }
                    // Detect obstacle passed: by angle (70-75°, last 5° of RIGHT zone) OR right side clear
                    bool angle_passed = (tracked_angle_ >= 70.0f && tracked_angle_ <= 75.0f);
                    bool right_clear = (right_dist_ > clear_dist_);
                    if ((angle_passed || right_clear) && obstacle_passed_time_ < 0.0) {
                        obstacle_passed_time_ = t;
                        RCLCPP_INFO(this->get_logger(),
                            "Obstacle detected as passed (trk=%.0f, R=%.2f), driving %.1fs more",
                            tracked_angle_, right_dist_, post_pass_delay_);
                    }
                    // After delay: actually return
                    if (obstacle_passed_time_ > 0.0 && (t - obstacle_passed_time_) >= post_pass_delay_) {
                        RCLCPP_INFO(this->get_logger(),
                            "Post-pass delay done (%.1fs), returning", post_pass_delay_);
                        change_state(DriveState::RETURNING);
                    }
                }
            }
            if (t > 15.0) {
                RCLCPP_WARN(this->get_logger(), "PASSING timeout, forcing RETURNING");
                change_state(DriveState::RETURNING);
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

            if (diff < 70.0f && diff < best_angle_diff) {
                best_angle_diff = diff;
                best_angle = angle;
            }
        }

        if (best_angle_diff < 70.0f) {
            tracked_angle_ = best_angle;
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
        if (drive_state_ == DriveState::PASSING && t < lane_change_time_) {
            // Steer LEFT: positive angular.z, slow speed
            geometry_msgs::msg::Twist twist;
            twist.linear.x = max_speed_ * 0.5;
            twist.angular.z = lane_change_steer_;
            cmd_vel_pub_->publish(twist);
            log_control(t, twist.angular.z, twist.linear.x);
            return;
        }
        if (drive_state_ == DriveState::RETURNING && t < return_lane_change_time_) {
            // Steer RIGHT: negative angular.z, slow speed
            geometry_msgs::msg::Twist twist;
            twist.linear.x = max_speed_ * 0.5;
            twist.angular.z = -lane_change_steer_;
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

        double raw_steer = kp_cte_ * cte_ * cte_w
                         + kp_heading_ * heading_ * head_w
                         + kff_ * curvature_ * curv_w;
        raw_steer = std::clamp(raw_steer, -max_angular_, max_angular_);

        // Kalman filter (Rojas kinematic model):
        // Predict: steering stays same. Update: weighted by confidence.
        // High confidence → follow lane detection. Low → keep previous steering.
        float Q = 0.02f;   // process noise (steering changes gradually)
        float R = 0.05f / std::max(0.1f, confidence_);  // measurement noise (high when low confidence)
        float P_pred = kalman_P_ + Q;
        float K = P_pred / (P_pred + R);
        kalman_steer_ = kalman_steer_ + K * ((float)raw_steer - kalman_steer_);
        kalman_P_ = (1.0f - K) * P_pred;

        double steer = (double)kalman_steer_;

        // Speed based on drive state
        double speed = max_speed_;

        switch (drive_state_) {
        case DriveState::LANE_DRIVING:
            speed *= (1.0 - kv_curve_ * std::abs(curvature_));
            if (lane_state_ == 2) speed *= 0.6;
            else if (lane_state_ == 3) speed *= 0.8;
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
            // After lane change: driving in left lane with lane following
            speed *= 0.4;
            break;

        case DriveState::RETURNING:
            // After lane change: driving in right lane with lane following
            speed *= 0.4;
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
