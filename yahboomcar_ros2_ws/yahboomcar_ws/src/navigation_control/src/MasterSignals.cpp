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
//   /lane_detection/control_ref   (Vector3)  — CTE, heading, curvature
//   /lane_detection/lane_state    (UInt8)    — lane state
//   /lane_detection/confidence    (Float32)  — detection confidence
//   /traffic/stop_sign            (Bool)     — stop sign detected (latch)
//   /traffic/crosswalk            (Bool)     — crosswalk detected  (latch)
//   /traffic/stop_distance        (Float32)  — meters to stop sign (-1=none)
//   /traffic/crosswalk_distance   (Float32)  — meters to crosswalk (-1=none)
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
#include <std_msgs/msg/int8.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>

enum class SignalState {
    DRIVING,        // Normal lane following
    TRACKING_STOP,  // Stop sign seen — KEEP DRIVING normal until lost_sight,
                    // then transition to WAITING (no slow-crawl phase, no hazards)
    APPROACHING,    // Crosswalk only — crawl forward until distance trigger
    WAITING,        // Stopped, counting 5 seconds (hazards ON)
    RESUMING        // Back to cruise (cooldown, ignoring detections)
};

static const char* stateStr(SignalState s) {
    switch (s) {
        case SignalState::DRIVING:       return "DRIVING";
        case SignalState::TRACKING_STOP: return "TRACKING_STOP";
        case SignalState::APPROACHING:   return "APPROACHING";
        case SignalState::WAITING:       return "WAITING";
        case SignalState::RESUMING:      return "RESUMING";
    }
    return "?";
}

class MasterSignals : public rclcpp::Node {
private:
    // --- Subscribers ---
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr ref_sub_;
    rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr lane_state_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr confidence_sub_;
    rclcpp::Subscription<std_msgs::msg::Int8>::SharedPtr recovery_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr stop_sign_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr crosswalk_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr stop_distance_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr crosswalk_distance_sub_;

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
    int8_t recovery_side_ = 0;  // ghost-lane recovery: -1=steer right, +1=steer left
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
    bool motors_armed_;  // Safety: gate cmd_vel output. FSM still runs (lights work)
                         // but robot doesn't move until armed.

    // --- Signal detection state ---
    bool stop_sign_detected_ = false;     // latched: rising-edge for DRIVING
    bool crosswalk_detected_ = false;     // latched: rising-edge for DRIVING
    bool stop_sign_visible_ = false;      // current: live state for APPROACHING
    bool crosswalk_visible_ = false;      // current: live state for APPROACHING
    // Per-trigger last-visible timestamps. MUST be separate: when approaching a
    // stop sign that has a crosswalk right next to it, the crosswalk stays visible
    // longer (lower in frame), so a shared timer would never expire for the stop
    // sign and lost_sight would never trigger — forcing max_time to cut instead,
    // which brakes the robot ~60 cm before the real stop line.
    std::chrono::steady_clock::time_point stop_last_visible_;
    std::chrono::steady_clock::time_point crosswalk_last_visible_;
    SignalState signal_state_ = SignalState::DRIVING;
    std::chrono::steady_clock::time_point state_entry_time_;
    std::string current_trigger_;  // "STOP" or "CROSSWALK"
    bool return_to_stop_tracking_ = false;  // crosswalk interrupted TRACKING_STOP

    // --- Distance from traffic_detector (-1.0 = no detection this frame) ---
    float stop_distance_m_ = -1.0f;
    float crosswalk_distance_m_ = -1.0f;

    // --- Signal params ---
    double wait_time_;        // seconds to wait at signal (reglamento: 5s)
    double cooldown_time_;    // seconds after resume before next detection
    double resume_ramp_;      // seconds to ramp back to full speed
    double approach_time_;    // MAX seconds to crawl forward (safety bound)
    double approach_speed_;   // speed during approach (slow crawl)
    double lost_sight_time_;       // stop sign: seconds without seeing before stop
    double cross_lost_sight_time_; // crosswalk: same but shorter (ground marking)
    double stop_distance_target_;       // m — stop when stop-sign distance <= this
    double crosswalk_distance_target_;  // m — stop when crosswalk closer than this
    double recovery_bias_;              // steer bias when ghost lane detected
    double center_bias_;                // open-loop bias toward loop center when lost
    double heading_center_thresh_;      // |heading| above this triggers center bias

    // --- Counters (for scoring info) ---
    int stop_sign_count_ = 0;
    int crosswalk_count_ = 0;

public:
    MasterSignals() : Node("master_control") {
        // Lane following params
        declare_parameter("kp_cte", 1.7);
        declare_parameter("kp_heading", 0.35);
        declare_parameter("kff", 0.0);
        declare_parameter("max_speed", 0.25);
        declare_parameter("min_speed", 0.08);
        declare_parameter("kv_curve", 0.85);
        declare_parameter("max_angular", 1.0);
        declare_parameter("steer_bias", -0.02);
        declare_parameter("ccw_steer_bias", 0.08);
        declare_parameter("clockwise", true);
        declare_parameter("enabled", false);
        declare_parameter("motors_armed", false);  // Safety default: motors OFF

        // Signal params
        declare_parameter("wait_time", 5.0);
        declare_parameter("cooldown_time", 5.0);
        declare_parameter("resume_ramp", 1.0);
        declare_parameter("approach_time", 10.0);   // MAX seconds crawling (safety
                                                    // upper bound only — nominal
                                                    // stop is lost_sight_time)
        declare_parameter("approach_speed", 0.20);  // m/s during approach
        declare_parameter("lost_sight_time", 1.45);      // stop sign: 1.45s * 0.20 m/s = 0.29m blind travel
        declare_parameter("cross_lost_sight_time", 0.75); // crosswalk: ground marking disappears sooner

        // Distance triggers (per reglamento Prueba 1: stop within 30cm)
        // Stop-sign: primary trigger — LOST_SIGHT / MAX_TIME are fallbacks.
        // Crosswalk: primary trigger — stop before reaching marking.
        declare_parameter("stop_distance_target", 0.30);
        declare_parameter("crosswalk_distance_target", 0.10);

        // Ghost-lane recovery bias: corrective steer when U-Net mask has
        // dispersion (overlapping track curves). Matches P2 obstacles.
        declare_parameter("recovery_bias", 0.12);
        // Open-loop center bias: when the lane is lost (NO_LINES /
        // RECOVERING) or heading is extreme, push steer toward the loop
        // center (right for CW, left for CCW). Works as a safety net on
        // external curves where the outer line leaves the frame.
        declare_parameter("center_bias", 0.20);
        declare_parameter("heading_center_thresh", 0.65);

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

        recovery_sub_ = create_subscription<std_msgs::msg::Int8>(
            "/lane_detection/recovery_side", 1,
            [this](const std_msgs::msg::Int8::SharedPtr msg) {
                recovery_side_ = msg->data;
            });

        // --- Traffic detection subscriptions ---
        // Two flags per detection:
        //   - _detected_  : LATCHED rising edge — DRIVING uses this to trigger APPROACHING
        //   - _visible_   : CURRENT live state — APPROACHING uses this for lost-sight
        stop_sign_sub_ = create_subscription<std_msgs::msg::Bool>(
            "/traffic/stop_sign", 1,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                stop_sign_visible_ = msg->data;
                if (msg->data) {
                    stop_sign_detected_ = true;
                    stop_last_visible_ = std::chrono::steady_clock::now();
                }
            });

        crosswalk_sub_ = create_subscription<std_msgs::msg::Bool>(
            "/traffic/crosswalk", 1,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                crosswalk_visible_ = msg->data;
                if (msg->data) {
                    crosswalk_detected_ = true;
                    crosswalk_last_visible_ = std::chrono::steady_clock::now();
                }
            });

        // Distance topics from traffic_detector. -1.0 = no detection this frame.
        // We always store the latest reading and the APPROACHING state checks
        // dist > 0 before triggering, so stale -1 publications don't fire.
        stop_distance_sub_ = create_subscription<std_msgs::msg::Float32>(
            "/traffic/stop_distance", 1,
            [this](const std_msgs::msg::Float32::SharedPtr msg) {
                stop_distance_m_ = msg->data;
            });

        crosswalk_distance_sub_ = create_subscription<std_msgs::msg::Float32>(
            "/traffic/crosswalk_distance", 1,
            [this](const std_msgs::msg::Float32::SharedPtr msg) {
                crosswalk_distance_m_ = msg->data;
            });

        cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
        direccional_pub_ = create_publisher<std_msgs::msg::UInt8>("/direccionales/cmd", 10);

        state_entry_time_ = std::chrono::steady_clock::now();

        RCLCPP_INFO(get_logger(),
            "MasterSignals (Prueba 1): speed=%.2f wait=%.1fs cooldown=%.1fs dir=%s motors=%s",
            max_speed_, wait_time_, cooldown_time_, clockwise_ ? "CW" : "CCW",
            motors_armed_ ? "ARMED" : "SAFE");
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

        // Reset lost-sight timer when entering APPROACHING or TRACKING_STOP —
        // the detection that triggered us was just confirmed, so the sign IS
        // visible NOW.
        if (new_state == SignalState::APPROACHING ||
            new_state == SignalState::TRACKING_STOP) {
            auto now_pt = std::chrono::steady_clock::now();
            if (current_trigger_ == "STOP") stop_last_visible_ = now_pt;
            else crosswalk_last_visible_ = now_pt;
        }

        // Hazards ON only when stopped/stopping. TRACKING_STOP keeps full
        // speed and NO hazards (per user request). The reglamento -5s reward
        // is granted for hazards while STOPPED at the stop sign — that
        // happens in WAITING.
        switch (new_state) {
            case SignalState::APPROACHING:
            case SignalState::WAITING:
                publish_direccional(DIR_HAZARD);
                break;
            case SignalState::DRIVING:
            case SignalState::TRACKING_STOP:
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
            // CROSSWALK has PRIORITY over stop sign:
            // a cebra is a floor marking right in the robot's path; a stop
            // sign sits on a pole further away. If both are co-detected,
            // the cebra is closer and must be handled first.
            if (crosswalk_detected_) {
                crosswalk_detected_ = false;
                current_trigger_ = "CROSSWALK";
                crosswalk_count_++;
                // Emergency: if distance is already gone (-1) or at/below
                // target, we're on top of the crosswalk — stop NOW.
                if (crosswalk_distance_m_ < 0.0f ||
                    crosswalk_distance_m_ <= crosswalk_distance_target_) {
                    publish_stop();
                    RCLCPP_WARN(get_logger(),
                        "CROSSWALK #%d — EMERGENCY STOP (dist=%.2f, already on top)",
                        crosswalk_count_, crosswalk_distance_m_);
                    change_state(SignalState::WAITING);
                } else {
                    RCLCPP_WARN(get_logger(),
                        "CROSSWALK #%d — approaching (%.1fs at %.2f m/s)",
                        crosswalk_count_, approach_time_, approach_speed_);
                    change_state(SignalState::APPROACHING);
                }
                return;
            }
            if (stop_sign_detected_) {
                stop_sign_detected_ = false;
                current_trigger_ = "STOP";
                stop_sign_count_++;
                RCLCPP_WARN(get_logger(),
                    "STOP SIGN #%d — tracking (no slowdown, wait for lost_sight)",
                    stop_sign_count_);
                change_state(SignalState::TRACKING_STOP);
                return;
            }
            lane_follow();
            break;
        }

        case SignalState::TRACKING_STOP: {
            // CROSSWALK INTERRUPT: a cebra appearing during stop-sign tracking
            // is BETWEEN us and the sign — it's closer, so it must be handled
            // first. After the WAIT+RESUMING+cooldown for the cebra, RESUMING
            // returns directly to TRACKING_STOP (no re-count) if the stop sign
            // is still detected.
            if (crosswalk_detected_) {
                crosswalk_detected_ = false;
                current_trigger_ = "CROSSWALK";
                crosswalk_count_++;
                return_to_stop_tracking_ = true;
                if (crosswalk_distance_m_ < 0.0f ||
                    crosswalk_distance_m_ <= crosswalk_distance_target_) {
                    publish_stop();
                    RCLCPP_WARN(get_logger(),
                        "CROSSWALK #%d interrupting STOP — EMERGENCY STOP (dist=%.2f)",
                        crosswalk_count_, crosswalk_distance_m_);
                    change_state(SignalState::WAITING);
                } else {
                    RCLCPP_WARN(get_logger(),
                        "CROSSWALK #%d interrupting STOP tracking — handling cebra first",
                        crosswalk_count_);
                    change_state(SignalState::APPROACHING);
                }
                return;
            }

            // Stop sign — ORIGINAL APPROACH (constant approach_speed crawl).
            // Drops to approach_speed instantly on entry (chassis brakes
            // physically), then crawls until either trigger fires.
            // Stop triggers:
            //   1. LOST_SIGHT — sign disappeared for >= lost_sight_time (2s)
            //                   = robot already passed it.
            //   2. MAX_TIME   — approach_time exhausted (safety upper bound).
            // Hazards stay OFF here; only WAITING gets DIR_HAZARD.
            auto now_pt = std::chrono::steady_clock::now();
            double since_last_seen = std::chrono::duration<double>(
                now_pt - stop_last_visible_).count();

            bool lost_sight = (since_last_seen >= lost_sight_time_);
            bool max_time   = (now_time >= approach_time_);

            if (lost_sight || max_time) {
                publish_stop();
                const char* reason = lost_sight ? "LOST_SIGHT" : "MAX_TIME";
                RCLCPP_WARN(get_logger(),
                    "STOP sign trigger=%s — wait %.1fs (since_seen=%.1fs, t=%.1fs)",
                    reason, wait_time_, since_last_seen, now_time);
                change_state(SignalState::WAITING);
            } else if (since_last_seen > 0.3) {
                // Sign gone briefly — crawl (blind phase before lost_sight)
                lane_follow_at(approach_speed_);
            } else {
                // Sign still visible — keep normal speed, don't crawl from far
                lane_follow();
            }
            break;
        }

        case SignalState::APPROACHING: {
            // Stop triggers (in priority order):
            //   1. DISTANCE   — measured distance to sign/crosswalk <= target.
            //                   Primary condition (reglamento: <= 30 cm).
            //   2. LOST_SIGHT — sign disappeared from frame for >= lost_sight_time.
            //                   Fallback when distance estimate is missing
            //                   (e.g., crosswalk too close to ROI bottom edge).
            //                   Per-trigger timer so a neighboring crosswalk
            //                   doesn't keep the stop-sign timer alive.
            //   3. MAX_TIME   — safety upper bound on crawl duration.
            auto now_pt = std::chrono::steady_clock::now();
            auto last_seen = (current_trigger_ == "STOP")
                ? stop_last_visible_
                : crosswalk_last_visible_;
            double since_last_seen = std::chrono::duration<double>(
                now_pt - last_seen).count();

            // Distance trigger (primary)
            float current_dist = (current_trigger_ == "STOP")
                ? stop_distance_m_
                : crosswalk_distance_m_;
            double target_dist = (current_trigger_ == "STOP")
                ? stop_distance_target_
                : crosswalk_distance_target_;
            bool dist_reached = (current_dist > 0.0f
                                 && current_dist <= static_cast<float>(target_dist));

            double ls_time = (current_trigger_ == "STOP")
                ? lost_sight_time_ : cross_lost_sight_time_;
            bool lost_sight = (since_last_seen >= ls_time);
            bool max_time   = (now_time >= approach_time_);

            if (dist_reached || lost_sight || max_time) {
                publish_stop();
                const char* reason = dist_reached ? "DISTANCE"
                                    : (lost_sight ? "LOST_SIGHT" : "MAX_TIME");
                RCLCPP_WARN(get_logger(),
                    "Stopped at %s — waiting %.1fs (reason: %s, dist=%.2f/%.2fm, "
                    "since_seen=%.1fs, t=%.1fs)",
                    current_trigger_.c_str(), wait_time_, reason,
                    current_dist, target_dist, since_last_seen, now_time);
                change_state(SignalState::WAITING);
            } else {
                // Sign still visible and not yet within target — keep crawling
                lane_follow_at(approach_speed_);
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
            // CROSSWALK INTERRUPT during RESUMING: the robot is moving,
            // so a crosswalk appearing NOW must be handled immediately
            // or we'll drive right past it.
            // BUT only if we're resuming from a STOP — if we just handled
            // a crosswalk, we're still ON it and must not re-trigger.
            if (current_trigger_ == "STOP" && crosswalk_detected_) {
                crosswalk_detected_ = false;
                current_trigger_ = "CROSSWALK";
                crosswalk_count_++;
                if (crosswalk_distance_m_ < 0.0f ||
                    crosswalk_distance_m_ <= crosswalk_distance_target_) {
                    publish_stop();
                    RCLCPP_WARN(get_logger(),
                        "CROSSWALK #%d during RESUMING — EMERGENCY STOP (dist=%.2f)",
                        crosswalk_count_, crosswalk_distance_m_);
                    change_state(SignalState::WAITING);
                } else {
                    RCLCPP_WARN(get_logger(),
                        "CROSSWALK #%d during RESUMING — approaching (dist=%.2f)",
                        crosswalk_count_, crosswalk_distance_m_);
                    change_state(SignalState::APPROACHING);
                }
                return;
            }

            double ramp = std::min(1.0, now_time / std::max(0.1, resume_ramp_));
            lane_follow(ramp);

            // Drain only the trigger we just handled — leave the other
            // so a pending stop/crosswalk survives into the next state.
            if (current_trigger_ == "STOP") stop_sign_detected_ = false;
            else crosswalk_detected_ = false;

            if (now_time >= cooldown_time_) {
                // If we interrupted a STOP tracking to handle a crosswalk,
                // return directly to TRACKING_STOP (no re-count) when the
                // stop sign is still detected.
                if (return_to_stop_tracking_ && stop_sign_detected_) {
                    return_to_stop_tracking_ = false;
                    stop_sign_detected_ = false;
                    current_trigger_ = "STOP";
                    RCLCPP_WARN(get_logger(),
                        "Cooldown done — resuming STOP tracking (sign still visible)");
                    change_state(SignalState::TRACKING_STOP);
                } else {
                    return_to_stop_tracking_ = false;
                    RCLCPP_INFO(get_logger(), "Cooldown done — back to DRIVING");
                    change_state(SignalState::DRIVING);
                }
            }
            break;
        }
        }
    }

    // ============================================================
    // Open-loop bias toward loop center.
    // CW loop → center is on the RIGHT of the robot → negative steer.
    // CCW loop → center is on the LEFT  → positive steer.
    // Active when lane state is NO_LINES (2) or RECOVERING (3), or when
    // the heading estimate is extreme (|heading| > threshold). Scales
    // with the excess heading so mild inclinations don't push us around.
    // ============================================================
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

        // Ghost-lane recovery bias (overlapping track curves)
        double rec_bias = static_cast<double>(recovery_side_) * recovery_bias_;
        double ctr_bias = compute_center_bias();

        double steer = kp_cte_ * cte_ * cte_w
                     + kp_heading_ * heading_ * head_w
                     + kff_ * curvature_ * curv_w
                     + steer_bias_ + rec_bias + ctr_bias;

        float conf_scale = std::max(0.3f, confidence_);
        double open_loop = steer_bias_ + rec_bias + ctr_bias;
        steer = (steer - open_loop) * conf_scale + open_loop;
        steer = std::clamp(steer, -max_angular_, max_angular_);

        double speed = max_speed_;
        speed *= (1.0 - kv_curve_ * std::abs(curvature_));
        if (lane_state_ == 2) speed *= 0.6;
        else if (lane_state_ == 3) speed *= 0.8;
        speed = std::max(min_speed_, speed);

        // Apply speed scale (for ramp-up during RESUMING)
        speed *= speed_scale;

        // Safety gate: if motors not armed, force zero output. FSM still runs
        // (state transitions, direccionales, logs) — only the wheels stay quiet.
        if (!motors_armed_) { speed = 0.0; steer = 0.0; }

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

        double rec_bias = static_cast<double>(recovery_side_) * recovery_bias_;
        double ctr_bias = compute_center_bias();

        double steer = kp_cte_ * cte_ * cte_w
                     + kp_heading_ * heading_ * head_w
                     + kff_ * curvature_ * curv_w
                     + steer_bias_ + rec_bias + ctr_bias;

        float conf_scale = std::max(0.3f, confidence_);
        double open_loop = steer_bias_ + rec_bias + ctr_bias;
        steer = (steer - open_loop) * conf_scale + open_loop;
        steer = std::clamp(steer, -max_angular_, max_angular_);

        // Safety gate
        double out_speed = motors_armed_ ? fixed_speed : 0.0;
        double out_steer = motors_armed_ ? steer : 0.0;

        geometry_msgs::msg::Twist twist;
        twist.linear.x = out_speed;
        twist.angular.z = out_steer;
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
        motors_armed_ = get_parameter("motors_armed").as_bool();

        // Apply direction-specific bias
        if (!clockwise_) steer_bias_ = ccw_steer_bias_;

        wait_time_ = get_parameter("wait_time").as_double();
        cooldown_time_ = get_parameter("cooldown_time").as_double();
        resume_ramp_ = get_parameter("resume_ramp").as_double();
        approach_time_ = get_parameter("approach_time").as_double();
        approach_speed_ = get_parameter("approach_speed").as_double();
        lost_sight_time_ = get_parameter("lost_sight_time").as_double();
        cross_lost_sight_time_ = get_parameter("cross_lost_sight_time").as_double();
        stop_distance_target_ = get_parameter("stop_distance_target").as_double();
        crosswalk_distance_target_ = get_parameter("crosswalk_distance_target").as_double();
        recovery_bias_ = get_parameter("recovery_bias").as_double();
        center_bias_ = get_parameter("center_bias").as_double();
        heading_center_thresh_ = get_parameter("heading_center_thresh").as_double();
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
            else if (n == "motors_armed") {
                motors_armed_ = p.as_bool();
                if (!motors_armed_) publish_stop();  // immediate stop on disarm
                RCLCPP_WARN(get_logger(), "MOTORS %s",
                            motors_armed_ ? "ARMED (robot will move)" : "SAFE (no movement)");
            }
            else if (n == "wait_time") wait_time_ = p.as_double();
            else if (n == "cooldown_time") cooldown_time_ = p.as_double();
            else if (n == "resume_ramp") resume_ramp_ = p.as_double();
            else if (n == "approach_time") approach_time_ = p.as_double();
            else if (n == "approach_speed") approach_speed_ = p.as_double();
            else if (n == "lost_sight_time") lost_sight_time_ = p.as_double();
            else if (n == "cross_lost_sight_time") cross_lost_sight_time_ = p.as_double();
            else if (n == "stop_distance_target") stop_distance_target_ = p.as_double();
            else if (n == "crosswalk_distance_target") crosswalk_distance_target_ = p.as_double();
            else if (n == "recovery_bias") recovery_bias_ = p.as_double();
            else if (n == "center_bias") center_bias_ = p.as_double();
            else if (n == "heading_center_thresh") heading_center_thresh_ = p.as_double();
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
