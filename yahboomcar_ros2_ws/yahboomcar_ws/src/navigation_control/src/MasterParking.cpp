/**
 * MasterParking.cpp — Perpendicular forward parking (LiDAR-guided)
 *
 * SCANNING → PASSING → PULL_OUT → DRIVE_IN → PARKED
 *
 * Robot: 30cm x 21cm Ackermann, LiDAR at front (5cm from edge).
 * Lane: 40cm wide.  Gap: 30cm wide × 60cm deep.
 *
 * ALL state transitions are LiDAR-driven (no dead-reckoning):
 *   SCANNING:  detect gap via right-side clusters (simultaneous or sequential)
 *   PASSING:   lane follow until car2 leaves the right LiDAR zone
 *   PULL_OUT:  reverse+steer until LiDAR sees both gap objects again
 *   DRIVE_IN:  forward with LiDAR centering, stop when front dist ≤ target
 *
 * Ackermann convention on Yahboom:
 *   pub(-speed, +steer) → CW yaw (proven, rear goes right)
 *   pub(-speed, -steer) → ZERO rotation (hardware limitation)
 */

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <chrono>
#include <cmath>
#include <vector>
#include <algorithm>

using namespace std::chrono;

// ── State machine ──────────────────────────────────────────────
enum class ParkState : uint8_t {
    SCANNING = 0, PASSING = 1, PULL_OUT = 2,
    DRIVE_IN = 3, PARKED = 4
};
static const char* S(ParkState s) {
    static const char* n[] = {
        "SCANNING","PASSING","PULL_OUT","DRIVE_IN","PARKED"
    };
    return n[static_cast<int>(s)];
}

// Sequential scan sub-states
enum class ScanSeq : uint8_t { IDLE = 0, CAR1 = 1, GAP = 2 };

// ───────────────────────────────────────────────────────────────
class MasterParking : public rclcpp::Node {
public:
    MasterParking() : Node("master_parking") {
        // Lane following
        declare_parameter("kp_cte", 1.5);
        declare_parameter("kp_heading", 0.35);
        declare_parameter("kff", 0.0);
        declare_parameter("max_speed", 0.15);
        declare_parameter("kv_curve", 0.85);
        declare_parameter("max_angular", 1.0);
        declare_parameter("enabled", false);

        // Detection
        declare_parameter("scan_dist_min", 0.10);
        declare_parameter("scan_dist_max", 0.40);
        declare_parameter("min_gap", 0.15);
        declare_parameter("gap_confirm_frames", 3);

        // Maneuver
        declare_parameter("approach_speed", 0.10);
        declare_parameter("turn_steer", 1.2);
        declare_parameter("pause_time", 0.4);
        declare_parameter("k_center", 0.5);
        declare_parameter("pullout_max_time", 8.0);   // safety timeout only
        declare_parameter("target_depth", 0.12);

        load();

        cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
        st_pub_  = create_publisher<std_msgs::msg::UInt8>("/master_parking/state", 10);

        sub_lane_ = create_subscription<geometry_msgs::msg::Vector3>(
            "/lane_detection/control_ref", 10,
            [this](geometry_msgs::msg::Vector3::SharedPtr m) { cte_ = m->x; hd_ = m->y; cv_ = m->z; });
        sub_ls_ = create_subscription<std_msgs::msg::UInt8>(
            "/lane_detection/lane_state", 10,
            [this](std_msgs::msg::UInt8::SharedPtr m) { ls_ = m->data; });
        sub_cf_ = create_subscription<std_msgs::msg::Float32>(
            "/lane_detection/confidence", 10,
            [this](std_msgs::msg::Float32::SharedPtr m) { cf_ = m->data; });
        sub_obs_ = create_subscription<geometry_msgs::msg::Vector3>(
            "/obstacle_summary", 10,
            [this](geometry_msgs::msg::Vector3::SharedPtr m) { fd_ = m->x; ld_ = m->y; rd_ = m->z; });
        sub_zones_ = create_subscription<std_msgs::msg::Float32MultiArray>(
            "/obstacle_zones", 10,
            [this](std_msgs::msg::Float32MultiArray::SharedPtr m) { zd_ = m->data; });

        pcb_ = add_on_set_parameters_callback(
            [this](const std::vector<rclcpp::Parameter>& ps) { return onParam(ps); });

        timer_ = create_wall_timer(50ms, std::bind(&MasterParking::tick, this));
        RCLCPP_INFO(get_logger(), "master_parking ready (forward parking, fully LiDAR-guided)");
    }

    ~MasterParking() {
        geometry_msgs::msg::Twist stop;
        cmd_pub_->publish(stop);
        RCLCPP_INFO(get_logger(), "Shutting down — stop sent");
    }

private:
    // ── Parameter loading ──
    void load() {
        kpc_ = get_parameter("kp_cte").as_double();
        kph_ = get_parameter("kp_heading").as_double();
        kff_ = get_parameter("kff").as_double();
        ms_  = get_parameter("max_speed").as_double();
        kvc_ = get_parameter("kv_curve").as_double();
        ma_  = get_parameter("max_angular").as_double();
        en_  = get_parameter("enabled").as_bool();

        sdmn_ = get_parameter("scan_dist_min").as_double();
        sdmx_ = get_parameter("scan_dist_max").as_double();
        mg_   = get_parameter("min_gap").as_double();
        gcf_  = get_parameter("gap_confirm_frames").as_int();

        as_   = get_parameter("approach_speed").as_double();
        ts_   = get_parameter("turn_steer").as_double();
        pst_  = get_parameter("pause_time").as_double();
        kc_   = get_parameter("k_center").as_double();
        pomx_ = get_parameter("pullout_max_time").as_double();
        td_   = get_parameter("target_depth").as_double();
    }

    rcl_interfaces::msg::SetParametersResult onParam(const std::vector<rclcpp::Parameter>& ps) {
        for (auto& p : ps) {
            auto& n = p.get_name();
            if      (n == "kp_cte")             kpc_ = p.as_double();
            else if (n == "kp_heading")         kph_ = p.as_double();
            else if (n == "kff")                kff_ = p.as_double();
            else if (n == "max_speed")          ms_  = p.as_double();
            else if (n == "kv_curve")           kvc_ = p.as_double();
            else if (n == "max_angular")        ma_  = p.as_double();
            else if (n == "enabled") {
                en_ = p.as_bool();
                if (!en_) { st_ = ParkState::SCANNING; resetScan(); }
            }
            else if (n == "scan_dist_min")      sdmn_ = p.as_double();
            else if (n == "scan_dist_max")      sdmx_ = p.as_double();
            else if (n == "min_gap")            mg_  = p.as_double();
            else if (n == "gap_confirm_frames") gcf_ = p.as_int();
            else if (n == "approach_speed")     as_  = p.as_double();
            else if (n == "turn_steer")         ts_  = p.as_double();
            else if (n == "pause_time")         pst_ = p.as_double();
            else if (n == "k_center")           kc_  = p.as_double();
            else if (n == "pullout_max_time")   pomx_ = p.as_double();
            else if (n == "target_depth")       td_  = p.as_double();
            RCLCPP_INFO(get_logger(), "Param: %s", n.c_str());
        }
        rcl_interfaces::msg::SetParametersResult r;
        r.successful = true;
        return r;
    }

    // ── Main loop ──────────────────────────────────────────────
    void tick() {
        it_++;
        std_msgs::msg::UInt8 m;
        m.data = static_cast<uint8_t>(st_);
        st_pub_->publish(m);

        if (!en_) { stp(); return; }

        // Pause between maneuver phases
        if (pausing_) {
            stp();
            if (dtS() >= pst_) { pausing_ = false; t0_ = steady_clock::now(); }
            return;
        }

        switch (st_) {
            case ParkState::SCANNING:  doScan(); break;
            case ParkState::PASSING:   doPassing(); break;
            case ParkState::PULL_OUT:  doPullOut(); break;
            case ParkState::DRIVE_IN:  doDriveIn(); break;
            case ParkState::PARKED:    stp(); break;
        }
    }

    void go(ParkState s) {
        RCLCPP_INFO(get_logger(), "%s -> %s", S(st_), S(s));
        st_ = s; t0_ = steady_clock::now(); pausing_ = false;
    }
    void goPause(ParkState s) {
        RCLCPP_INFO(get_logger(), "%s -> %s (pause %.1fs)", S(st_), S(s), pst_);
        st_ = s; t0_ = steady_clock::now(); pausing_ = true;
    }
    double dtS() const {
        return duration_cast<milliseconds>(steady_clock::now() - t0_).count() / 1000.0;
    }

    // ═══════════════════════════════════════════════════════════
    // SCANNING: lane follow + detect gap on right side
    //   Method 1 (sim):  2+ right objects with gap ≥ min_gap
    //   Method 2 (seq):  car1 → empty → car2 temporal pattern
    // ═══════════════════════════════════════════════════════════
    void doScan() {
        auto right = rObjs();
        bool has_right = !right.empty();

        if (scan_seq_ != ScanSeq::IDLE || has_right) laneSlow(); else laneFull();

        // ── Method 1: Simultaneous (both cars visible) ──
        if (right.size() >= 2) {
            std::sort(right.begin(), right.end(),
                      [](auto& a, auto& b) { return a.a > b.a; });
            for (size_t i = 0; i + 1 < right.size(); i++) {
                double g = gapDist(right[i], right[i + 1]);
                if (g >= mg_) {
                    sim_count_++;
                    if (sim_count_ >= gcf_) {
                        RCLCPP_INFO(get_logger(),
                            "GAP (sim) %.2fm  obj1=%.2fm@%.0f°  obj2=%.2fm@%.0f°",
                            g, right[i].d, right[i].a, right[i+1].d, right[i+1].a);
                        beginPassing();
                        return;
                    }
                    break;
                }
            }
        } else {
            sim_count_ = 0;
        }

        // ── Method 2: Sequential (car1 → gap → car2) ──
        switch (scan_seq_) {
            case ScanSeq::IDLE:
                if (has_right) {
                    seq_frames_++;
                    if (seq_frames_ >= gcf_) {
                        scan_seq_ = ScanSeq::CAR1;
                        seq_frames_ = 0;
                        RCLCPP_INFO(get_logger(), "SEQ: -> CAR1");
                    }
                } else { seq_frames_ = 0; }
                break;

            case ScanSeq::CAR1:
                if (!has_right) {
                    seq_frames_++;
                    if (seq_frames_ >= gcf_) {
                        scan_seq_ = ScanSeq::GAP;
                        seq_frames_ = 0;
                        RCLCPP_INFO(get_logger(), "SEQ: -> GAP (right cleared)");
                    }
                } else { seq_frames_ = 0; }
                break;

            case ScanSeq::GAP:
                if (has_right) {
                    seq_frames_++;
                    if (seq_frames_ >= gcf_) {
                        RCLCPP_INFO(get_logger(), "GAP (seq) car2 detected -> PASSING");
                        beginPassing();
                        return;
                    }
                } else { seq_frames_ = 0; }
                break;
        }

        if (it_ % 20 == 0)
            RCLCPP_INFO(get_logger(), "SCAN: R=%zu seq=%d sim=%d",
                        right.size(), static_cast<int>(scan_seq_), sim_count_);
    }

    void beginPassing() {
        pass_phase_ = 0;
        pass_count_ = 0;
        go(ParkState::PASSING);
    }
    void resetScan() {
        sim_count_ = 0;
        scan_seq_ = ScanSeq::IDLE;
        seq_frames_ = 0;
        pullout_count_ = 0;
    }

    // ═══════════════════════════════════════════════════════════
    // PASSING: lane follow until car2 leaves the right LiDAR zone
    //
    //   Phase 0: confirm car2 is visible on the right (just detected)
    //   Phase 1: wait until right zone clears → robot has passed car2
    //
    //   100% LiDAR — no dead-reckoned distance.
    // ═══════════════════════════════════════════════════════════
    void doPassing() {
        laneSlow();

        auto right = rObjs();
        bool has_right = !right.empty();

        if (pass_phase_ == 0) {
            // Phase 0: confirm car2 still visible on right
            if (has_right) {
                pass_count_++;
                if (pass_count_ >= gcf_) {
                    pass_phase_ = 1;
                    pass_count_ = 0;
                    RCLCPP_INFO(get_logger(), "PASSING: car2 confirmed on right");
                }
            } else {
                pass_count_ = 0;
            }
            // If we can't see car2 for 3s, it's already behind → skip to PULL_OUT
            if (dtS() > 3.0 && pass_phase_ == 0) {
                RCLCPP_INFO(get_logger(), "PASSING: car2 already behind -> PULL_OUT");
                pullout_count_ = 0;
                goPause(ParkState::PULL_OUT);
                return;
            }
        } else {
            // Phase 1: wait for right zone to clear (car2 passed behind LiDAR)
            if (!has_right) {
                pass_count_++;
                if (pass_count_ >= gcf_) {
                    RCLCPP_INFO(get_logger(), "PASSING: right clear, car2 passed -> PULL_OUT");
                    pullout_count_ = 0;
                    goPause(ParkState::PULL_OUT);
                    return;
                }
            } else {
                pass_count_ = 0;
            }
        }

        // Safety timeout
        if (dtS() > 15.0) {
            RCLCPP_WARN(get_logger(), "PASSING timeout -> rescan");
            st_ = ParkState::SCANNING;
            resetScan();
        }

        if (it_ % 10 == 0)
            RCLCPP_INFO(get_logger(), "PASSING: R=%zu phase=%d cnt=%d",
                        right.size(), pass_phase_, pass_count_);
    }

    // ═══════════════════════════════════════════════════════════
    // PULL_OUT: reverse + steer → CW rotation until LiDAR sees gap
    //
    //   pub(-speed, +steer) → CW yaw (proven on Yahboom).
    //   Front sweeps to face the parking gap.
    //
    //   Checks LiDAR EVERY TICK from the start — no time gates.
    //   Terminates when 2 objects with gap ≥ min_gap are visible,
    //   meaning the LiDAR now faces the gap entrance.
    // ═══════════════════════════════════════════════════════════
    void doPullOut() {
        pub(-as_, ts_);   // reverse + positive angular.z → CW yaw

        // Check LiDAR: 2 objects with gap visible?
        auto objs = allObjsInRange();
        if (objs.size() >= 2) {
            std::sort(objs.begin(), objs.end(),
                      [](auto& a, auto& b) { return a.a > b.a; });
            for (size_t i = 0; i + 1 < objs.size(); i++) {
                double g = gapDist(objs[i], objs[i + 1]);
                if (g >= mg_) {
                    pullout_count_++;
                    if (pullout_count_ >= gcf_) {
                        RCLCPP_INFO(get_logger(),
                            "PULL_OUT: gap visible! %.2fm  o1=%.2fm@%.0f° o2=%.2fm@%.0f°",
                            g, objs[i].d, objs[i].a, objs[i+1].d, objs[i+1].a);
                        drive_dist_ = 0;
                        goPause(ParkState::DRIVE_IN);
                        return;
                    }
                    break;
                }
            }
        } else {
            pullout_count_ = 0;
        }

        // Safety timeout only
        if (dtS() >= pomx_) {
            RCLCPP_WARN(get_logger(), "PULL_OUT timeout (%.1fs) -> DRIVE_IN", pomx_);
            drive_dist_ = 0;
            goPause(ParkState::DRIVE_IN);
            return;
        }

        if (it_ % 10 == 0)
            RCLCPP_INFO(get_logger(), "PULL_OUT: t=%.1f objs=%zu cnt=%d F=%.2f",
                        dtS(), objs.size(), pullout_count_, fd_);
    }

    // ═══════════════════════════════════════════════════════════
    // DRIVE_IN: forward into gap with LiDAR centering + wall stop
    //
    //   Side objects: RIGHT (70°-170°), LEFT (190°-290°).
    //   Centering: angle midpoint of L/R objects should be 180°.
    //   Stop: front distance ≤ target_depth (LiDAR sees back wall).
    // ═══════════════════════════════════════════════════════════
    void doDriveIn() {
        auto objs = allObjsInRange();

        // Find closest side objects for centering
        bool has_l = false, has_r = false;
        RObj lo{}, ro{};
        for (auto& o : objs) {
            if (o.a > 70.0f && o.a < 170.0f) {
                if (!has_r || o.d < ro.d) { ro = o; has_r = true; }
            }
            if (o.a > 190.0f && o.a < 290.0f) {
                if (!has_l || o.d < lo.d) { lo = o; has_l = true; }
            }
        }

        // Centering: steer so the angle midpoint stays at 180°
        double steer = 0;
        if (has_l && has_r) {
            double mid = (lo.a + ro.a) / 2.0;
            double err_rad = (mid - 180.0) * M_PI / 180.0;
            steer = std::clamp(-kc_ * err_rad, -ma_, ma_);
        }

        double spd = as_ * 0.6;
        pub(spd, steer);
        drive_dist_ += spd * 0.05;

        // Stop: front distance to back wall ≤ target (LiDAR-driven)
        if (fd_ <= td_ && fd_ > 0.04) {
            stp();
            RCLCPP_INFO(get_logger(), "PARKED! front=%.3fm target=%.3fm driven=%.3fm",
                        fd_, td_, drive_dist_);
            go(ParkState::PARKED);
            return;
        }

        // Safety: max distance (gap is ~0.60m deep)
        if (drive_dist_ >= 0.80) {
            stp();
            RCLCPP_WARN(get_logger(), "DRIVE_IN max dist -> PARKED");
            go(ParkState::PARKED);
            return;
        }

        // Safety: timeout
        if (dtS() > 15.0) {
            stp();
            RCLCPP_WARN(get_logger(), "DRIVE_IN timeout -> PARKED");
            go(ParkState::PARKED);
            return;
        }

        if (it_ % 10 == 0)
            RCLCPP_INFO(get_logger(), "DRIVE_IN: F=%.2f L=%.2f R=%.2f steer=%.2f dist=%.3f",
                        fd_,
                        has_l ? static_cast<double>(lo.d) : 9.99,
                        has_r ? static_cast<double>(ro.d) : 9.99,
                        steer, drive_dist_);
    }

    // ── Lane following (reused from SCANNING/PASSING) ─────────
    double laneSteer() {
        double cw = 1, hw = 1, cvw = 1;
        switch (ls_) {
            case 0: break;
            case 1: cw = 0.55; hw = 1.5; break;
            case 2: cw = 0.15; hw = 1.0; cvw = 0.5; break;
            case 3: cw = 0.65; hw = 1.15; cvw = 0.9; break;
        }
        double c = std::max(0.3, static_cast<double>(cf_));
        double s = kpc_ * cte_ * cw + kph_ * hd_ * hw + kff_ * cv_ * cvw;
        return std::clamp(s * c, -ma_, ma_);
    }
    void laneFull() {
        double sf = 1;
        if (ls_ == 2) sf = 0.6; else if (ls_ == 3) sf = 0.8;
        pub(std::max(0.05, ms_ * (1 - kvc_ * std::abs(cv_)) * sf), laneSteer());
    }
    void laneSlow() { pub(as_, laneSteer()); }

    // ── Helpers ───────────────────────────────────────────────
    struct RObj { float d; float a; };

    // Right-zone objects within scan range (for SCANNING/PASSING)
    std::vector<RObj> rObjs() {
        std::vector<RObj> o;
        for (size_t i = 0; i < zd_.size() / 8; i++) {
            float d = zd_[i * 8], a = zd_[i * 8 + 1];
            int z = static_cast<int>(zd_[i * 8 + 2]);
            if (z == 0 && d >= sdmn_ && d <= sdmx_)
                o.push_back({d, a});
        }
        return o;
    }

    // All objects within scan range — any zone (for PULL_OUT + DRIVE_IN)
    std::vector<RObj> allObjsInRange() {
        std::vector<RObj> o;
        for (size_t i = 0; i < zd_.size() / 8; i++) {
            float d = zd_[i * 8], a = zd_[i * 8 + 1];
            if (d >= sdmn_ && d <= sdmx_)
                o.push_back({d, a});
        }
        return o;
    }

    // Euclidean distance between two polar objects (law of cosines)
    double gapDist(const RObj& a, const RObj& b) {
        double da = std::abs(a.a - b.a) * M_PI / 180.0;
        return std::sqrt(a.d * a.d + b.d * b.d - 2 * a.d * b.d * std::cos(da));
    }

    void pub(double v, double w) {
        geometry_msgs::msg::Twist t;
        t.linear.x = v; t.angular.z = w;
        cmd_pub_->publish(t);
    }
    void stp() {
        geometry_msgs::msg::Twist t;
        cmd_pub_->publish(t);
    }

    // ── ROS2 handles ─────────────────────────────────────────
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr st_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr sub_lane_, sub_obs_;
    rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr sub_ls_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr sub_cf_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub_zones_;
    rclcpp::TimerBase::SharedPtr timer_;
    OnSetParametersCallbackHandle::SharedPtr pcb_;

    // State
    ParkState st_ = ParkState::SCANNING;
    steady_clock::time_point t0_ = steady_clock::now();
    bool pausing_ = false;
    int it_ = 0;

    // Sensor data
    double cte_ = 0, hd_ = 0, cv_ = 0;
    uint8_t ls_ = 2;
    float cf_ = 0;
    double fd_ = 999, ld_ = 999, rd_ = 999;
    std::vector<float> zd_;

    // Detection state
    int sim_count_ = 0;
    ScanSeq scan_seq_ = ScanSeq::IDLE;
    int seq_frames_ = 0;

    // PASSING state (LiDAR-driven)
    int pass_phase_ = 0;   // 0=confirm car2, 1=wait clear
    int pass_count_ = 0;

    // PULL_OUT / DRIVE_IN state
    int pullout_count_ = 0;
    double drive_dist_ = 0;

    // Params — lane following
    double kpc_, kph_, kff_, ms_, kvc_, ma_;
    bool en_ = false;
    // Params — detection
    double mg_, sdmn_, sdmx_;
    int gcf_;
    // Params — maneuver
    double as_, ts_, pst_, kc_, pomx_, td_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MasterParking>());
    rclcpp::shutdown();
    return 0;
}
