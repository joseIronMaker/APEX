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
 *   pub(-speed, +steer) → CW yaw (rear goes right)
 *   pub(-speed, -steer) → CCW yaw (rear goes left)
 *
 * Supports clockwise (default) and counter-clockwise driving:
 *   CW:  scan RIGHT, arc right into gap
 *   CCW: scan LEFT, arc left into gap
 */

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <sensor_msgs/msg/imu.hpp>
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
        declare_parameter("kp_cte", 1.7);
        declare_parameter("kp_heading", 0.35);
        declare_parameter("kff", 0.0);
        declare_parameter("max_speed", 0.25);
        declare_parameter("min_speed", 0.08);
        declare_parameter("kv_curve", 0.85);
        declare_parameter("max_angular", 1.0);
        declare_parameter("steer_bias", 0.02);
        declare_parameter("ccw_steer_bias", -0.09);
        declare_parameter("clockwise", true);
        declare_parameter("scan_right", true);
        declare_parameter("enabled", false);

        // Detection
        declare_parameter("scan_dist_min", 0.10);
        declare_parameter("scan_dist_max", 0.60);
        declare_parameter("min_gap", 0.15);
        declare_parameter("gap_confirm_frames", 3);

        // Maneuver
        declare_parameter("approach_speed", 0.20);
        declare_parameter("turn_steer", 0.85);
        declare_parameter("post_pass_drive", 0.50);      // CW
        declare_parameter("ccw_post_pass_drive", 0.25); // CCW
        declare_parameter("pause_time", 0.4);
        declare_parameter("k_center", 0.5);       // CW
        declare_parameter("ccw_k_center", 0.5);   // CCW (calibrar por separado)
        declare_parameter("p1_time", 3.5);              // CW: P1 duration (time-based, calibrate per robot)
        declare_parameter("ccw_p1_time", 3.75);         // CCW: calibrated sweet spot (3.5s→car1 sesgo, 4.0s→car2 sesgo)
        declare_parameter("p1_target_angle", 10.0);     // CW: IMU rad target (>=10 disables, uses TIME)
        declare_parameter("ccw_p1_target_angle", 10.0); // CCW: IMU rad target (>=10 disables, IMU too noisy)
        declare_parameter("pullout_max_time", 8.0);   // safety timeout only
        declare_parameter("target_depth", 0.12);

        // LiDAR-guided PULL_OUT: track car2 on scan side
        declare_parameter("pullout_sector_near", 20.0);   // inner edge from front (degrees)
        declare_parameter("pullout_sector_far", 160.0);   // outer edge toward back (degrees)
        declare_parameter("pullout_target_angle", 90.0);  // car2 perpendicular = aligned
        declare_parameter("pullout_k_steer", 0.02);       // gain: steer correction per degree error
        declare_parameter("pullout_aligned_thresh", 15.0); // degrees tolerance for "aligned"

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
        sub_scan_ = create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan", 1,
            [this](sensor_msgs::msg::LaserScan::SharedPtr m) { scan_ = m; });
        sub_imu_ = create_subscription<sensor_msgs::msg::Imu>(
            "/imu/data_raw", 10,
            [this](sensor_msgs::msg::Imu::SharedPtr m) {
                auto now = steady_clock::now();
                if (imu_initialized_) {
                    double dt = duration<double>(now - imu_last_time_).count();
                    if (dt > 0 && dt < 0.1) {  // sanity: ignore huge gaps
                        yaw_integral_ += m->angular_velocity.z * dt;
                    }
                }
                imu_last_time_ = now;
                imu_initialized_ = true;
            });

        pcb_ = add_on_set_parameters_callback(
            [this](const std::vector<rclcpp::Parameter>& ps) { return onParam(ps); });

        timer_ = create_wall_timer(50ms, std::bind(&MasterParking::tick, this));
        RCLCPP_INFO(get_logger(), "master_parking ready (sentido=%s, scan=%s)",
            cw_ ? "HORARIO" : "ANTIHORARIO", sr_ ? "DERECHA" : "IZQUIERDA");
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
        mns_ = get_parameter("min_speed").as_double();
        kvc_ = get_parameter("kv_curve").as_double();
        ma_  = get_parameter("max_angular").as_double();
        sb_  = get_parameter("steer_bias").as_double();
        ccw_sb_ = get_parameter("ccw_steer_bias").as_double();
        cw_sb_ = sb_;  // initial steer_bias is the CW value
        cw_  = get_parameter("clockwise").as_bool();
        sr_  = get_parameter("scan_right").as_bool();
        en_  = get_parameter("enabled").as_bool();

        sdmn_ = get_parameter("scan_dist_min").as_double();
        sdmx_ = get_parameter("scan_dist_max").as_double();
        mg_   = get_parameter("min_gap").as_double();
        gcf_  = get_parameter("gap_confirm_frames").as_int();

        as_   = get_parameter("approach_speed").as_double();
        ts_   = get_parameter("turn_steer").as_double();
        for (int i = 0; i < 4; i++) ts_slots_[i] = ts_;
        ts_slots_[3] = 1.05;  // AI (antihorario+izquierda): servo asymmetry compensation
        ppd_  = cw_ ? get_parameter("post_pass_drive").as_double()
                     : get_parameter("ccw_post_pass_drive").as_double();
        pst_  = get_parameter("pause_time").as_double();
        kc_   = cw_ ? get_parameter("k_center").as_double()
                    : get_parameter("ccw_k_center").as_double();
        p1t_  = cw_ ? get_parameter("p1_time").as_double()
                    : get_parameter("ccw_p1_time").as_double();
        p1ta_ = cw_ ? get_parameter("p1_target_angle").as_double()
                    : get_parameter("ccw_p1_target_angle").as_double();
        pomx_ = get_parameter("pullout_max_time").as_double();
        td_   = get_parameter("target_depth").as_double();
        po_sector_near_    = get_parameter("pullout_sector_near").as_double();
        po_sector_far_     = get_parameter("pullout_sector_far").as_double();
        po_target_angle_   = get_parameter("pullout_target_angle").as_double();
        po_k_steer_        = get_parameter("pullout_k_steer").as_double();
        po_aligned_thresh_ = get_parameter("pullout_aligned_thresh").as_double();
    }

    rcl_interfaces::msg::SetParametersResult onParam(const std::vector<rclcpp::Parameter>& ps) {
        for (auto& p : ps) {
            auto& n = p.get_name();
            if      (n == "kp_cte")             kpc_ = p.as_double();
            else if (n == "kp_heading")         kph_ = p.as_double();
            else if (n == "kff")                kff_ = p.as_double();
            else if (n == "max_speed")          ms_  = p.as_double();
            else if (n == "min_speed")          mns_ = p.as_double();
            else if (n == "kv_curve")           kvc_ = p.as_double();
            else if (n == "max_angular")        ma_  = p.as_double();
            else if (n == "steer_bias")         sb_  = p.as_double();
            else if (n == "clockwise") {
                bool new_cw = p.as_bool();
                if (new_cw != cw_) {
                    if (cw_) cw_sb_ = sb_;
                    else     ccw_sb_ = sb_;
                    ts_slots_[ts_idx()] = ts_;  // save turn_steer to old slot
                    cw_ = new_cw;
                    sb_ = cw_ ? cw_sb_ : ccw_sb_;
                    ts_ = ts_slots_[ts_idx()];  // load from new slot
                    ppd_ = cw_ ? get_parameter("post_pass_drive").as_double()
                               : get_parameter("ccw_post_pass_drive").as_double();
                    kc_ = cw_ ? get_parameter("k_center").as_double()
                              : get_parameter("ccw_k_center").as_double();
                    p1t_ = cw_ ? get_parameter("p1_time").as_double()
                               : get_parameter("ccw_p1_time").as_double();
                    p1ta_ = cw_ ? get_parameter("p1_target_angle").as_double()
                                : get_parameter("ccw_p1_target_angle").as_double();
                    RCLCPP_INFO(get_logger(), "Sentido: %s — bias=%.3f turn=%.3f ppd=%.2f kc=%.2f p1=%.2fs p1ta=%.0f° [slot %d]",
                                cw_ ? "HORARIO" : "ANTIHORARIO", sb_, ts_, ppd_, kc_, p1t_, p1ta_, ts_idx());
                }
            }
            else if (n == "scan_right") {
                bool new_sr = p.as_bool();
                if (new_sr != sr_) {
                    ts_slots_[ts_idx()] = ts_;  // save turn_steer to old slot
                    sr_ = new_sr;
                    ts_ = ts_slots_[ts_idx()];  // load from new slot
                    RCLCPP_INFO(get_logger(), "Scan: %s — turn=%.3f [slot %d]",
                                sr_ ? "DERECHA" : "IZQUIERDA", ts_, ts_idx());
                    resetScan();
                }
            }
            else if (n == "enabled") {
                en_ = p.as_bool();
                if (!en_) { st_ = ParkState::SCANNING; resetScan(); }
            }
            else if (n == "scan_dist_min")      sdmn_ = p.as_double();
            else if (n == "scan_dist_max")      sdmx_ = p.as_double();
            else if (n == "min_gap")            mg_  = p.as_double();
            else if (n == "gap_confirm_frames") gcf_ = p.as_int();
            else if (n == "approach_speed")     as_  = p.as_double();
            else if (n == "turn_steer") { ts_ = p.as_double(); ts_slots_[ts_idx()] = ts_; }
            else if (n == "post_pass_drive")   ppd_ = p.as_double();
            else if (n == "pause_time")         pst_ = p.as_double();
            else if (n == "k_center")     { if (cw_) kc_  = p.as_double(); }
            else if (n == "ccw_k_center") { if (!cw_) kc_ = p.as_double(); }
            else if (n == "p1_time")      { if (cw_) p1t_ = p.as_double(); }
            else if (n == "ccw_p1_time")  { if (!cw_) p1t_ = p.as_double(); }
            else if (n == "p1_target_angle")      { if (cw_) p1ta_ = p.as_double(); }
            else if (n == "ccw_p1_target_angle")  { if (!cw_) p1ta_ = p.as_double(); }
            else if (n == "pullout_max_time")   pomx_ = p.as_double();
            else if (n == "target_depth")       td_  = p.as_double();
            else if (n == "pullout_sector_near")    po_sector_near_ = p.as_double();
            else if (n == "pullout_sector_far")     po_sector_far_ = p.as_double();
            else if (n == "pullout_target_angle")   po_target_angle_ = p.as_double();
            else if (n == "pullout_k_steer")        po_k_steer_ = p.as_double();
            else if (n == "pullout_aligned_thresh") po_aligned_thresh_ = p.as_double();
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
    // SCANNING: lane follow + detect gap on scan side (CW=right, CCW=left)
    //   Method 1 (sim):  2+ objects with gap ≥ min_gap
    //   Method 2 (seq):  car1 → empty → car2 temporal pattern
    // ═══════════════════════════════════════════════════════════
    void doScan() {
        auto right = scanObjs();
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
                        gap_time_ = steady_clock::now();
                        RCLCPP_INFO(get_logger(), "SEQ: -> GAP (scan side cleared)");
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
        gap_time_ = steady_clock::now();  // BUG FIX: resetear para que ppd_ cuente desde detection
        go(ParkState::PASSING);
    }
    void resetScan() {
        sim_count_ = 0;
        scan_seq_ = ScanSeq::IDLE;
        seq_frames_ = 0;
        pullout_count_ = 0;
    }

    // ═══════════════════════════════════════════════════════════
    // PASSING: lane follow until car2 leaves the scan-side LiDAR zone
    //
    //   Phase 0: confirm car2 is visible on scan side (just detected)
    //   Phase 1: wait until scan side clears → robot has passed car2
    //
    //   100% LiDAR — no dead-reckoned distance.
    // ═══════════════════════════════════════════════════════════
    void doPassing() {
        laneSlow();

        auto right = scanObjs();
        bool has_right = !right.empty();

        if (pass_phase_ == 0) {
            // Phase 0: confirm car2 still visible on right
            if (has_right) {
                pass_count_++;
                if (pass_count_ >= gcf_) {
                    pass_phase_ = 1;
                    pass_count_ = 0;
                    RCLCPP_INFO(get_logger(), "PASSING: car2 confirmed on %s", sr_ ? "right" : "left");
                }
            } else {
                pass_count_ = 0;
            }
            // If we can't see car2 for 3s, it's already behind → skip to PULL_OUT
            if (dtS() > 3.0 && pass_phase_ == 0) {
                RCLCPP_INFO(get_logger(), "PASSING: car2 already behind -> PULL_OUT");
                pullout_count_ = 0;
                pullout_phase_ = 0;
                goPause(ParkState::PULL_OUT);
                return;
            }
        } else if (pass_phase_ == 1) {
            // Phase 1: wait for scan side to clear (car2 passed behind LiDAR)
            if (!has_right) {
                pass_count_++;
                if (pass_count_ >= gcf_) {
                    pass_phase_ = 2;
                    pass_clear_time_ = dtS();
                    RCLCPP_INFO(get_logger(), "PASSING: car2 cleared, driving %.2fs extra", ppd_);
                }
            } else {
                pass_count_ = 0;
            }
        } else {
            // Phase 2: drive until ppd_ seconds after GAP detection (stable reference)
            double since_gap = duration_cast<milliseconds>(
                steady_clock::now() - gap_time_).count() / 1000.0;
            if (since_gap >= ppd_) {
                RCLCPP_INFO(get_logger(), "PASSING: gap+%.2fs done -> PULL_OUT", since_gap);
                pullout_count_ = 0;
                pullout_phase_ = 0;
                goPause(ParkState::PULL_OUT);
                return;
            }
        }

        // GAP-based trigger: if ppd_ elapsed since GAP, go to PULL_OUT regardless of phase
        {
            double since_gap = duration_cast<milliseconds>(
                steady_clock::now() - gap_time_).count() / 1000.0;
            if (since_gap >= ppd_ && pass_phase_ >= 1) {
                RCLCPP_INFO(get_logger(), "PASSING: gap+%.2fs >= ppd -> PULL_OUT (phase=%d)", since_gap, pass_phase_);
                pullout_count_ = 0;
                pullout_phase_ = 0;
                goPause(ParkState::PULL_OUT);
                return;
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
    // PULL_OUT: 3-phase K-turn maneuver into the gap
    //
    // Phase 0: Reverse STRAIGHT (align with gap level)
    // Phase 1: Forward + full steer (swing rear toward gap)
    // Phase 2: Reverse STRAIGHT into gap (guided by car2/obstacles)
    //
    // Uses car2 from raw /scan for guidance during all phases.
    // ═══════════════════════════════════════════════════════════
    void doPullOut() {
        // First 0.3s: center servo
        if (dtS() < 0.3) { stp(); return; }

        double sign = sr_ ? 1.0 : -1.0;  // CW=+1, CCW=-1
        auto car2 = findCar2InScan();

        switch (pullout_phase_) {
        case 0: {
            // Phase 0: Reverse STRAIGHT — back up to gap level
            pub(-as_, 0.0);

            // Transition: after 2.0s
            bool time_up = (dtS() >= 2.0);
            if (time_up) {
                stp();
                pullout_phase_ = 1;
                phase_t0_ = steady_clock::now();
                yaw_p1_start_ = yaw_integral_;  // snapshot for P1 rotation measurement
                RCLCPP_INFO(get_logger(),
                    "PULL_OUT P0->P1: reverse done (%.1fs) car2=[%.2fm@%.0f°] yaw0=%.2frad -> FORWARD TURN",
                    dtS(), car2.d, car2.a, yaw_p1_start_);
            }

            if (it_ % 10 == 0)
                RCLCPP_INFO(get_logger(), "PULL_OUT P0: t=%.1f car2=[%.2fm@%.0f°] L=%.2f R=%.2f",
                            dtS(), car2.d, car2.a, ld_, rd_);
            break;
        }
        case 1: {
            // Phase 1: Forward + full steer — swing rear toward gap
            // CW: forward+left(+steer) → rear goes right(toward gap)
            // CCW: forward+right(-steer) → rear goes left(toward gap)
            double ph_t = duration_cast<milliseconds>(
                steady_clock::now() - phase_t0_).count() / 1000.0;

            pub(ms_, sign * ts_);  // max speed for more forward travel

            // IMU yaw integration: end P1 when robot rotates exactly p1ta_ radians
            // (default 1.57 rad = 90°). Time fallback for safety.
            double rotated = std::abs(yaw_integral_ - yaw_p1_start_);
            bool rotation_reached = (rotated >= p1ta_);
            bool time_up = (ph_t >= p1t_);

            if (rotation_reached || time_up) {
                stp();
                pullout_phase_ = 2;
                phase_t0_ = steady_clock::now();
                RCLCPP_INFO(get_logger(),
                    "PULL_OUT P1->P2: done (%s %.1fs rot=%.2frad=%.0f°) car2=[%.2fm@%.0f°] -> REVERSE IN",
                    rotation_reached ? "IMU" : "TIME", ph_t, rotated, rotated * 180.0 / M_PI,
                    car2.d, car2.a);
            }

            if (it_ % 10 == 0)
                RCLCPP_INFO(get_logger(), "PULL_OUT P1: t=%.1f car2=[%.2fm@%.0f°] steer=%.2f L=%.2f R=%.2f",
                            ph_t, car2.d, car2.a, sign * ts_, ld_, rd_);
            break;
        }
        case 2: {
            // Phase 2: Reverse STRAIGHT into gap
            double ph_t = duration_cast<milliseconds>(
                steady_clock::now() - phase_t0_).count() / 1000.0;

            // Slight centering correction if car2 visible
            double steer = 0.0;
            if (car2.d > 0) {
                double target = sr_ ? 115.0 : 245.0;
                double error = car2.a - target;
                steer = -sign * po_k_steer_ * error;
                steer = std::clamp(steer, -0.3, 0.3);
            }

            pub(-as_ * 0.6, steer);

            // Both sides detect obstacle = parked
            if (ph_t >= 1.0 && ld_ < 0.30 && rd_ < 0.30) {
                stp();
                RCLCPP_INFO(get_logger(),
                    "PULL_OUT P2: PARKED! L=%.2f R=%.2f", ld_, rd_);
                go(ParkState::PARKED);
                return;
            }

            // One side close = in gap → DRIVE_IN for fine adjustment
            if (ph_t >= 1.0 && (ld_ < 0.25 || rd_ < 0.25)) {
                stp();
                RCLCPP_INFO(get_logger(),
                    "PULL_OUT P2: in gap L=%.2f R=%.2f -> DRIVE_IN", ld_, rd_);
                go(ParkState::DRIVE_IN);
                return;
            }

            if (it_ % 10 == 0)
                RCLCPP_INFO(get_logger(), "PULL_OUT P2: t=%.1f car2=[%.2fm@%.0f°] steer=%.2f L=%.2f R=%.2f",
                            ph_t, car2.d, car2.a, steer, ld_, rd_);
            break;
        }
        }

        // Safety timeout (total PULL_OUT time)
        if (dtS() >= pomx_) {
            RCLCPP_WARN(get_logger(), "PULL_OUT timeout (%.1fs) -> DRIVE_IN", pomx_);
            stp();
            go(ParkState::DRIVE_IN);
            return;
        }
    }

    // ═══════════════════════════════════════════════════════════
    // DRIVE_IN: reverse into gap with L/R centering correction
    //
    // Problem: after K-turn the robot may enter the gap at an angle or
    // offset (typically toward car2 side due to P1 over-rotation).
    // Fix: use L/R LiDAR balance to steer rear away from the closer
    // carrito, keeping the robot centered in the gap during reverse.
    //
    // Sign: Yahboom reverse convention pub(-speed, +steer) → rear goes
    // right. So when LEFT sensor sees closer (ld_ < rd_) we want rear
    // to go right → steer positive → formula: kc * (rd_ - ld_).
    // ═══════════════════════════════════════════════════════════
    void doDriveIn() {
        // 0.3s center servo
        if (dtS() < 0.3) { stp(); return; }

        // Centering correction: steer rear AWAY from the closer carrito
        double steer = 0.0;
        if (ld_ > 0.05 && rd_ > 0.05 && ld_ < 2.0 && rd_ < 2.0) {
            steer = kc_ * (rd_ - ld_);
            steer = std::clamp(steer, -0.3, 0.3);
        }
        pub(-as_ * 0.6, steer);

        // EMERGENCY STOP: rear wheel about to hit carrito (diagonal entry)
        // Any side < 0.18m = wheel too close to a carrito → stop NOW to avoid hit
        if (ld_ > 0.0 && ld_ < 0.18) {
            stp();
            RCLCPP_WARN(get_logger(), "PARKED! L=%.2f too close -> STOP (avoid hit)", ld_);
            go(ParkState::PARKED);
            return;
        }
        if (rd_ > 0.0 && rd_ < 0.18) {
            stp();
            RCLCPP_WARN(get_logger(), "PARKED! R=%.2f too close -> STOP (avoid hit)", rd_);
            go(ParkState::PARKED);
            return;
        }

        if (ld_ < 0.30 && rd_ < 0.30) {
            stp();
            RCLCPP_INFO(get_logger(), "PARKED! L=%.2f R=%.2f (between carritos)", ld_, rd_);
            go(ParkState::PARKED);
            return;
        }

        // Safety timeout
        if (dtS() >= 10.0) {
            stp();
            RCLCPP_WARN(get_logger(), "DRIVE_IN timeout -> PARKED");
            go(ParkState::PARKED);
            return;
        }

        if (it_ % 10 == 0)
            RCLCPP_INFO(get_logger(), "DRIVE_IN: t=%.1f L=%.2f R=%.2f steer=%.2f",
                        dtS(), ld_, rd_, steer);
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
        double s = kpc_ * cte_ * cw + kph_ * hd_ * hw + kff_ * cv_ * cvw + sb_;
        // Confidence scales correction but preserves bias
        s = (s - sb_) * c + sb_;
        return std::clamp(s, -ma_, ma_);
    }
    void laneFull() {
        double sf = 1;
        if (ls_ == 2) sf = 0.6; else if (ls_ == 3) sf = 0.8;
        pub(std::max(mns_, ms_ * (1 - kvc_ * std::abs(cv_)) * sf), laneSteer());
    }
    void laneSlow() { pub(as_, laneSteer()); }

    // ── Helpers ───────────────────────────────────────────────
    struct RObj { float d; float a; };

    // Scan-side objects within scan range (right: zone=0, left: zone=2)
    std::vector<RObj> scanObjs() {
        int target_zone = sr_ ? 0 : 2;
        std::vector<RObj> o;
        for (size_t i = 0; i < zd_.size() / 8; i++) {
            float d = zd_[i * 8], a = zd_[i * 8 + 1];
            int z = static_cast<int>(zd_[i * 8 + 2]);
            if (z == target_zone && d >= sdmn_ && d <= sdmx_)
                o.push_back({d, a});
        }
        return o;
    }

    // Find car2 in raw /scan during PULL_OUT.
    // Returns {distance, angle_degrees} or {-1, -1} if not found.
    // LiDAR convention: -180° to +180° (0=front, +90=left, -90=right)
    // CW (scan right): car2 on right → search -160° to -20°
    // CCW (scan left): car2 on left → search +20° to +160°
    RObj findCar2InScan() {
        if (!scan_) return {-1, -1};
        const auto& s = *scan_;
        constexpr double R2D = 180.0 / M_PI;

        // Original sector — covers car2 in its initial position.
        double lo = sr_ ? 70.0  : 200.0;
        double hi = sr_ ? 160.0 : 290.0;

        float min_r = 999;
        float min_a = -1;
        for (size_t i = 0; i < s.ranges.size(); i++) {
            float r = s.ranges[i];
            if (r < 0.20f || r > 0.50f) continue;  // original
            double deg = (s.angle_min + i * s.angle_increment) * R2D;
            if (deg < 0) deg += 360.0;
            if (deg < lo || deg > hi) continue;
            if (r < min_r) { min_r = r; min_a = static_cast<float>(deg); }
        }
        return (min_r < 900) ? RObj{min_r, min_a} : RObj{-1, -1};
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
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr sub_scan_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;

    // IMU yaw integration (for precise K-turn rotation measurement)
    double yaw_integral_ = 0.0;      // total integrated yaw rate (rad)
    double yaw_p1_start_ = 0.0;      // yaw_integral_ value at P1 start
    steady_clock::time_point imu_last_time_;
    bool imu_initialized_ = false;
    sensor_msgs::msg::LaserScan::SharedPtr scan_;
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
    int pass_phase_ = 0;   // 0=confirm car2, 1=wait clear, 2=drive to gap+ppd
    int pass_count_ = 0;
    double pass_clear_time_ = 0;
    steady_clock::time_point gap_time_ = steady_clock::now();

    // PULL_OUT / DRIVE_IN state
    int pullout_count_ = 0;
    int pullout_phase_ = 0;  // 0=reverse straight, 1=forward turn, 2=reverse in
    bool p1_car2_seen_ = false;  // track if car2 was visible during P1
    steady_clock::time_point phase_t0_ = steady_clock::now();
    double drive_dist_ = 0;

    // Params — lane following
    double kpc_, kph_, kff_, ms_, mns_, kvc_, ma_, sb_;
    double cw_sb_, ccw_sb_;  // per-direction steer bias
    // turn_steer per combo: [0]=HR [1]=HI [2]=AR [3]=AI
    double ts_slots_[4] = {0.85, 0.85, 0.85, 0.85};
    int ts_idx() const { return (cw_ ? 0 : 2) + (sr_ ? 0 : 1); }
    bool cw_ = true;    // clockwise=bias derecha, antihorario=bias izquierda
    bool sr_ = true;    // scan_right=detecta por derecha, false=por izquierda
    bool en_ = false;
    // Params — detection
    double mg_, sdmn_, sdmx_;
    int gcf_;
    // Params — maneuver
    double as_, ts_, ppd_, pst_, kc_, pomx_, td_, p1t_, p1ta_;
    // Params — LiDAR-guided PULL_OUT
    double po_sector_near_, po_sector_far_, po_target_angle_;
    double po_k_steer_, po_aligned_thresh_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MasterParking>());
    rclcpp::shutdown();
    return 0;
}
