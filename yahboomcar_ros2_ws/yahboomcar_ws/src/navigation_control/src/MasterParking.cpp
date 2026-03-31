/**
 * MasterParking.cpp — Perpendicular parking: K-turn + straight entry
 *
 * SCANNING → ALIGNING → K_TURN → APPROACH → CENTERING → PARKED
 *
 * Gap: 30cm wide, robot: 21cm wide → 4.5cm margin per side.
 * Entry MUST be straight — any arc clips the obstacles.
 *
 * Strategy:
 *   1. Detect gap on right while lane-following
 *   2. Align: drive forward until gap center is perpendicular (gx≈0)
 *   3. K-turn: rotate ~90° in the lane (fwd+right / rev+left cycles)
 *   4. Approach: drive straight toward gap, use L/R to verify alignment
 *   5. Center: fine L/R correction while advancing to wall
 *   6. Park: stop at target front distance
 *
 * LiDAR convention: 0°=rear, 90°=right, 180°=front
 * Transform: x = -d*cos(a), y = d*sin(a)  (+x=fwd, +y=right)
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

enum class ParkState : uint8_t {
    SCANNING=0, ALIGNING=1, K_TURN=2, APPROACH=3, CENTERING=4, PARKED=5
};
static const char* S(ParkState s) {
    const char* n[]={"SCANNING","ALIGNING","K_TURN","APPROACH","CENTERING","PARKED"};
    return n[(int)s];
}

class MasterParking : public rclcpp::Node {
public:
    MasterParking() : Node("master_parking") {
        // Lane following
        declare_parameter("kp_cte",1.5); declare_parameter("kp_heading",0.35);
        declare_parameter("kff",0.0); declare_parameter("max_speed",0.18);
        declare_parameter("kv_curve",0.85); declare_parameter("max_angular",1.0);
        declare_parameter("enabled",false);
        // Detection
        declare_parameter("scan_dist_min",0.15);
        declare_parameter("scan_dist_max",0.85);
        declare_parameter("min_gap",0.20);
        declare_parameter("gap_confirm_frames",3);
        // K-turn
        declare_parameter("approach_speed",0.10);
        declare_parameter("turn_steer",0.7);
        declare_parameter("kt_fwd_time",1.2);   // forward phase duration
        declare_parameter("kt_rev_time",0.9);    // reverse phase duration
        declare_parameter("kt_pause",0.3);        // pause between phases
        declare_parameter("kt_cycles",3);         // number of fwd+rev cycles
        // Approach & centering
        declare_parameter("k_center",1.2);
        declare_parameter("target_front_dist",0.14);
        declare_parameter("max_entry_time",20.0);
        declare_parameter("min_approach_dist",0.15); // min distance before checking "in gap"
        load();

        cmd_pub_=create_publisher<geometry_msgs::msg::Twist>("/cmd_vel",10);
        st_pub_=create_publisher<std_msgs::msg::UInt8>("/master_parking/state",10);
        sub1_=create_subscription<geometry_msgs::msg::Vector3>("/lane_detection/control_ref",10,
            [this](geometry_msgs::msg::Vector3::SharedPtr m){cte_=m->x;hd_=m->y;cv_=m->z;});
        sub2_=create_subscription<std_msgs::msg::UInt8>("/lane_detection/lane_state",10,
            [this](std_msgs::msg::UInt8::SharedPtr m){ls_=m->data;});
        sub3_=create_subscription<std_msgs::msg::Float32>("/lane_detection/confidence",10,
            [this](std_msgs::msg::Float32::SharedPtr m){cf_=m->data;});
        sub4_=create_subscription<geometry_msgs::msg::Vector3>("/obstacle_summary",10,
            [this](geometry_msgs::msg::Vector3::SharedPtr m){fd_=m->x;ld_=m->y;rd_=m->z;});
        sub5_=create_subscription<std_msgs::msg::Float32MultiArray>("/obstacle_zones",10,
            [this](std_msgs::msg::Float32MultiArray::SharedPtr m){zd_=m->data;});
        pcb_=add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter>&ps){
            for(auto&p:ps){auto&n=p.get_name();
                if(n=="kp_cte")kpc_=p.as_double();else if(n=="kp_heading")kph_=p.as_double();
                else if(n=="kff")kff_=p.as_double();else if(n=="max_speed")ms_=p.as_double();
                else if(n=="kv_curve")kvc_=p.as_double();else if(n=="max_angular")ma_=p.as_double();
                else if(n=="enabled"){en_=p.as_bool();if(!en_){st_=ParkState::SCANNING;gc_=0;}}
                else if(n=="min_gap")mg_=p.as_double();else if(n=="target_front_dist")tfd_=p.as_double();
                else if(n=="approach_speed")as_=p.as_double();else if(n=="turn_steer")ts_=p.as_double();
                else if(n=="kt_fwd_time")kt_fwd_=p.as_double();else if(n=="kt_rev_time")kt_rev_=p.as_double();
                else if(n=="kt_pause")kt_pause_=p.as_double();else if(n=="kt_cycles")kt_cyc_=p.as_int();
                else if(n=="k_center")kc_=p.as_double();else if(n=="scan_dist_min")sdmn_=p.as_double();
                else if(n=="scan_dist_max")sdmx_=p.as_double();
                else if(n=="gap_confirm_frames")gcf_=p.as_int();else if(n=="max_entry_time")met_=p.as_double();
                else if(n=="min_approach_dist")mad_=p.as_double();
            }
            rcl_interfaces::msg::SetParametersResult r;r.successful=true;return r;
        });
        timer_=create_wall_timer(50ms,std::bind(&MasterParking::tick,this));
        RCLCPP_INFO(get_logger(),"master_parking ready (K-turn + straight entry)");
    }

    ~MasterParking() {
        geometry_msgs::msg::Twist stop;
        stop.linear.x = 0.0;
        stop.angular.z = 0.0;
        cmd_pub_->publish(stop);
        RCLCPP_INFO(get_logger(), "Shutting down — stop command sent");
    }

private:
    void load(){
        kpc_=get_parameter("kp_cte").as_double();kph_=get_parameter("kp_heading").as_double();
        kff_=get_parameter("kff").as_double();ms_=get_parameter("max_speed").as_double();
        kvc_=get_parameter("kv_curve").as_double();ma_=get_parameter("max_angular").as_double();
        en_=get_parameter("enabled").as_bool();mg_=get_parameter("min_gap").as_double();
        tfd_=get_parameter("target_front_dist").as_double();as_=get_parameter("approach_speed").as_double();
        ts_=get_parameter("turn_steer").as_double();
        kt_fwd_=get_parameter("kt_fwd_time").as_double();kt_rev_=get_parameter("kt_rev_time").as_double();
        kt_pause_=get_parameter("kt_pause").as_double();kt_cyc_=get_parameter("kt_cycles").as_int();
        kc_=get_parameter("k_center").as_double();
        sdmn_=get_parameter("scan_dist_min").as_double();sdmx_=get_parameter("scan_dist_max").as_double();
        gcf_=get_parameter("gap_confirm_frames").as_int();met_=get_parameter("max_entry_time").as_double();
        mad_=get_parameter("min_approach_dist").as_double();
    }

    void tick(){
        it_++;
        std_msgs::msg::UInt8 m; m.data=(uint8_t)st_; st_pub_->publish(m);
        if(!en_){stp();return;}
        switch(st_){
            case ParkState::SCANNING:doScan();break;
            case ParkState::ALIGNING:doAlign();break;
            case ParkState::K_TURN:doKTurn();break;
            case ParkState::APPROACH:doApproach();break;
            case ParkState::CENTERING:doCenter();break;
            case ParkState::PARKED:stp();break;
        }
    }
    void go(ParkState s){
        RCLCPP_INFO(get_logger(),"%s -> %s",S(st_),S(s));
        st_=s;t0_=steady_clock::now();
    }
    double dt()const{return duration_cast<milliseconds>(steady_clock::now()-t0_).count()/1000.0;}

    // ═══════════════════════════════════════════════
    // SCANNING: follow lane, detect gap on right
    // ═══════════════════════════════════════════════
    void doScan(){
        auto o=rObjs();
        if(!o.empty()) laneSlow(); else {laneFull();gc_=0;return;}
        if(it_%10==0){
            std::string s="SCAN "+std::to_string(o.size())+":";
            for(auto&x:o)s+=" ("+std::to_string(x.d).substr(0,4)+"m,"+std::to_string((int)x.a)+"°)";
            RCLCPP_INFO(get_logger(),"%s",s.c_str());
        }
        if(o.size()<2){gc_=0;return;}
        std::sort(o.begin(),o.end(),[](auto&a,auto&b){return a.a>b.a;});
        for(size_t i=0;i+1<o.size();i++){
            double g=gapDist(o[i],o[i+1]);
            if(g>=mg_){
                gc_++;
                if(gc_>=gcf_){
                    // Compute gap center in robot frame
                    double af=o[i].a*M_PI/180, ar=o[i+1].a*M_PI/180;
                    double xf=-o[i].d*cos(af), yf=o[i].d*sin(af);
                    double xr=-o[i+1].d*cos(ar), yr=o[i+1].d*sin(ar);
                    gap_gx_=(xf+xr)/2;  // forward distance to gap center
                    gap_gy_=(yf+yr)/2;  // lateral distance to gap center
                    align_dist_=std::max(0.0, gap_gx_);
                    dist_traveled_=0;
                    RCLCPP_INFO(get_logger(),
                        "GAP! %.2fm | gx=%.2f gy=%.2f align=%.2f | fwd(%.2fm,%.0f°) rear(%.2fm,%.0f°)",
                        g, gap_gx_, gap_gy_, align_dist_,
                        o[i].d, o[i].a, o[i+1].d, o[i+1].a);
                    go(ParkState::ALIGNING);
                }
                return;
            }
        }
        gc_=0;
    }

    // ═══════════════════════════════════════════════
    // ALIGNING: drive forward until gap center is perpendicular
    // ═══════════════════════════════════════════════
    void doAlign(){
        laneSlow();
        dist_traveled_ += as_ * 0.05;  // integrate at 20Hz
        if(it_%10==0)
            RCLCPP_INFO(get_logger(),"ALIGN: dist=%.3f/%.3f",dist_traveled_,align_dist_);
        if(dist_traveled_ >= align_dist_){
            kt_phase_=0; kt_cycle_=0;
            go(ParkState::K_TURN);
            return;
        }
        if(dt()>10.0){
            RCLCPP_WARN(get_logger(),"ALIGN timeout");
            st_=ParkState::SCANNING;gc_=0;
        }
    }

    // ═══════════════════════════════════════════════
    // K_TURN: rotate ~90° in the lane
    //   Cycle: fwd+right → pause → rev+left → pause
    //   Repeat kt_cycles times
    // ═══════════════════════════════════════════════
    void doKTurn(){
        double pt=dt();  // time in current phase

        switch(kt_phase_){
            case 0: // Forward + right steer
                pub(as_, -ts_);
                if(pt >= kt_fwd_){
                    stp(); kt_phase_=1; t0_=steady_clock::now();
                    RCLCPP_INFO(get_logger(),"KT[%d] fwd done (%.1fs)",kt_cycle_,pt);
                }
                break;
            case 1: // Pause
                stp();
                if(pt >= kt_pause_){ kt_phase_=2; t0_=steady_clock::now(); }
                break;
            case 2: // Reverse + left steer
                pub(-as_, ts_);
                if(pt >= kt_rev_){
                    stp(); kt_phase_=3; t0_=steady_clock::now();
                    RCLCPP_INFO(get_logger(),"KT[%d] rev done (%.1fs)",kt_cycle_,pt);
                }
                break;
            case 3: // Pause, then check if done
                stp();
                if(pt >= kt_pause_){
                    kt_cycle_++;
                    if(kt_cycle_ >= kt_cyc_){
                        RCLCPP_INFO(get_logger(),"K-turn complete! %d cycles",kt_cycle_);
                        approach_dist_=0;
                        go(ParkState::APPROACH);
                    } else {
                        kt_phase_=0; t0_=steady_clock::now();
                    }
                }
                break;
        }

        // Safety timeout: 20s max for entire K-turn
        double total_kt = kt_cycle_*(kt_fwd_+kt_rev_+2*kt_pause_) + pt;
        if(total_kt > 20.0){
            RCLCPP_WARN(get_logger(),"K-turn timeout");
            approach_dist_=0;
            go(ParkState::APPROACH);
        }
    }

    // ═══════════════════════════════════════════════
    // APPROACH: drive straight toward gap
    //   After K-turn, robot should be pointing ~perpendicular to the lane.
    //   Drive forward until both L and R detect obstacles (= inside gap)
    //   Must travel at least min_approach_dist before checking.
    // ═══════════════════════════════════════════════
    void doApproach(){
        double t=dt();
        approach_dist_ += as_ * 0.05;

        // Safety: front too close
        if(fd_<0.08 && fd_<900){
            stp();
            RCLCPP_INFO(get_logger(),"APPROACH hit front %.2f -> PARKED",fd_);
            go(ParkState::PARKED);return;
        }

        // Drive forward, steer away from whichever side is closer
        double steer = 0;
        if(rd_<0.5 || ld_<0.5){
            // If only one side visible, steer away from it
            double ld_eff = (ld_<900) ? ld_ : 0.5;
            double rd_eff = (rd_<900) ? rd_ : 0.5;
            steer = kc_ * (ld_eff - rd_eff);
            steer = std::clamp(steer, -0.4, 0.4);
        }
        pub(as_, steer);

        // Check "in gap" only after traveling minimum distance
        bool in_gap = (ld_<0.25 && rd_<0.25);  // both within 25cm = inside 30cm gap
        if(approach_dist_ >= mad_ && in_gap){
            RCLCPP_INFO(get_logger(),"IN GAP! L=%.2f R=%.2f dist=%.2f -> CENTERING",
                ld_,rd_,approach_dist_);
            go(ParkState::CENTERING);return;
        }

        // Timeout
        if(t > met_){
            RCLCPP_INFO(get_logger(),"APPROACH timeout -> CENTERING");
            go(ParkState::CENTERING);return;
        }

        if(it_%10==0)
            RCLCPP_INFO(get_logger(),"APPROACH: dist=%.2f F=%.2f L=%.2f R=%.2f steer=%.2f",
                approach_dist_,fd_,ld_,rd_,steer);
    }

    // ═══════════════════════════════════════════════
    // CENTERING: fine L/R correction, advance to wall
    // ═══════════════════════════════════════════════
    void doCenter(){
        double t=dt();

        // Stop conditions
        if(fd_<=tfd_ && fd_<900){
            stp();
            RCLCPP_INFO(get_logger(),"PARKED! F=%.2f L=%.2f R=%.2f",fd_,ld_,rd_);
            go(ParkState::PARKED);return;
        }
        if(t>met_){
            stp();
            RCLCPP_INFO(get_logger(),"PARKED (timeout) F=%.2f",fd_);
            go(ParkState::PARKED);return;
        }

        // Center between left and right obstacles
        double steer=kc_*(ld_-rd_);
        steer=std::clamp(steer,-ma_*0.3,ma_*0.3);  // tight clamp for 4.5cm margin
        double sp=as_*0.5;  // half speed for precision
        if(fd_<tfd_+0.10 && fd_<900) sp*=0.5;  // slower near wall
        pub(sp,steer);

        if(it_%10==0)
            RCLCPP_INFO(get_logger(),"CENTER: F=%.2f L=%.2f R=%.2f steer=%.2f",fd_,ld_,rd_,steer);
    }

    // ── Lane following ──
    double laneSteer(){
        double cw=1,hw=1,cvw=1;
        switch(ls_){case 0:break;case 1:cw=0.55;hw=1.5;break;case 2:cw=0.15;hw=1.0;cvw=0.5;break;case 3:cw=0.65;hw=1.15;cvw=0.9;break;}
        double c=std::max(0.3,(double)cf_);
        double s=kpc_*cte_*cw+kph_*hd_*hw+kff_*cv_*cvw;
        return std::clamp(s*c,-ma_,ma_);
    }
    void laneFull(){
        double sf=1; if(ls_==2)sf=0.6;else if(ls_==3)sf=0.8;
        pub(std::max(0.05,ms_*(1-kvc_*std::abs(cv_))*sf),laneSteer());
    }
    void laneSlow(){ pub(as_,laneSteer()); }

    // ── Helpers ──
    struct RObj { float d; float a; };
    std::vector<RObj> rObjs(){
        std::vector<RObj> o;
        for(size_t i=0;i<zd_.size()/8;i++){
            float d=zd_[i*8],a=zd_[i*8+1];int z=(int)zd_[i*8+2];
            if(z==0&&d>=sdmn_&&d<=sdmx_) o.push_back({d,a});
        } return o;
    }
    double gapDist(const RObj&a,const RObj&b){
        double dt=std::abs(a.a-b.a)*M_PI/180;
        return std::sqrt(a.d*a.d+b.d*b.d-2*a.d*b.d*std::cos(dt));
    }
    void pub(double v,double w){geometry_msgs::msg::Twist t;t.linear.x=v;t.angular.z=w;cmd_pub_->publish(t);}
    void stp(){geometry_msgs::msg::Twist t;cmd_pub_->publish(t);}

    // ── Members ──
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr st_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr sub1_,sub4_;
    rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr sub2_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr sub3_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub5_;
    rclcpp::TimerBase::SharedPtr timer_;
    OnSetParametersCallbackHandle::SharedPtr pcb_;

    ParkState st_=ParkState::SCANNING;
    steady_clock::time_point t0_=steady_clock::now();
    int it_=0;

    // Sensor data
    double cte_=0,hd_=0,cv_=0; uint8_t ls_=2; float cf_=0;
    double fd_=999,ld_=999,rd_=999;
    std::vector<float> zd_;

    // Detection state
    int gc_=0;
    double gap_gx_=0, gap_gy_=0;
    double align_dist_=0, dist_traveled_=0;

    // K-turn state
    int kt_phase_=0;   // 0=fwd, 1=pause, 2=rev, 3=pause
    int kt_cycle_=0;   // current cycle count

    // Approach state
    double approach_dist_=0;

    // Params — lane following
    double kpc_,kph_,kff_,ms_,kvc_,ma_;
    bool en_=false;
    // Params — detection
    double mg_,sdmn_,sdmx_;
    int gcf_;
    // Params — K-turn
    double as_,ts_,kt_fwd_,kt_rev_,kt_pause_;
    int kt_cyc_;
    // Params — approach/centering
    double kc_,tfd_,met_,mad_;
};

int main(int argc,char**argv){rclcpp::init(argc,argv);rclcpp::spin(std::make_shared<MasterParking>());rclcpp::shutdown();}
