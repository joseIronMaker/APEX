/**
 * MasterParking.cpp — Autonomous perpendicular parking controller
 *
 * SCANNING → ALIGNING → TURNING → ENTERING → PARKED
 *
 * Uses geometric computation: when gap is detected, calculates the exact
 * forward distance to travel before turning, and the exact turn rate and
 * duration for a 90° arc that lands the robot in the gap center.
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
    SCANNING=0, ALIGNING=1, TURNING=2, ENTERING=3, PARKED=4
};
static const char* S(ParkState s) {
    const char* n[]={"SCANNING","ALIGNING","TURNING","ENTERING","PARKED"};
    return n[(int)s];
}

struct RObj { float d; float a; };  // distance, angle(degrees)

class MasterParking : public rclcpp::Node {
public:
    MasterParking() : Node("master_parking") {
        declare_parameter("kp_cte",0.85); declare_parameter("kp_heading",0.6);
        declare_parameter("kff",0.2); declare_parameter("max_speed",0.22);
        declare_parameter("kv_curve",0.85); declare_parameter("max_angular",1.0);
        declare_parameter("enabled",false);
        declare_parameter("min_gap",0.20);
        declare_parameter("target_front_dist",0.14);
        declare_parameter("approach_speed",0.12);
        declare_parameter("turn_steer",0.7);        // max turn steer (cap)
        declare_parameter("turn_duration",6.0);      // max turn duration (cap)
        declare_parameter("align_angle",95.0);       // not used for trigger anymore, kept for UI
        declare_parameter("k_center",0.8);
        declare_parameter("scan_dist_min",0.15);
        declare_parameter("scan_dist_max",0.85);
        declare_parameter("gap_confirm_frames",2);
        declare_parameter("max_entry_time",8.0);
        load();

        cmd_pub_=create_publisher<geometry_msgs::msg::Twist>("/cmd_vel",10);
        st_pub_=create_publisher<std_msgs::msg::UInt8>("/master_parking/state",10);
        sub1_=create_subscription<geometry_msgs::msg::Vector3>("/lane_detection/control_ref",10,
            [this](const geometry_msgs::msg::Vector3::SharedPtr m){cte_=m->x;hd_=m->y;cv_=m->z;});
        sub2_=create_subscription<std_msgs::msg::UInt8>("/lane_detection/lane_state",10,
            [this](const std_msgs::msg::UInt8::SharedPtr m){ls_=m->data;});
        sub3_=create_subscription<std_msgs::msg::Float32>("/lane_detection/confidence",10,
            [this](const std_msgs::msg::Float32::SharedPtr m){cf_=m->data;});
        sub4_=create_subscription<geometry_msgs::msg::Vector3>("/obstacle_summary",10,
            [this](const geometry_msgs::msg::Vector3::SharedPtr m){fd_=m->x;ld_=m->y;rd_=m->z;});
        sub5_=create_subscription<std_msgs::msg::Float32MultiArray>("/obstacle_zones",10,
            [this](const std_msgs::msg::Float32MultiArray::SharedPtr m){zd_=m->data;});
        pcb_=add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter>&ps){
            for(auto&p:ps){auto&n=p.get_name();
                if(n=="kp_cte")kpc_=p.as_double();else if(n=="kp_heading")kph_=p.as_double();
                else if(n=="kff")kff_=p.as_double();else if(n=="max_speed")ms_=p.as_double();
                else if(n=="kv_curve")kvc_=p.as_double();else if(n=="max_angular")ma_=p.as_double();
                else if(n=="enabled"){en_=p.as_bool();if(!en_){st_=ParkState::SCANNING;gc_=0;}}
                else if(n=="min_gap")mg_=p.as_double();else if(n=="target_front_dist")tfd_=p.as_double();
                else if(n=="approach_speed")as_=p.as_double();else if(n=="turn_steer")ts_=p.as_double();
                else if(n=="turn_duration")td_=p.as_double();else if(n=="align_angle")aa_=p.as_double();
                else if(n=="k_center")kc_=p.as_double();else if(n=="scan_dist_min")sdmn_=p.as_double();
                else if(n=="scan_dist_max")sdmx_=p.as_double();
                else if(n=="gap_confirm_frames")gcf_=p.as_int();else if(n=="max_entry_time")met_=p.as_double();
            }
            rcl_interfaces::msg::SetParametersResult r;r.successful=true;return r;
        });
        timer_=create_wall_timer(50ms,std::bind(&MasterParking::tick,this));
        RCLCPP_INFO(get_logger(),"master_parking ready (geometric)");
    }
private:
    void load(){
        kpc_=get_parameter("kp_cte").as_double();kph_=get_parameter("kp_heading").as_double();
        kff_=get_parameter("kff").as_double();ms_=get_parameter("max_speed").as_double();
        kvc_=get_parameter("kv_curve").as_double();ma_=get_parameter("max_angular").as_double();
        en_=get_parameter("enabled").as_bool();mg_=get_parameter("min_gap").as_double();
        tfd_=get_parameter("target_front_dist").as_double();as_=get_parameter("approach_speed").as_double();
        ts_=get_parameter("turn_steer").as_double();td_=get_parameter("turn_duration").as_double();
        aa_=get_parameter("align_angle").as_double();kc_=get_parameter("k_center").as_double();
        sdmn_=get_parameter("scan_dist_min").as_double();sdmx_=get_parameter("scan_dist_max").as_double();
        gcf_=get_parameter("gap_confirm_frames").as_int();met_=get_parameter("max_entry_time").as_double();
    }

    void tick(){
        it_++;
        std_msgs::msg::UInt8 m; m.data=(uint8_t)st_; st_pub_->publish(m);
        if(!en_){stp();return;}
        switch(st_){
            case ParkState::SCANNING:doScan();break; case ParkState::ALIGNING:doAlign();break;
            case ParkState::TURNING:doTurn();break; case ParkState::ENTERING:doEnter();break;
            case ParkState::PARKED:stp();break;
        }
    }
    void go(ParkState s){RCLCPP_INFO(get_logger(),"%s->%s",S(st_),S(s));st_=s;t0_=steady_clock::now();}
    double dt()const{return duration_cast<milliseconds>(steady_clock::now()-t0_).count()/1000.0;}

    // ── SCANNING ──
    void doScan(){
        auto o=rObjs();
        // Debug: log every 2s regardless
        if(it_%40==0){
            RCLCPP_INFO(get_logger(),"DBG zd_sz=%zu rObjs=%zu sdmn=%.2f sdmx=%.2f",
                zd_.size(), o.size(), sdmn_, sdmx_);
        }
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
            // Near object must be close and roughly perpendicular (85°-125°)
            // Far object just needs gap >= min_gap (robot fits between them)
            double near_d=std::min(o[i].d,o[i+1].d);
            float near_a=(o[i].d<o[i+1].d)?o[i].a:o[i+1].a;
            if(g>=mg_ && near_d>=0.25 && near_d<=0.55 && near_a>=95.0f && near_a<=130.0f){
                gc_++;
                if(gc_>=gcf_){
                    // Compute gap center in Cartesian
                    double af=o[i].a*M_PI/180, ar=o[i+1].a*M_PI/180;
                    double xf=-o[i].d*cos(af), yf=o[i].d*sin(af);   // fwd obj: forward, right
                    double xr=-o[i+1].d*cos(ar), yr=o[i+1].d*sin(ar); // rear obj
                    double gx=(xf+xr)/2, gy=(yf+yr)/2;  // gap center: forward, right

                    // Geometric 75° arc: shorter turn to avoid clipping second object
                    align_dist_ = std::max(0.0, gx - gy);
                    double R = std::max(0.10, gy + 0.05);  // slightly wider arc
                    comp_steer_ = std::clamp(as_ / R, 0.2, (double)ts_);  // ω = v/R
                    comp_turn_t_ = std::clamp((M_PI/2.0) / comp_steer_, 0.5, (double)td_);
                    dist_traveled_ = 0;

                    RCLCPP_INFO(get_logger(),
                        "GAP! %.2fm gx=%.2f gy=%.2f align=%.2fm R=%.2f steer=%.2f turn=%.2fs "
                        "fwd(%.2fm,%.0f°) rear(%.2fm,%.0f°)",
                        g, gx, gy, align_dist_, R, comp_steer_, comp_turn_t_,
                        o[i].d, o[i].a, o[i+1].d, o[i+1].a);
                    go(ParkState::ALIGNING);
                }
                return;
            }
        }
        gc_=0;
    }

    // ── ALIGNING: drive forward align_dist_ then turn ──
    void doAlign(){
        laneSlow();
        dist_traveled_ += as_ * 0.05;  // 20Hz
        if(it_%10==0)
            RCLCPP_INFO(get_logger(),"ALIGN: dist=%.3f/%.3f",dist_traveled_,align_dist_);
        if(dist_traveled_ >= align_dist_){ go(ParkState::TURNING); return; }
        if(dt()>8.0){RCLCPP_WARN(get_logger(),"ALIGN timeout");st_=ParkState::SCANNING;gc_=0;}
    }

    // ── TURNING: constant arc ──
    void doTurn(){
        double t=dt();
        if(t<comp_turn_t_){
            pub(as_, -comp_steer_);
        } else {
            RCLCPP_INFO(get_logger(),"Turn done %.2fs steer=%.2f",t,comp_steer_);
            go(ParkState::ENTERING);
        }
        if(fd_<0.08){RCLCPP_WARN(get_logger(),"Emergency!");stp();go(ParkState::PARKED);}
    }

    // ── ENTERING: forward with centering, reverse if too close to a side ──
    void doEnter(){
        double t=dt();
        bool in=(ld_<0.8&&rd_<0.8);
        if(fd_<=tfd_){RCLCPP_INFO(get_logger(),"PARKED box! F=%.3f",fd_);go(ParkState::PARKED);return;}
        if(in&&fd_>2.0&&t>3.0){RCLCPP_INFO(get_logger(),"PARKED gap! L=%.3f R=%.3f",ld_,rd_);go(ParkState::PARKED);return;}
        if(fd_<0.08){go(ParkState::PARKED);return;}
        if(t>met_){RCLCPP_INFO(get_logger(),"Entry timeout");go(ParkState::PARKED);return;}

        // If too close to one side, reverse briefly and steer away
        if(in && (ld_<0.15 || rd_<0.15)){
            double rev_steer = (ld_<rd_) ? -0.3 : 0.3;  // steer away from close side
            pub(-as_*0.5, rev_steer);
            if(it_%10==0)RCLCPP_INFO(get_logger(),"ENTER REV: L=%.3f R=%.3f s=%.2f t=%.1f",ld_,rd_,rev_steer,t);
            return;
        }

        double s=0;
        if(in) s=kc_*(ld_-rd_);
        s=std::clamp(s,-ma_*0.4,ma_*0.4);
        double sp=as_*0.7; if(in)sp*=0.6; if(fd_<tfd_+0.10)sp*=0.4;
        pub(sp,s);
        if(it_%10==0)RCLCPP_INFO(get_logger(),"ENTER: F=%.3f L=%.3f R=%.3f s=%.2f t=%.1f%s",fd_,ld_,rd_,s,t,in?" [IN]":"");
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

    // Members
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
    double cte_=0,hd_=0,cv_=0; uint8_t ls_=2; float cf_=0;
    double fd_=999,ld_=999,rd_=999;
    std::vector<float> zd_;
    int gc_=0;
    // Computed geometric values
    double align_dist_=0, comp_steer_=0, comp_turn_t_=0, dist_traveled_=0;
    // Params
    double kpc_,kph_,kff_,ms_,kvc_,ma_;
    bool en_=false;
    double mg_,tfd_,as_,ts_,td_,aa_,kc_,sdmn_,sdmx_,met_;
    int gcf_;
};

int main(int argc,char**argv){rclcpp::init(argc,argv);rclcpp::spin(std::make_shared<MasterParking>());rclcpp::shutdown();}
