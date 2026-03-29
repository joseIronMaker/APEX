/**
 * MasterParking.cpp — Autonomous perpendicular parking (K-turn)
 *
 * SCANNING → ALIGNING → TURNING → ENTERING → PARKED
 *
 * K-turn in the lane: alternating forward-right and reverse-left
 * to rotate heading ~90° without sweeping through the gap.
 * Then straight entry into the gap with L/R centering.
 * Straight entry width = robot width (21cm), no arc sweep.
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

struct RObj { float d; float a; };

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
        declare_parameter("turn_steer",0.7);
        declare_parameter("turn_duration",8.0);
        declare_parameter("align_angle",95.0);
        declare_parameter("k_center",0.8);
        declare_parameter("scan_dist_min",0.15);
        declare_parameter("scan_dist_max",0.85);
        declare_parameter("gap_confirm_frames",2);
        declare_parameter("max_entry_time",20.0);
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
        RCLCPP_INFO(get_logger(),"master_parking ready (K-turn)");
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
    void go(ParkState s){
        RCLCPP_INFO(get_logger(),"%s->%s",S(st_),S(s));st_=s;t0_=steady_clock::now();
        if(s==ParkState::TURNING){kp_=0;heading_acc_=0;pt0_=steady_clock::now();}
        if(s==ParkState::ENTERING){ep_=0;pt0_=steady_clock::now();}
    }
    double dt()const{return duration_cast<milliseconds>(steady_clock::now()-t0_).count()/1000.0;}

    // ── SCANNING ──
    void doScan(){
        auto o=rObjs();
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
            double near_d=std::min(o[i].d,o[i+1].d);
            float near_a=(o[i].d<o[i+1].d)?o[i].a:o[i+1].a;
            if(g>=mg_ && near_d>=0.25 && near_d<=0.55 && near_a>=95.0f && near_a<=130.0f){
                gc_++;
                if(gc_>=gcf_){
                    double af=o[i].a*M_PI/180, ar=o[i+1].a*M_PI/180;
                    double xf=-o[i].d*cos(af), yf=o[i].d*sin(af);
                    double xr=-o[i+1].d*cos(ar), yr=o[i+1].d*sin(ar);
                    double gx=(xf+xr)/2, gy=(yf+yr)/2;

                    gap_gy_ = gy;  // save for ENTERING approach distance
                    // Align: drive forward gx so gap center is perpendicular
                    align_dist_ = std::max(0.0, gx);
                    dist_traveled_ = 0;

                    RCLCPP_INFO(get_logger(),
                        "GAP! %.2fm gx=%.2f gy=%.2f align=%.2fm "
                        "fwd(%.2fm,%.0f°) rear(%.2fm,%.0f°)",
                        g, gx, gy, align_dist_,
                        o[i].d, o[i].a, o[i+1].d, o[i+1].a);
                    go(ParkState::ALIGNING);
                }
                return;
            }
        }
        gc_=0;
    }

    // ── ALIGNING: drive forward so gap center is perpendicular ──
    void doAlign(){
        laneSlow();
        dist_traveled_ += as_ * 0.05;
        if(it_%10==0)
            RCLCPP_INFO(get_logger(),"ALIGN: dist=%.3f/%.3f",dist_traveled_,align_dist_);
        if(dist_traveled_ >= align_dist_){ go(ParkState::TURNING); return; }
        if(dt()>12.0){RCLCPP_WARN(get_logger(),"ALIGN timeout");st_=ParkState::SCANNING;gc_=0;}
    }

    // ── TURNING: K-turn (3-point turn) in the lane ──
    // kp_=0: forward+right, kp_=1: stop, kp_=2: reverse+left, kp_=3: stop
    void doTurn(){
        double t=dt();
        double pt=duration_cast<milliseconds>(steady_clock::now()-pt0_).count()/1000.0;
        double steer = 0.35;  // moderate steer for K-turn

        if(heading_acc_ >= M_PI/2.0){
            // Done! ~90° accumulated
            stp();
            RCLCPP_INFO(get_logger(),"K-turn done! heading=%.0f° cycles=%d",
                heading_acc_*180/M_PI, kp_/4+1);
            go(ParkState::ENTERING);
            return;
        }
        if(t>20.0){
            RCLCPP_WARN(get_logger(),"K-turn timeout");
            go(ParkState::ENTERING);
            return;
        }

        switch(kp_%4){
            case 0: // Forward + right steer
                pub(as_, -steer);
                heading_acc_ += steer * 0.05;  // accumulate heading change per tick
                if(pt>0.8){
                    stp(); kp_++; pt0_=steady_clock::now();
                    RCLCPP_INFO(get_logger(),"KT fwd done: heading=%.0f°",heading_acc_*180/M_PI);
                }
                break;
            case 1: // Brief stop
                stp();
                if(pt>0.3){ kp_++; pt0_=steady_clock::now(); }
                break;
            case 2: // Reverse + left steer (heading continues CW)
                pub(-as_, steer);
                heading_acc_ += steer * 0.05;  // reverse+left = same CW heading change
                if(pt>0.6){
                    stp(); kp_++; pt0_=steady_clock::now();
                    RCLCPP_INFO(get_logger(),"KT rev done: heading=%.0f°",heading_acc_*180/M_PI);
                }
                break;
            case 3: // Brief stop
                stp();
                if(pt>0.3){ kp_++; pt0_=steady_clock::now(); }
                break;
        }
    }

    // ── ENTERING: drive straight toward gap, center, park ──
    // ep_=0: approach (straight toward gap), ep_=1: in gap with centering
    void doEnter(){
        double t=dt();
        bool in=(ld_<0.8&&rd_<0.8);
        double dLR=std::abs(ld_-rd_);

        if(fd_<0.08){go(ParkState::PARKED);return;}
        if(t>met_){RCLCPP_INFO(get_logger(),"Entry timeout");go(ParkState::PARKED);return;}

        if(ep_==0){ // ── APPROACH: drive straight toward gap ──
            pub(as_*0.5, 0);  // straight, no steer
            if(in){
                ep_=1;
                RCLCPP_INFO(get_logger(),"IN GAP! L=%.3f R=%.3f",ld_,rd_);
                return;
            }
            if(it_%10==0)RCLCPP_INFO(get_logger(),"APPROACH: F=%.3f L=%.3f R=%.3f t=%.1f",fd_,ld_,rd_,t);

        } else { // ── IN GAP: forward with centering ──
            if(fd_<=tfd_){
                RCLCPP_INFO(get_logger(),"PARKED! F=%.3f L=%.3f R=%.3f",fd_,ld_,rd_);
                go(ParkState::PARKED);return;
            }
            if(in&&fd_>2.0&&t>8.0){
                RCLCPP_INFO(get_logger(),"PARKED gap! L=%.3f R=%.3f",ld_,rd_);
                go(ParkState::PARKED);return;
            }
            double s=kc_*(ld_-rd_);
            s=std::clamp(s,-ma_*0.4,ma_*0.4);
            double sp=as_*0.5; if(fd_<tfd_+0.10)sp*=0.5;
            pub(sp,s);
            if(it_%10==0)RCLCPP_INFO(get_logger(),"ENTER: F=%.3f L=%.3f R=%.3f s=%.2f",fd_,ld_,rd_,s);
        }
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
    double align_dist_=0, dist_traveled_=0, gap_gy_=0;
    // K-turn state
    int kp_=0;  // K-turn phase (0=fwd, 1=stop, 2=rev, 3=stop, repeats)
    double heading_acc_=0;  // accumulated heading change (radians)
    // Enter state
    int ep_=0;
    steady_clock::time_point pt0_;
    // Params
    double kpc_,kph_,kff_,ms_,kvc_,ma_;
    bool en_=false;
    double mg_,tfd_,as_,ts_,td_,aa_,kc_,sdmn_,sdmx_,met_;
    int gcf_;
};

int main(int argc,char**argv){rclcpp::init(argc,argv);rclcpp::spin(std::make_shared<MasterParking>());rclcpp::shutdown();}
