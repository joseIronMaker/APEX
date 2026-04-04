commit b6263bcbde2dd5965c6f7e06e9e5d59b9fe9ad02
Author: Jose Balbuena <josebalbuena181096@gmail.com>
Date:   Wed Apr 1 23:56:28 2026 -0600

    Tune parking: calibrated defaults from live testing
    
    - pass_distance=0.55, reverse_time=1.5, turn_steer=1.2
    - scan_dist_max=0.40 (avoid premature detection from far)
    - max_speed=0.15, straight_back_dist=0.40
    - Add final straightening phase: full left steer + forward 1s before reverse
    - Sync code/launch/parking_server defaults to match tested values
    
    Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>

diff --git a/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterParking.cpp b/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterParking.cpp
index b2e473d..d84072f 100644
--- a/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterParking.cpp
+++ b/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterParking.cpp
@@ -71,11 +71,11 @@ public:
         declare_parameter("approach_speed", 0.10);
         declare_parameter("turn_steer", 1.2);
         declare_parameter("pass_distance", 0.55);    // drive past gap before reversing
-        declare_parameter("reverse_time", 1.8);       // reverse + right steer duration
+        declare_parameter("reverse_time", 1.5);       // reverse + left steer duration
         declare_parameter("adjust_time", 1.0);        // forward + left steer duration
         declare_parameter("pause_time", 0.4);         // pause between phases
         declare_parameter("maneuver_cycles", 2);      // reverse+adjust repetitions
-        declare_parameter("straight_back_dist", 0.16);// dead-reckon depth (gap-robot-clearance)
+        declare_parameter("straight_back_dist", 0.40);// dead-reckon depth (gap-robot-clearance)
         declare_parameter("k_center", 0.5);           // centering gain during straight back
 
         load();
@@ -364,6 +364,7 @@ private:
     void finishManeuverPhase() {
         maneuver_cycle_++;
         if (maneuver_cycle_ >= mc_) {
+            back_phase_ = 0;
             back_dist_ = 0;
             goPause(ParkState::STRAIGHT_BACK);
         } else {
@@ -372,24 +373,41 @@ private:
     }
 
     // ═══════════════════════════════════════════════════════════
-    // STRAIGHT_BACK: reverse into gap with centering while possible
-    //   Near the gap entrance the LiDAR still sees the front edges
-    //   of both cars (rd_/ld_ valid). Use them to center.
-    //   Once deeper inside, sides drop below range_min (8cm) or
-    //   leave the FOV → steer=0, pure dead-reckoning the rest.
+    // STRAIGHT_BACK: 3 sub-phases
+    //   Phase 0: brief forward + slight steer to correct angle
+    //   Phase 1: pause — servo centers
+    //   Phase 2: straight reverse to the wall (dead-reckoned)
     // ═══════════════════════════════════════════════════════════
     void doStraightBack() {
-        double sp = as_ * 0.6;
+        double t = dtS();
+
+        // Phase 0: servo izquierda + adelante → enderezar
+        if (back_phase_ == 0) {
+            pub(as_, ts_);                    // full left steer + forward
+            if (t >= 1.0) {
+                stp();
+                back_phase_ = 1;
+                t0_ = steady_clock::now();
+                RCLCPP_INFO(get_logger(), "BACK: straightened");
+            }
+            return;
+        }
 
-        // Center while both sides are visible (between 8cm and 30cm)
-        double steer = 0;
-        bool sides_visible = rd_ > 0.06 && rd_ < 0.35 && ld_ > 0.06 && ld_ < 0.35;
-        if (sides_visible) {
-            steer = kc_ * (ld_ - rd_);            // CW convention: push away from closer side
-            steer = std::clamp(steer, -0.3, 0.3);
+        // Phase 1: pause
+        if (back_phase_ == 1) {
+            stp();
+            if (dtS() >= 0.3) {
+                back_phase_ = 2;
+                t0_ = steady_clock::now();
+                back_dist_ = 0;
+                RCLCPP_INFO(get_logger(), "BACK: reversing to wall");
+            }
+            return;
         }
 
-        pub(-sp, steer);
+        // Phase 2: straight reverse
+        double sp = as_ * 0.6;
+        pub(-sp, 0.0);
         back_dist_ += sp * 0.05;
 
         if (back_dist_ >= sbd_) {
@@ -400,9 +418,7 @@ private:
         }
 
         if (it_ % 10 == 0)
-            RCLCPP_INFO(get_logger(), "BACK: %.3f/%.3f R=%.2f L=%.2f st=%.2f %s",
-                        back_dist_, sbd_, rd_, ld_, steer,
-                        sides_visible ? "CENTER" : "BLIND");
+            RCLCPP_INFO(get_logger(), "BACK: %.3f/%.3f", back_dist_, sbd_);
 
         if (dtS() > 15.0) {
             stp();
@@ -493,6 +509,7 @@ private:
     // Maneuver state
     double pass_dist_ = 0;
     int maneuver_cycle_ = 0;
+    int back_phase_ = 0;      // 0=align fwd, 1=pause, 2=reverse
     double back_dist_ = 0;
 
     // Params — lane following
