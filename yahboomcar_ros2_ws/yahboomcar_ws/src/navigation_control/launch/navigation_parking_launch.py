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

diff --git a/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_parking_launch.py b/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_parking_launch.py
index be1ca96..50fa1e9 100644
--- a/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_parking_launch.py
+++ b/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_parking_launch.py
@@ -91,11 +91,11 @@ def generate_launch_description():
                 'approach_speed': 0.10,
                 'turn_steer': 1.2,
                 'pass_distance': 0.55,
-                'reverse_time': 1.8,
+                'reverse_time': 1.5,
                 'adjust_time': 1.0,
                 'pause_time': 0.4,
                 'maneuver_cycles': 2,
-                'straight_back_dist': 0.16,
+                'straight_back_dist': 0.40,
                 'k_center': 0.5,
             }],
             output='screen'),
