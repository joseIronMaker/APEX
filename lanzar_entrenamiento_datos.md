# Recolectar Datos de Entrenamiento — Navegacion + Auto-Labeler

Pipeline de navegacion (DL + obstaculos) funcionando normal + auto_labeler corriendo en paralelo
para recolectar pares image/mask en `~/lane_data/` mientras el robot navega.

**El auto_labeler NO controla el robot** — solo observa la camara y guarda datos.
El control viene del pipeline normal (image_subscriber_dl + master_obstacles).

## Requisitos
- Robot Yahboom con Jetson encendido
- SSH: `jetson@192.168.0.187` (password: `yahboom`)
- TensorRT engine: `~/lane_model/unet_v3_lane_fp16.engine`

---

## Paso 1: Matar todo lo anterior
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[a]uto_labeler' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[s]llidar' || true; pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; pkill -9 -f '[c]amera_watchdog' || true; pkill -9 -f '[r]un_direccionales' || true; pkill -9 -f '[d]ireccionales_node' || true; sleep 2; rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null; echo 'Todo limpio'"
```

## Paso 2: Lanzar camara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_depth camera_app.launch.py' > /tmp/camera.log 2>&1 &"
```

## Paso 3: Verificar camara (~15s)
```bash
sleep 15 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 10 ros2 topic hz /ascamera_hp60c/camera_publisher/rgb0/image 2>&1 | head -3"
```
Debe mostrar `average rate: ~10-15`. Si falla, ver troubleshooting en `lanzar_obstaculos_dl.md`.

## Paso 4: Lanzar LiDAR
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && ros2 launch sllidar_ros2 sllidar_c1_launch.py' > /tmp/lidar.log 2>&1 &"
```

## Paso 5: Lanzar pipeline de navegacion + auto-labeler
```bash
# U-Net lane detection (controla el robot)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection image_subscriber_dl --ros-args -p engine_path:=/home/jetson/lane_model/unet_v3_lane_fp16.engine -p enable_web_view:=true -p headless:=true' > /tmp/dl_lane.log 2>&1 &"

# Object detection (LiDAR)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run object_detection object_detection_pcl' > /tmp/objdet.log 2>&1 &"

# Master obstacles (control de velocidad + esquivar)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run navigation_control master_obstacles --ros-args -p kp_cte:=1.7 -p kp_heading:=0.35 -p kff:=0.0 -p max_speed:=0.25 -p min_speed:=0.08 -p steer_bias:=-0.04 -p lane_change_time:=3.25 -p enabled:=false' > /tmp/master.log 2>&1 &"

# Web UI (puerto 8084)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/obstacle_avoidance_server.py' > /tmp/webui.log 2>&1 &"

# AUTO-LABELER (recolecta datos en paralelo, NO controla)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection auto_labeler --ros-args -p processing_enabled:=true -p auto_label_enabled:=true -p auto_label_dir:=/home/jetson/lane_data -p enable_web_view:=false -p headless:=true' > /tmp/auto_labeler.log 2>&1 &"

# Direccionales (Arduino Nano + 4 LEDs) — wrapper auto-restart
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_direccionales.sh > /tmp/direccionales.log 2>&1 < /dev/null &"

# Camera watchdog (auto-restart proceso si la camara deja de publicar)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/camera_watchdog.py' > /tmp/cam_watchdog.log 2>&1 &"
```

## Paso 5b: Verificar/lanzar driver del chasis

El driver `Ackman_driver_A1` **NO arranca solo al boot**. Hay que lanzarlo manualmente. Verificar primero si ya esta corriendo:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2"
```
Debe mostrar `average rate: ~10`. Si dice "does not appear to be published", lanzar:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[A]ckman'; sleep 2; nohup bash -c 'export ROBOT_TYPE=A1 RPLIDAR_TYPE=c1 CAMERA_TYPE=nuwa INIT_SERVO_S1=90 INIT_SERVO_S2=30 && source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && exec python3 -u /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/yahboomcar_bringup/lib/yahboomcar_bringup/Ackman_driver_A1' > /tmp/ackman.log 2>&1 &"
```
> **OJO**: NO usar `ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py` desde SSH (env vars de `~/.bashrc` no se cargan, mata `yahboom_joy_A1`). NO exportar `ROS_DOMAIN_ID=62` (los demas nodos del pipeline corren en domain 0). Detalles en `lanzar_obstaculos_dl.md` Paso 6b.

## Paso 6: Verificar nodos (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null"
```
Debe mostrar:
```
/line_detection          ← U-Net DL (controla el robot)
/auto_labeler            ← recolecta images/masks (no controla)
/object_detection_pcl
/master_control
/obstacle_avoidance_server
```

## Paso 7: Activar robot desde web

Abrir **`http://192.168.0.187:8084`** → **START**

O por terminal:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /line_detection processing_enabled true && ros2 param set /master_control enabled true"
```

El robot navega y el auto_labeler guarda pares image/mask en `~/lane_data/` automaticamente.

## Paso 8: Monitorear recoleccion
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "ls ~/lane_data/images/ | wc -l && echo 'images' && ls ~/lane_data/masks/ | wc -l && echo 'masks' && tail -5 /tmp/auto_labeler.log"
```

---

## Parar robot (emergencia)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control enabled false"
```

## Matar todo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[a]uto_labeler' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[c]amera_watchdog' || true; pkill -9 -f '[r]un_direccionales' || true; pkill -9 -f '[d]ireccionales_node' || true; sleep 2; echo 'Pipeline detenido'"
```

## Descargar datos al PC
```bash
sshpass -p 'yahboom' scp -r -o StrictHostKeyChecking=no \
  jetson@192.168.0.187:/home/jetson/lane_data/ \
  /home/jose/APEX/unet_training/data/
```

## Borrar datos del robot (despues de descargar)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "rm -rf ~/lane_data/images/* ~/lane_data/masks/* && echo 'Datos borrados'"
```
