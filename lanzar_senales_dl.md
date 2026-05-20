# Lanzar Robot — Prueba 1: Señales de tránsito

Pipeline: camara + **U-Net v4 lane** (TensorRT) + **YOLO stop sign** (TensorRT) + **crosswalk DL** (TensorRT) + MasterSignals (parada 5s).

- YOLO: YOLOv8n pre-entrenado COCO, solo clase 11 (stop sign), ~3ms @ 320x320
- Crosswalk DL: TinyCrosswalkNet bbox regressor, ~0.15ms @ 128x128 bird-eye
- MasterSignals: lane following + FSM parada 5 segundos

## Requisitos
- Robot encendido, SSH: `jetson@192.168.0.187` (password: `yahboom`)
- U-Net engine: `~/lane_model/unet_v43_lane_fp16.engine`
- YOLO engine: `~/yolo_model/yolov8n_fp16.engine` (ver "Preparar YOLO" abajo)
- Crosswalk engine: `~/crosswalk_model/crosswalk_fp16.engine` (ya generado)

---

## Preparar YOLO (una sola vez)

### En WSL (o cualquier PC con Python):
```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=320
```
Esto genera `yolov8n.onnx`.

### Copiar al Jetson:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 "mkdir -p ~/yolo_model"
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no yolov8n.onnx jetson@192.168.0.187:~/yolo_model/
```

### Convertir a TensorRT en el Jetson (~2 min):
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "/usr/src/tensorrt/bin/trtexec --onnx=/home/jetson/yolo_model/yolov8n.onnx --saveEngine=/home/jetson/yolo_model/yolov8n_fp16.engine --fp16"
```

---

## Compilar y desplegar

### Deploy traffic_detection (YOLO + crosswalk DL):
```bash
# Crear directorio en Jetson
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "mkdir -p /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/{src,include}"

# Copiar fuentes
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/src/traffic_detector.cpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/src/yolo_engine.cpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/src/crosswalk_engine.cpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/src/crosswalk_detector.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/src/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/include/yolo_engine.hpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/include/crosswalk_engine.hpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/include/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/CMakeLists.txt \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/package.xml \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/

# Compilar
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select traffic_detection --cmake-args -DCMAKE_BUILD_TYPE=Release"
```

### Deploy MasterSignals (navigation_control):
```bash
# Copiar MasterSignals
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterSignals.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/

# Copiar CMakeLists.txt actualizado
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/CMakeLists.txt \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/

# Compilar
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control --cmake-args -DCMAKE_BUILD_TYPE=Release"
```

### Deploy lane_detection DL (si hay cambios):
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection_dl/src/image_subscriber_dl.cpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection_dl/src/unet_engine.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection_dl/include/unet_engine.hpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/include/

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select lane_detection --cmake-args -DCMAKE_BUILD_TYPE=Release"
```

---

## Paso 1: Matar todo lo anterior
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_with' || true; pkill -9 -f '[n]avigation_without' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[w]eb_video_server' || true; pkill -9 -f '[c]ontrol_tuning_server' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[s]ignals_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[t]raffic_detector' || true; pkill -9 -f '[c]rosswalk_detector' || true; pkill -9 -f '[s]llidar' || true; pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; pkill -9 -f '[c]amera_watchdog' || true; pkill -9 -f '[a]ckman_watchdog' || true; pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; pkill -9 -f '[r]un_direccionales' || true; pkill -9 -f '[d]ireccionales_node' || true; sleep 2; rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null; echo 'Todo limpio'"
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
Si falla, usar Level 1/2/3 de `lanzar_obstaculos_dl.md`.

## Paso 4: Lanzar pipeline Prueba 1
```bash
# U-Net v4 lane detection (processing ON desde inicio)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection image_subscriber_dl --ros-args -p engine_path:=/home/jetson/lane_model/unet_v43_lane_fp16.engine -p enable_web_view:=true -p headless:=true -p processing_enabled:=true' > /tmp/dl_lane.log 2>&1 &"

# Traffic detector (YOLO stop sign + crosswalk DL — both engines in one node)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run traffic_detection traffic_detector --ros-args -p yolo_engine_path:=/home/jetson/yolo_model/yolov8n_fp16.engine -p crosswalk_engine_path:=/home/jetson/crosswalk_model/crosswalk_fp16.engine -p processing_enabled:=true -p enable_debug:=true' > /tmp/traffic.log 2>&1 &"

# MasterSignals — calibrated defaults baked in; gate motors.
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run navigation_control master_signals --ros-args -p enabled:=false -p motors_armed:=false' > /tmp/master.log 2>&1 &"

# Direccionales (Arduino Nano + 4 LEDs) — wrapper auto-restart
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_direccionales.sh > /tmp/direccionales.log 2>&1 < /dev/null &"

# Camera watchdog (auto-restart proceso si la camara deja de publicar)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/camera_watchdog.py' > /tmp/cam_watchdog.log 2>&1 &"

# Web UI Prueba 1 (puerto 8086) — START/STOP, CW/CCW, sliders, contadores STOP/CROSS, dual MJPEG
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/signals_server.py' > /tmp/signals_server.log 2>&1 &"
```

> Web UI: **http://192.168.0.187:8086**

> **Direccionales para recompensa -5s**: `MasterSignals` publica automaticamente HAZARD (los 4 LEDs parpadean) en `/direccionales/cmd` cuando se detiene en una stop sign o cruce peatonal. El wrapper auto-detecta el puerto del Arduino (salta `myserial` y `rplidar`) y se relanza solo si el proceso muere.

## Paso 4b: Lanzar driver del chasis con auto-restart

El driver `Ackman_driver_A1` **NO arranca solo al boot** y a veces se queda mudo (MCU lockup, DDS stall, etc.). Lanzar el wrapper (auto-restart) + watchdog (detecta mudez y reinicia):
```bash
# Wrapper: relanza Ackman_driver_A1 si sale (crash o kill)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; sleep 2; setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_ackman.sh > /tmp/ackman.log 2>&1 < /dev/null &"

# Watchdog: vigila /vel_raw, mata el driver si no publica (el wrapper relanza)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/ackman_watchdog.py' > /tmp/ackman_watchdog.log 2>&1 &"
```
Verificar (debe mostrar ~10 Hz):
```bash
sleep 6 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2"
```
> **OJO**: NO usar `ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py` desde SSH (env vars de `~/.bashrc` no se cargan, mata `yahboom_joy_A1`). NO exportar `ROS_DOMAIN_ID=62` (los demas nodos del pipeline corren en domain 0). Detalles en `lanzar_obstaculos_dl.md` Paso 6b.
>
> **Auto-recovery**: `run_ackman.sh` es el padre (setsid). Cuando el driver muere o el watchdog lo mata, el wrapper lo relanza a los 2s. Si el MCU quedo fisicamente bloqueado (raro), apagar/encender el robot manualmente.

## Paso 5: Verificar nodos (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo && echo '=== TOPICS ===' && ros2 topic list 2>/dev/null | grep traffic"
```
Debe mostrar:
```
/line_detection          ← U-Net DL v4 (image_subscriber_dl)
/traffic_detector        ← YOLO stop sign + crosswalk DL (single node)
/master_control
```
Y topics `/traffic/stop_sign`, `/traffic/crosswalk`, `/traffic/event`, `/traffic/crosswalk_distance`, `/traffic/stop_distance`.

## Paso 6: Activar (START)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /line_detection processing_enabled true && ros2 param set /traffic_detector processing_enabled true && ros2 param set /master_control enabled true"
```

## Parar (STOP)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control enabled false"
```

## Ver debug de deteccion en tiempo real
```bash
# Ver si detecta señales
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 10 ros2 topic echo /traffic/event --field data"
```
Valores: 0=nada, 1=stop sign, 2=crosswalk.

## Tunear en vivo
```bash
# Bajar confianza YOLO si no detecta stop signs
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /traffic_detector yolo_conf_thresh 0.3"

# Ajustar confianza del crosswalk DL
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /traffic_detector crosswalk_conf_thresh 0.4"

# Cambiar tiempo de espera
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control wait_time 5.5"

# Cambiar direccion CW/CCW
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control clockwise false"

# Ajustar distancia de parada (reglamento: ≤30 cm)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control crosswalk_distance_target 0.28 && ros2 param set /master_control stop_distance_target 0.32"

# Ver distancia crosswalk en vivo (m, -1 si no hay deteccion)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic echo /traffic/crosswalk_distance --field data"
```

## Ver logs
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo '=== TRAFFIC ===' && tail -15 /tmp/traffic.log && echo '=== MASTER ===' && tail -15 /tmp/master.log"
```

---

## Matar todo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[t]raffic_detector' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[s]ignals_server' || true; pkill -9 -f '[c]amera_watchdog' || true; pkill -9 -f '[a]ckman_watchdog' || true; pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; pkill -9 -f '[r]un_direccionales' || true; pkill -9 -f '[d]ireccionales_node' || true; sleep 2; echo 'Pipeline P1 detenido'"
```

---

## Re-exportar modelo crosswalk (si re-entrenaste)
```bash
# Copiar ONNX desde WSL
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/crosswalk_training/models/crosswalk_detector.onnx \
  /home/jose/APEX/crosswalk_training/models/crosswalk_detector.onnx.data \
  jetson@192.168.0.187:~/crosswalk_model/

# Convertir a TensorRT en el Jetson (~30s)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "/usr/src/tensorrt/bin/trtexec --onnx=/home/jetson/crosswalk_model/crosswalk_detector.onnx --saveEngine=/home/jetson/crosswalk_model/crosswalk_fp16.engine --fp16"
```

## Re-exportar modelo lane U-Net (si re-entrenaste)
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/unet_training/models/v4/output_v43_ft/output_v43_ft/unet_v4_lane.onnx \
  jetson@192.168.0.187:/home/jetson/lane_model/unet_v43_lane.onnx
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/unet_training/models/v4/output_v43_ft/output_v43_ft/unet_v4_lane.onnx.data \
  jetson@192.168.0.187:/home/jetson/lane_model/unet_v43_lane.onnx.data

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "/usr/src/tensorrt/bin/trtexec --onnx=/home/jetson/lane_model/unet_v43_lane.onnx --saveEngine=/home/jetson/lane_model/unet_v43_lane_fp16.engine --fp16"
```

## Volver al crosswalk clásico (fallback)
Si el DL no funciona bien, lanzar el detector clásico standalone:
```bash
# Matar traffic_detector y relanzar SIN crosswalk engine
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[t]raffic_detector' || true; sleep 2"

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run traffic_detection traffic_detector --ros-args -p yolo_engine_path:=/home/jetson/yolo_model/yolov8n_fp16.engine -p processing_enabled:=true -p enable_debug:=true' > /tmp/traffic.log 2>&1 &"

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run traffic_detection crosswalk_detector --ros-args -p processing_enabled:=true -p enable_debug:=true' > /tmp/crosswalk.log 2>&1 &"
```
