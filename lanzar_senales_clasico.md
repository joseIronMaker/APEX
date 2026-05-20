# Lanzar Robot — Prueba 1: Señales (LANE CLASICO)

Variante de `lanzar_senales_dl.md` usando el detector clásico (`image_subscriber`,
scanline gradient + edge pairing) en vez del U-Net DL. Drop-in: mismos topics,
mismo node name (`line_detection`), `MasterSignals` y `traffic_detector` sin cambios.

**Cuándo usar esta variante**: líneas de pista ≥ 4 cm de grosor (sweet spot del
filtro de ancho `min_w=3, max_w=25` en bird-eye). Ahorra GPU y evita el riesgo
de drift de iluminación del modelo DL.

Pipeline: cámara + **lane clásico (CPU)** + **YOLO stop sign** (TensorRT) + **crosswalk DL** (TensorRT) + MasterSignals (parada 5s).

## Requisitos
- Robot encendido, SSH: `jetson@192.168.0.187` (password: `yahboom`)
- YOLO engine: `~/yolo_model/yolov8n_fp16.engine`
- Crosswalk engine: `~/crosswalk_model/crosswalk_fp16.engine`
- (No requiere `unet_v41_lane_fp16.engine`)

---

## Compilar y desplegar (si hay cambios)

### Deploy lane_detection clásico:
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/image_subscriber.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select lane_detection --cmake-args -DCMAKE_BUILD_TYPE=Release"
```

(Para `traffic_detection` y `navigation_control` ver `lanzar_senales_dl.md`.)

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

## Paso 4: Lanzar pipeline (lane CLASICO + traffic + master)
```bash
# Lane detection CLASICO (scanline gradient, CPU)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection image_subscriber --ros-args -p enable_web_view:=true -p headless:=true -p processing_enabled:=true' > /tmp/lane_clasico.log 2>&1 &"

# Traffic detector (YOLO stop sign + crosswalk DL — sin cambios)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run traffic_detection traffic_detector --ros-args -p yolo_engine_path:=/home/jetson/yolo_model/yolov8n_fp16.engine -p crosswalk_engine_path:=/home/jetson/crosswalk_model/crosswalk_fp16.engine -p processing_enabled:=true -p enable_debug:=true' > /tmp/traffic.log 2>&1 &"

# MasterSignals — sin cambios (recovery_side default=0 cuando lane clasico no lo publica)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run navigation_control master_signals --ros-args -p enabled:=false -p motors_armed:=false' > /tmp/master.log 2>&1 &"

# Direccionales (Arduino Nano + 4 LEDs)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_direccionales.sh > /tmp/direccionales.log 2>&1 < /dev/null &"

# Camera watchdog
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/camera_watchdog.py' > /tmp/cam_watchdog.log 2>&1 &"

# Web UI Prueba 1 (puerto 8086)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/signals_server.py' > /tmp/signals_server.log 2>&1 &"
```

> Web UI: **http://192.168.0.187:8086**

## Paso 4b: Lanzar driver del chasis con auto-restart
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; sleep 2; setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_ackman.sh > /tmp/ackman.log 2>&1 < /dev/null &"

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/ackman_watchdog.py' > /tmp/ackman_watchdog.log 2>&1 &"
```
Verificar (debe mostrar ~10 Hz):
```bash
sleep 6 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2"
```

## Paso 5: Verificar nodos (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo && echo '=== TOPICS ===' && ros2 topic list 2>/dev/null | grep -E 'lane_detection|traffic'"
```
Debe mostrar:
```
/line_detection          ← lane CLASICO (image_subscriber)
/traffic_detector
/master_control
```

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

---

## Tunear lane clásico en vivo

Parámetros más útiles cuando las líneas físicas cambian:
```bash
# Ancho real del carril en bird-eye (px) — recalibra si cambia el laminado
ros2 param set /line_detection lane_width_px 235

# Filtro de blanco — bajar si líneas amarillean / fondo claro reflectante
ros2 param set /line_detection sat_max_white 60

# CLAHE — subir clip si líneas se pierden en sombra
ros2 param set /line_detection clahe_clip 4.0

# Perspectiva (bird-eye) — si reposicionaste cámara
ros2 param set /line_detection persp_top_y_pct 80
ros2 param set /line_detection persp_top_left_pct 16
ros2 param set /line_detection persp_top_right_pct 84

# Recovery más / menos agresivo
ros2 param set /line_detection recovery_blend_frames 10
ros2 param set /line_detection max_inertial_frames 90
```

> **Nota sobre ancho de línea**: el filtro `min_w=3, max_w=25` está hardcoded en
> `Threshold()` del `image_subscriber.cpp`. Si tus líneas pasan de 4.5 cm a más
> grosor / quieres ser más estricto, edita esos valores y recompila.

## Ver logs
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo '=== LANE CLASICO ===' && tail -15 /tmp/lane_clasico.log && echo '=== TRAFFIC ===' && tail -15 /tmp/traffic.log && echo '=== MASTER ===' && tail -15 /tmp/master.log"
```

## Matar todo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[t]raffic_detector' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[s]ignals_server' || true; pkill -9 -f '[c]amera_watchdog' || true; pkill -9 -f '[a]ckman_watchdog' || true; pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; pkill -9 -f '[r]un_direccionales' || true; pkill -9 -f '[d]ireccionales_node' || true; sleep 2; echo 'Pipeline P1 (clasico) detenido'"
```

---

## Volver al DL (rollback)
Si el clásico no funciona bien, volver al DL es trivial — solo mata el nodo y relanza el del DL:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[i]mage_subscriber' || true; sleep 2"

# Relanzar DL (mismo comando que en lanzar_senales_dl.md Paso 4)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection image_subscriber_dl --ros-args -p engine_path:=/home/jetson/lane_model/unet_v43_lane_fp16.engine -p enable_web_view:=true -p headless:=true -p processing_enabled:=true' > /tmp/dl_lane.log 2>&1 &"
```
Todo lo demás (`traffic_detector`, `master_signals`) sigue corriendo, no hay que reiniciarlos.

## Diferencias clave clásico vs DL

| Aspecto | Clásico (`image_subscriber`) | DL (`image_subscriber_dl`) |
|---|---|---|
| Inferencia | CPU, scanline gradient ~5-10 ms | GPU, U-Net ~1.5 ms |
| Engine | (ninguno) | `unet_v41_lane_fp16.engine` |
| Sensible a luz | Sí (CLAHE + auto-threshold ayudan) | Menos (entrenado con augmentación) |
| Sensible a grosor línea | Sí (`min_w=3, max_w=25` px) | Menos |
| `recovery_side` (ghost-lane) | ❌ no publica | ✅ publica |
| Overhead GPU | 0% | ~5-8% Jetson |
