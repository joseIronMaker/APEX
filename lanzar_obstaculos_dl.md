# Lanzar Robot — Navegacion con Deep Learning + Esquivar Obstaculos

Pipeline completo: camara + LiDAR + **U-Net lane detection (TensorRT)** + object detection + obstacle avoidance.
Un solo web UI en **puerto 8084** con ambos streams, distancias en vivo, START/STOP y tuning de obstaculos.

**Diferencia vs clasico**: usa `image_subscriber_dl` (U-Net v4 ~1.5ms GPU) en vez de `image_subscriber` (scanline gradient CPU).
Mismos topics, mismos parametros, mismo Master.cpp — solo cambia la deteccion de lineas.

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Orin Nano Super encendido
- SSH: `jetson@192.168.0.187` (password: `yahboom`)
- `sshpass` instalado en WSL
- TensorRT engine: `~/lane_model/unet_v43_lane_fp16.engine` (U-Net v43 fine-tuned, ya generado)

---

## Paso 1: Matar todo lo anterior
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_with' || true; pkill -9 -f '[n]avigation_without' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[w]eb_video_server' || true; pkill -9 -f '[c]ontrol_tuning_server' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[s]llidar' || true; pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; pkill -9 -f '[c]amera_watchdog' || true; pkill -9 -f '[r]un_direccionales' || true; pkill -9 -f '[d]ireccionales_node' || true; sleep 2; rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null; echo 'Todo limpio'"
```
> **IMPORTANTE**: Usar `[x]` bracket trick. NO usar `killall python3` — mata el driver del chasis.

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
Debe mostrar `average rate: ~10-15`. Si no publica, escalar:

**Level 1** — Matar camara y reset dispositivo:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; sleep 2; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'Reset OK'"
```
Repetir Paso 2.

**Level 2** — Reset del hub USB completo (cuando Level 1 falla):
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; sleep 1; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 2; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3/authorized'; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3/authorized'; sleep 5; lsusb | grep NOVATEK && echo 'Camara detectada'"
```
> **OJO**: Level 2 resetea el hub USB completo, lo que mata tambien el LiDAR y el driver del chasis. Despues de repetir Paso 2, hay que relanzar LiDAR (Paso 4) y el driver del chasis (ver Paso 6b mas abajo).

Repetir Paso 2, luego Paso 4, luego relanzar driver.

**Level 3** — Reboot del Jetson (cuando Level 2 falla):
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S reboot"
```
Esperar ~60s y empezar desde Paso 2.

## Paso 4: Lanzar LiDAR
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && ros2 launch sllidar_ros2 sllidar_c1_launch.py' > /tmp/lidar.log 2>&1 &"
```

## Paso 5: Verificar LiDAR (~5s)
```bash
sleep 5 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic hz /scan 2>&1 | head -3"
```
Debe mostrar `average rate: ~7-10`.

## Paso 6: Lanzar pipeline DL completo
```bash
# U-Net lane detection (C++ TensorRT)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection image_subscriber_dl --ros-args -p engine_path:=/home/jetson/lane_model/unet_v43_lane_fp16.engine -p enable_web_view:=true -p headless:=true' > /tmp/dl_lane.log 2>&1 &"

# Object detection (LiDAR)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run object_detection object_detection_pcl' > /tmp/objdet.log 2>&1 &"

# Master obstacles
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run navigation_control master_obstacles --ros-args -p enabled:=false' > /tmp/master.log 2>&1 &"

# Web UI (puerto 8084)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/obstacle_avoidance_server.py' > /tmp/webui.log 2>&1 &"

# Direccionales (Arduino Nano + 4 LEDs) — wrapper auto-restart
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_direccionales.sh > /tmp/direccionales.log 2>&1 < /dev/null &"

# Camera watchdog (auto-restart proceso si la camara deja de publicar)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/camera_watchdog.py' > /tmp/cam_watchdog.log 2>&1 &"
```

> **NOTA direccionales**: Auto-detecta el puerto (salta `/dev/myserial` y `/dev/rplidar`) y se relanza solo si el proceso muere. El Arduino esta en `1-2.4`, sub-arbol USB independiente del `1-2.3` (camara/lidar/chassis), asi que sobrevive a resets del watchdog. `MasterObstacles` publica automaticamente `/direccionales/cmd` (1=L al rebasar, 2=R al regresar).

## Paso 6b: Lanzar driver del chasis con auto-restart

El driver `Ackman_driver_A1` **NO arranca solo al boot** y a veces se queda mudo (MCU lockup, DDS stall, etc.). Lanzar el wrapper (auto-restart) + watchdog (detecta mudez y reinicia):

```bash
# Wrapper: relanza Ackman_driver_A1 si sale (crash o kill)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; sleep 2; setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_ackman.sh > /tmp/ackman.log 2>&1 < /dev/null &"

# Watchdog: vigila /vel_raw, mata el driver si no publica (el wrapper relanza)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/ackman_watchdog.py' > /tmp/ackman_watchdog.log 2>&1 &"
```

> **OJO**: NO usar `ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py` desde SSH — `~/.bashrc` no se carga en SSH non-interactive y faltan los env vars `INIT_SERVO_S1`/`INIT_SERVO_S2`, lo que mata `yahboom_joy_A1`. Tampoco exportar `ROS_DOMAIN_ID=62` (los demas nodos del pipeline corren en domain 0 sin `~/.bashrc`, asi quedaria aislado).

> **NOTA**: `joy_node` y `yahboom_joy_A1` solo sirven para teleop con joystick fisico — no son necesarios para pipelines autonomos.

> **Auto-recovery**: `run_ackman.sh` (setsid) es el padre. Cuando el driver muere o el watchdog lo mata, el wrapper lo relanza a los 2s. El watchdog tiene grace 15s al arrancar y cooldown 12s despues de cada kill. Si el MCU queda fisicamente bloqueado (raro), apagar/encender el robot manualmente.

Verificar que publica (debe mostrar ~10 Hz):
```bash
sleep 6 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2 && echo && timeout 3 ros2 topic echo /voltage --once 2>&1"
```
`/voltage` debe mostrar ~11.5 V (LiPo 3S full ~12.6, low ~9.0).

## Paso 7: Verificar nodos (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo && echo '=== CONTROL_REF ===' && timeout 3 ros2 topic echo /lane_detection/control_ref --once 2>&1"
```
Debe mostrar estos nodos:
```
/line_detection          ← U-Net DL v4 (image_subscriber_dl) + watchdog + inertial fallback
/object_detection_pcl
/master_control
/obstacle_avoidance_server
```
Y `control_ref` debe mostrar valores (CTE, heading, curvature).

> **NOTA**: `processing_enabled=false` por defecto. Se activa al dar **START** desde el web UI.

### Verificar driver del chasis
Ya esta cubierto en **Paso 6b**. Si el robot no se mueve despues de START, repetir Paso 6b para verificar/relanzar el driver.

## Paso 8: Activar desde web

Abrir **`http://192.168.0.187:8084`**. Hay **dos controles separados** y se deben activar en orden:

1. **Slider `LANE OFF` → `LANE ON`** — activa `processing_enabled=true` en `line_detection` (la U-Net empieza a procesar y publicar `control_ref`).
2. **Boton `START`** — activa `enabled=true` en `master_control` (el robot empieza a moverse).

> **OJO**: si aprietas START sin haber activado el slider LANE ON, el master no recibe `control_ref` y el robot no se mueve. Siempre activar el slider primero.

La pagina muestra:
- Distancias FRONT / LEFT / RIGHT en vivo (rojo < 0.4m, naranja < 0.8m, verde > 0.8m)
- Stream de lane detection DL (izquierda): vista camara + lineas verdes/rojas + vector navegacion
- Stream de LiDAR detection (derecha)
- Sliders: slow_dist, stop_dist, clear_dist, pass_offset, max_speed

O activar por terminal (ambos pasos):
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /line_detection processing_enabled true && ros2 param set /master_control enabled true"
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
  "pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[c]amera_watchdog' || true; pkill -9 -f '[r]un_direccionales' || true; pkill -9 -f '[d]ireccionales_node' || true; sleep 2; echo 'Pipeline detenido'"
```

---

## Troubleshooting

### La camara se colgo
SIEMPRE relanzar tambien lane detection DL — `line_detection` pierde la suscripcion.
1. Matar todo (Paso 1)
2. Escalar: Level 1 → Level 2 → Level 3 (ver Paso 3)
3. Relanzar desde Paso 2

### El robot no se mueve con START
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2"
```
Si `does not appear to be published`: driver no esta corriendo o esta trabado → relanzar con el comando del **Paso 6b**.

**Antes de asumir que el chasis esta muerto**, verificar que el MCU responde a nivel serial:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[A]ckman'; sleep 2; python3 -c \"import serial,time; s=serial.Serial('/dev/myserial',115200,timeout=2); time.sleep(0.5); d=s.read(200); print('bytes:',len(d),'hex:',d.hex()[:80]); s.close()\""
```
Si recibe ~100-200 bytes con header `fffb...` → MCU vivo, problema en el driver (relanzar con Paso 6b). Si recibe 0 bytes → power-cycle el switch del robot.

### No hay control_ref despues de START
Verificar que la camara publica (Paso 3). Verificar log del DL:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "tail -20 /tmp/dl_lane.log"
```
Si dice "Failed to load U-Net engine", verificar que existe `~/lane_model/unet_v43_lane_fp16.engine`.

### Ver logs
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo '=== DL LANE ===' && tail -10 /tmp/dl_lane.log && echo '=== MASTER ===' && tail -10 /tmp/master.log"
```

### Volver al detector clasico (fallback)
Si la U-Net no funciona bien, volver al clasico sin recompilar:
```bash
# Matar DL node
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[i]mage_subscriber_dl' || true; sleep 2"

# Lanzar clasico
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 run lane_detection image_subscriber --ros-args -p enable_web_view:=true -p headless:=true' > /tmp/lane_clasico.log 2>&1 &"
```
Mismo node name (`line_detection`), Master no nota la diferencia.

---

## Compilar y desplegar cambios DL

### Deploy lane_detection_dl (C++ + engine)
```bash
# Copiar fuentes
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection_dl/src/image_subscriber_dl.cpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection_dl/src/unet_engine.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection_dl/include/unet_engine.hpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/include/

# Compilar
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select lane_detection --cmake-args -DCMAKE_BUILD_TYPE=Release"
```

### Re-exportar modelo (si re-entrenaste)
```bash
# Copiar ONNX desde PC de entrenamiento
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/unet_training/models/v4/output_v43_ft/output_v43_ft/unet_v4_lane.onnx \
  jetson@192.168.0.187:/home/jetson/lane_model/unet_v43_lane.onnx
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/unet_training/models/v4/output_v43_ft/output_v43_ft/unet_v4_lane.onnx.data \
  jetson@192.168.0.187:/home/jetson/lane_model/unet_v43_lane.onnx.data

# Convertir a TensorRT en el Jetson (~2 min)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "/usr/src/tensorrt/bin/trtexec --onnx=/home/jetson/lane_model/unet_v43_lane.onnx --saveEngine=/home/jetson/lane_model/unet_v43_lane_fp16.engine --fp16"
```
