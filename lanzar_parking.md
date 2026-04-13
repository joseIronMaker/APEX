# Lanzar Robot — Estacionamiento Autonomo

Pipeline completo: camara + LiDAR + lane detection + object detection + parking controller.
Un solo web UI en **puerto 8085** con ambos streams, estado de parking, distancias en vivo, START/STOP y tuning.

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Nano encendido
- SSH: `jetson@192.168.0.187` (password: `yahboom`)
- `sshpass` instalado en WSL

---

## Paso 1: Matar todo lo anterior
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[w]eb_video_server' || true; pkill -9 -f '[c]ontrol_tuning_server' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[p]arking_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[s]llidar' || true; pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; pkill -9 -f '[c]amera_watchdog' || true; sleep 2; rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null; echo 'Todo limpio'"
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
Debe mostrar `average rate: ~15-20`. Si no publica, ver troubleshooting de camara (Level 1/2/3) en `lanzar_obstaculos_dl.md`.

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

## Paso 6: Lanzar pipeline de parking
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch navigation_control navigation_parking_launch.py' > /tmp/navigation_parking.log 2>&1 &"
```
Esto lanza: lane_detection + object_detection_pcl + master_parking + parking_server (8085) + camera_watchdog.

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
Verificar (debe mostrar ~10 Hz):
```bash
sleep 6 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2"
```
> **OJO**: NO usar `ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py` desde SSH (env vars de `~/.bashrc` no se cargan, mata `yahboom_joy_A1`). NO exportar `ROS_DOMAIN_ID=62` (los demas nodos del pipeline corren en domain 0). Detalles en `lanzar_obstaculos_dl.md` Paso 6b.
>
> **Auto-recovery**: `run_ackman.sh` es el padre (setsid). Cuando el driver muere o el watchdog lo mata, el wrapper lo relanza a los 2s. Si el MCU quedo fisicamente bloqueado (raro), apagar/encender el robot manualmente.

## Paso 7: Verificar nodos (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo && echo '=== OBSTACLE_SUMMARY ===' && timeout 5 ros2 topic hz /obstacle_summary 2>&1 | head -3"
```
Debe mostrar estos nodos:
```
/line_detection
/object_detection_pcl
/master_parking
/parking_server
```

## Paso 8: Activar desde web

Abrir **`http://192.168.0.187:8085`** → **START**

La pagina muestra:
- **Estado de parking**: SCANNING / PARKING / PARKED
- Distancias FRONT / LEFT / RIGHT en vivo
- Stream de lane detection (izquierda)
- Stream de LiDAR detection (derecha)
- Sliders: min_gap, target_front_dist, approach_speed, k_approach, k_center, scan_dist_max, max_speed, max_park_time

O activar por terminal:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /line_detection processing_enabled true && ros2 param set /master_parking enabled true"
```

---

## Parar robot (emergencia)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_parking enabled false"
```

## Matar todo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_parking' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[p]arking_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_parking' || true; pkill -9 -f '[c]amera_watchdog' || true; sleep 2; echo 'Pipeline detenido'"
```

---

## Compilar y desplegar cambios

### Deploy completo (parking)
```bash
# 1. Copiar archivos nuevos de parking
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterParking.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/parking_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/camera_watchdog.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_parking_launch.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/CMakeLists.txt \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/

# 2. Compilar en Jetson
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control"
```

### Deploy rapido (solo scripts, sin recompilar)
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/parking_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/
```
> Los scripts Python se pueden copiar directo al install/ sin recompilar.

### Deploy solo C++ (MasterParking)
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterParking.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control"
```

---

## Tuning tips

### El robot no detecta el gap
- Subir **scan_dist_max** (objetos estan mas lejos de lo esperado)
- Bajar **min_gap** (el gap real es menor)
- Verificar que el LiDAR ve los objetos en el stream de LiDAR

### El robot gira muy agresivo / muy suave
- **k_approach** controla la agresividad del giro hacia el gap
  - Muy agresivo? Bajar k_approach (ej: 0.3)
  - No gira suficiente? Subir k_approach (ej: 1.0)

### El robot no se centra bien
- **k_center** controla el centrado izq/der dentro del espacio
  - Subir si no corrige lo suficiente

### El robot no se detiene a la distancia correcta de la caja
- Ajustar **target_front_dist** (ej: 0.14 = 14cm)
- El LiDAR minimo detecta a ~10cm, asi que no bajar de 0.10

### Ver logs
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "tail -30 /tmp/navigation_parking.log"
```
