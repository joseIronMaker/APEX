# Lanzar Robot — Navegacion con Esquivar Obstaculos

Pipeline completo: camara + LiDAR + lane detection + object detection + obstacle avoidance.
Un solo web UI en **puerto 8084** con ambos streams, distancias en vivo, START/STOP y tuning de obstaculos.

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Nano encendido
- SSH: `jetson@192.168.0.187` (password: `yahboom`)
- `sshpass` instalado en WSL

---

## Paso 1: Matar todo lo anterior
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_with' || true; pkill -9 -f '[n]avigation_without' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[w]eb_video_server' || true; pkill -9 -f '[c]ontrol_tuning_server' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[s]llidar' || true; pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; sleep 2; echo 'Todo limpio'"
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
Debe mostrar `average rate: ~15-20`. Si no publica, escalar:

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
> **OJO**: Level 2 resetea el hub USB completo, lo que mata tambien el LiDAR y el driver del chasis. Despues de repetir Paso 2, hay que relanzar LiDAR (Paso 4) y el driver del chasis:
> ```bash
> sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
>   "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py' > /tmp/driver.log 2>&1 &"
> ```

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

## Paso 6: Lanzar pipeline completo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch navigation_control navigation_with_obstacles_launch.py' > /tmp/navigation_obstacles.log 2>&1 &"
```
Esto lanza: lane_detection + object_detection_pcl + master_obstacles + obstacle_avoidance_server (8084) + camera_watchdog.

## Paso 7: Verificar nodos (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo && echo '=== OBSTACLE_SUMMARY ===' && timeout 5 ros2 topic hz /obstacle_summary 2>&1 | head -3"
```
Debe mostrar estos nodos:
```
/line_detection
/object_detection_pcl
/master_control
/obstacle_avoidance_server
```
Y rate ~7-10 en obstacle_summary.

> **NOTA**: `control_ref` NO publica todavia — lane detection tiene `processing_enabled=false` por defecto. Se activa automaticamente al dar **START** desde el web UI.

## Paso 8: Activar desde web

Abrir **`http://192.168.0.187:8084`** → **START**

START hace dos cosas:
1. Activa `processing_enabled=true` en lane_detection (empieza a procesar y publicar `control_ref`)
2. Activa `enabled=true` en master_control (el robot empieza a moverse)

La pagina muestra:
- Distancias FRONT / LEFT / RIGHT en vivo (rojo < 0.4m, naranja < 0.8m, verde > 0.8m)
- Stream de lane detection (izquierda)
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
  "pkill -9 -f '[n]avigation_with' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[o]bject_detection' || true; pkill -9 -f '[m]aster_' || true; pkill -9 -f '[c]amera_watchdog' || true; sleep 2; echo 'Pipeline detenido'"
```

---

## Troubleshooting

### La camara se colgo
SIEMPRE relanzar tambien la navegacion — `line_detection` pierde la suscripcion.
1. Matar todo (Paso 1)
2. Escalar: Level 1 → Level 2 → Level 3 (ver Paso 3)
3. Relanzar desde Paso 2

### El robot no se mueve con START
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 topic echo /vel_raw --once"
```
Si `x=0.0`: driver del chasis trabado. Reiniciar:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[A]ckman_driver' || true; pkill -9 -f '[j]oy_ctrl' || true; pkill -9 -f '[j]oy_node' || true; sleep 3; nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py' > /tmp/driver.log 2>&1 &"
```

### No hay obstacle_summary
Verificar que el LiDAR esta corriendo (Paso 5). Si no hay /scan, relanzar LiDAR (Paso 4).

### No hay control_ref despues de START
Verificar que la camara publica (Paso 3). Si la camara esta OK pero no hay control_ref, lane detection se colgo — matar todo y relanzar.

### Ver logs
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "tail -30 /tmp/navigation_obstacles.log"
```

---

## Compilar y desplegar cambios

### Deploy completo (3 paquetes)
```bash
# 1. object_detection
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/src/object_detection_pcl.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/scripts/web_video_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/scripts/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select object_detection"

# 2. lane_detection
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/image_subscriber.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select lane_detection"

# 3. navigation_control (MasterObstacles + obstacle_avoidance_server + launch)
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterObstacles.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/obstacle_avoidance_server.py \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/camera_watchdog.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_with_obstacles_launch.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/CMakeLists.txt \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control"
```

### Deploy rapido (solo scripts, sin recompilar)
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/obstacle_avoidance_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/
```
> Los scripts Python se pueden copiar directo al install/ sin recompilar.
