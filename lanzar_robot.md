# Lanzar Robot — Seguimiento de Carril

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Nano encendido
- SSH: `jetson@192.168.0.187` (password: `yahboom`)
- `sshpass` instalado en WSL

---

## Procedimiento (copiar y pegar en orden)

### Paso 1: Matar procesos anteriores
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_without' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[w]eb_video_server' || true; pkill -9 -f '[c]ontrol_tuning_server' || true; pkill -9 -f '[i]mage_compressor' || true; pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; sleep 2; echo 'Procesos eliminados'"
```
> **IMPORTANTE**: Usar `[x]` bracket trick en cada patron de `pkill -f` para evitar que mate la propia sesion SSH.
> NO usar `killall python3` — mata el driver del chasis.

### Paso 2: Reset USB + descargar driver de camara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S rmmod uvcvideo 2>/dev/null; sleep 1; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'Driver recargado'"
```
> NO hacer `modprobe uvcvideo` — el SDK ascamera usa su propio libuvc. Si uvcvideo esta cargado, bloquea el acceso.

### Paso 3: Lanzar camara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_depth camera_app.launch.py' > /tmp/camera.log 2>&1 &"
```
> Se deben sourcear 3 workspaces: ros humble + software/library_ws (ascamera) + yahboomcar_ws.

### Paso 4: Verificar camara (~10s)
```bash
sleep 10 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic hz /ascamera_hp60c/camera_publisher/rgb0/image 2>&1 | head -3"
```
Debe mostrar `average rate: ~20`. Si NO muestra rate:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; sleep 2"
```
Repetir desde Paso 2. Si falla 3 veces: desconectar/reconectar USB fisicamente y empezar desde Paso 1.

### Paso 5: Lanzar navegacion (deteccion + controlador + web servers)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch navigation_control navigation_without_obstacles_launch.py' > /tmp/navigation.log 2>&1 &"
```

### Paso 6: Verificar nodos y control_ref (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo '=== CONTROL_REF ===' && timeout 5 ros2 topic hz /lane_detection/control_ref 2>&1 | head -3"
```
Debe mostrar estos nodos y `average rate: ~20` en control_ref:
```
/ascamera_hp60c/camera_publisher
/control_tuning_server
/driver_node
/image_compressor
/joy_ctrl
/joy_node
/line_detection
/master_control
/web_video_server
```
Si control_ref NO tiene rate:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_without' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[w]eb_video_server' || true; pkill -9 -f '[c]ontrol_tuning_server' || true; pkill -9 -f '[i]mage_compressor' || true; sleep 2"
```
Verificar que la camara siga viva (Paso 4). Si si, repetir Paso 5. Si no, volver a Paso 1.

### Paso 7: Activar controlador
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control enabled true"
```
Verificar cmd_vel:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic hz /cmd_vel 2>&1 | head -3"
```
Debe mostrar `average rate: ~20`. Robot listo.

O activar desde web: `http://192.168.0.187:8082` → **START**

---

## Interfaces Web
- **Debug de deteccion**: `http://192.168.0.187:8081`
- **Tuning del controlador**: `http://192.168.0.187:8082`

## Troubleshooting

### La camara se colgo / no envia imagen
SIEMPRE relanzar tambien la navegacion — `line_detection` pierde la suscripcion cuando la camara se reinicia.
1. Matar todo (Paso 1)
2. Reset USB (Paso 2)
3. Relanzar desde Paso 3

### El robot no se mueve con enabled=true
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 topic echo /vel_raw --once"
```
Si `x=0.0`: driver del chasis trabado. Reiniciar:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[A]ckman_driver' || true; pkill -9 -f '[j]oy_ctrl' || true; pkill -9 -f '[j]oy_node' || true; sleep 3; nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py' > /tmp/driver.log 2>&1 &"
```

## Lanzar deteccion de objetos (LiDAR)

### Lanzar LiDAR driver (Slamtec C1)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && ros2 launch sllidar_ros2 sllidar_c1_launch.py' > /tmp/lidar.log 2>&1 &"
```

### Verificar LiDAR (~5s)
```bash
sleep 5 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic hz /scan 2>&1 | head -3"
```
Debe mostrar `average rate: ~7-10`.

### Lanzar object detection + web server
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch object_detection object_detection_launch.py' > /tmp/object_detection.log 2>&1 &"
```

### Verificar nodos object detection (~5s)
```bash
sleep 5 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null | grep -E 'object_detection|sllidar' && echo '=== DEBUG IMAGE ===' && timeout 5 ros2 topic hz /object_detection/debug_image 2>&1 | head -3"
```
Debe mostrar `/object_detection_pcl` y `/object_detection_web_server`.

### Matar deteccion de objetos
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[o]bject_detection_pcl' || true; pkill -9 -f '[o]bject_detection_web' || true; pkill -9 -f '[s]llidar' || true; sleep 2; echo 'Object detection detenido'"
```

---

## Lanzar navegacion CON obstaculos (completo)

> Requiere: Camara (Paso 3) + LiDAR (seccion anterior) corriendo.

### Paso A: Matar navegacion anterior (si estaba corriendo)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[n]avigation_with' || true; pkill -9 -f '[n]avigation_without' || true; pkill -9 -f '[i]mage_subscriber' || true; pkill -9 -f '[w]eb_video_server' || true; pkill -9 -f '[c]ontrol_tuning_server' || true; pkill -9 -f '[o]bstacle_avoidance_server' || true; pkill -9 -f '[o]bject_detection_pcl' || true; pkill -9 -f '[m]aster_' || true; sleep 2; echo 'Navegacion detenida'"
```

### Paso B: Lanzar pipeline completo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch navigation_control navigation_with_obstacles_launch.py' > /tmp/navigation_obstacles.log 2>&1 &"
```

### Paso C: Verificar (~8s)
```bash
sleep 8 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo '=== OBSTACLE_SUMMARY ===' && timeout 5 ros2 topic hz /obstacle_summary 2>&1 | head -3"
```

### Paso D: Activar desde web
Abrir `http://192.168.0.187:8084` → **START**

---

## Interfaces Web
- **Debug de deteccion de linea + tuning**: `http://192.168.0.187:8081`
- **Tuning del controlador (sin obstaculos)**: `http://192.168.0.187:8082`
- **Deteccion de objetos (LiDAR) + tuning**: `http://192.168.0.187:8083`
- **Obstacle Avoidance (unificado)**: `http://192.168.0.187:8084` — START/STOP + ambos streams + params de esquivar

> Con `navigation_with_obstacles_launch.py` solo se lanza el **8084** (unificado). Para tunear lane/object detection por separado, usar sus launch individuales.

---

## Compilar y desplegar cambios
```bash
# lane_detection
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/image_subscriber.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/scripts/web_video_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/scripts/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select lane_detection"

# navigation_control (src + scripts + launch + CMakeLists)
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/Master.cpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/MasterObstacles.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/control_tuning_server.py \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/obstacle_avoidance_server.py \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/camera_watchdog.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_with_obstacles_launch.py \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/navigation_without_obstacles_launch.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/launch/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/CMakeLists.txt \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control"

# object_detection (primer deploy: copiar paquete completo)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "mkdir -p /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/{src,scripts,launch}"
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/CMakeLists.txt \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/package.xml \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/src/object_detection_pcl.cpp \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/src/object_detection.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/scripts/web_video_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/scripts/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/launch/object_detection_launch.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/launch/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select object_detection"
```
