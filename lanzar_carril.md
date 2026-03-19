# Lanzar Seguimiento de Carril

## Problema que resuelve
El procedimiento anterior fallaba porque:
1. Solo verificaba que el topic existiera (`topic list`) pero no que fluyeran datos (`topic hz`)
2. No reintentaba automáticamente cuando la cámara o la navegación no arrancaban bien
3. No verificaba `control_ref` antes de habilitar el controlador

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Nano
- SSH: `jetson@192.168.1.168` (password: `yahboom`)
- `sshpass` instalado en WSL

---

## Procedimiento

### Paso 1: Matar todos los procesos anteriores
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f navigation_without; pkill -9 -f image_subscriber; pkill -9 -f web_video_server; pkill -9 -f control_tuning_server; pkill -9 -f image_compressor; pkill -9 -f '/master '; pkill -9 -f ascamera_node; pkill -9 -f camera_app; sleep 2; echo 'Procesos eliminados'"
```
> `pkill` devuelve código 1 si no encuentra procesos — es normal.
> NO usar `killall python3` — mata el driver del chasis.

### Paso 2: Reset USB + recargar driver de cámara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "echo 'yahboom' | sudo -S rmmod uvcvideo 2>/dev/null; sleep 1; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'Driver recargado'"
```
> NO hacer `modprobe uvcvideo` — el SDK ascamera usa su propio libuvc.

### Paso 3: Lanzar cámara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_depth camera_app.launch.py' > /tmp/camera.log 2>&1 &"
```

### Paso 4: Verificar que la cámara fluya datos
```bash
sleep 10
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic hz /ascamera_hp60c/camera_publisher/rgb0/image 2>&1 | head -3"
```
Debe mostrar `average rate: ~25`.

**Si NO muestra rate** → reiniciar cámara:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f ascamera_node; pkill -9 -f camera_app; sleep 2"
```
Repetir desde Paso 3. Si falla 3 veces, desconectar/reconectar USB de la cámara físicamente y empezar desde Paso 1.

### Paso 5: Lanzar navegación
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch navigation_control navigation_without_obstacles_launch.py' > /tmp/navigation.log 2>&1 &"
```

### Paso 6: Verificar que control_ref fluya
```bash
sleep 8
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo '=== CONTROL_REF ===' && timeout 5 ros2 topic hz /lane_detection/control_ref 2>&1 | head -3"
```
Debe mostrar nodos (`/line_detection`, `/master_control`) y `average rate: ~25` en control_ref.

**Si control_ref NO tiene rate** → reiniciar navegación:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f navigation_without; pkill -9 -f image_subscriber; pkill -9 -f web_video_server; pkill -9 -f control_tuning_server; pkill -9 -f image_compressor; pkill -9 -f '/master '; sleep 2"
```
Verificar primero que la cámara siga viva (Paso 4). Si sí, repetir Paso 5. Si no, volver a Paso 1.

### Paso 7: Activar controlador y confirmar
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control enabled true && sleep 1 && timeout 3 ros2 topic hz /cmd_vel 2>&1 | head -2"
```
Debe mostrar `average rate: ~25` en cmd_vel. Robot listo.

O activar desde `http://192.168.1.168:8082` → **START**.

---

## Interfaces Web
- **Debug de detección**: `http://192.168.1.168:8081`
- **Tuning del controlador**: `http://192.168.1.168:8082`

## Troubleshooting

### El robot no se mueve con enabled=true
Verificar `vel_raw`:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && ros2 topic echo /vel_raw --once"
```
Si `x=0.0`: driver del chasis trabado. Reiniciar:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f '[A]ckman_driver' || true; pkill -9 -f '[j]oy_ctrl' || true; pkill -9 -f '[j]oy_node' || true; sleep 3; nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py' > /tmp/driver.log 2>&1 &"
```

## Compilar y desplegar cambios
```bash
# lane_detection
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/image_subscriber.cpp \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/scripts/web_video_server.py \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/scripts/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select lane_detection"

# navigation_control
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/Master.cpp \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/control_tuning_server.py \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control"
```
