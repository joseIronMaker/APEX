# Lanzar Deteccion de Linea y Seguimiento de Carril

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Nano
- SSH: `jetson@192.168.1.168` (password: `yahboom`)
- `sshpass` instalado en WSL

---

## Procedimiento Rapido (copiar y pegar en orden)

### Paso 1: Matar procesos anteriores
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f navigation_without; pkill -9 -f image_subscriber; pkill -9 -f web_video_server; pkill -9 -f control_tuning_server; pkill -9 -f image_compressor; pkill -9 -f '/master '; pkill -9 -f ascamera_node; pkill -9 -f camera_app; sleep 2; echo 'Procesos eliminados'"
```
> NO usar `killall python3` — mata el driver del chasis.

### Paso 2: Reset USB + descargar driver de camara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "echo 'yahboom' | sudo -S rmmod uvcvideo 2>/dev/null; sleep 1; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'Driver recargado'"
```
> NO hacer `modprobe uvcvideo` — el SDK ascamera usa su propio libuvc. Si uvcvideo esta cargado, bloquea el acceso.

### Paso 3: Lanzar camara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_depth camera_app.launch.py' > /tmp/camera.log 2>&1 &"
```
> Se deben sourcear 3 workspaces: ros humble + software/library_ws (ascamera) + yahboomcar_ws.

### Paso 4: Verificar que la camara fluya datos (~10s)
```bash
sleep 10
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic hz /ascamera_hp60c/camera_publisher/rgb0/image 2>&1 | head -3"
```
Debe mostrar `average rate: ~25`. Si NO muestra rate, matar camara y repetir desde Paso 2:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f ascamera_node; pkill -9 -f camera_app; sleep 2"
```
Si falla 3 veces: desconectar/reconectar USB fisicamente y empezar desde Paso 1.

### Paso 5: Lanzar navegacion (deteccion + controlador + web servers)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch navigation_control navigation_without_obstacles_launch.py' > /tmp/navigation.log 2>&1 &"
```

### Paso 6: Verificar nodos y control_ref (~8s)
```bash
sleep 8
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null && echo '=== CONTROL_REF ===' && timeout 5 ros2 topic hz /lane_detection/control_ref 2>&1 | head -3"
```
Debe mostrar `/line_detection`, `/master_control` y `average rate: ~25` en control_ref.

Si control_ref NO tiene rate, matar navegacion y repetir Paso 5:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f navigation_without; pkill -9 -f image_subscriber; pkill -9 -f web_video_server; pkill -9 -f control_tuning_server; pkill -9 -f image_compressor; pkill -9 -f '/master '; sleep 2"
```
Verificar primero que la camara siga viva (Paso 4). Si no, volver a Paso 1.

### Paso 7: Activar controlador
Por web: `http://192.168.1.168:8082` → **START**

O por terminal:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control enabled true && sleep 1 && timeout 3 ros2 topic hz /cmd_vel 2>&1 | head -2"
```
Debe mostrar `average rate: ~25` en cmd_vel. Robot listo.

---

## Interfaces Web
- **Debug de deteccion**: `http://192.168.1.168:8081`
- **Tuning del controlador**: `http://192.168.1.168:8082`

## Troubleshooting

### La camara se colgo / no envia imagen
SIEMPRE relanzar tambien la navegacion. `line_detection` pierde la suscripcion cuando la camara se reinicia.
1. Matar todo (Paso 1)
2. Reset USB (Paso 2)
3. Relanzar desde Paso 3

### El robot no se mueve con enabled=true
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
