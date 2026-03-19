# Seguimiento de Carril — Procedimiento de Lanzamiento

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Nano
- Conexión SSH: `jetson@192.168.1.168` (password: `yahboom`)
- Desde PC con WSL: necesita `sshpass` instalado

## Procedimiento Completo

### Paso 1: Matar todos los procesos anteriores
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f navigation_without; pkill -9 -f image_subscriber; pkill -9 -f web_video_server; pkill -9 -f control_tuning_server; pkill -9 -f image_compressor; pkill -9 -f '/master '; pkill -9 -f ascamera_node; pkill -9 -f camera_app; sleep 2; echo 'Procesos eliminados'"
```
> **Importante**: NO usar `killall python3` — mata el driver del chasis que se lanza al bootear.

### Paso 2: Reset USB + recargar driver de cámara
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "echo 'yahboom' | sudo -S rmmod uvcvideo 2>/dev/null; sleep 1; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'Driver recargado'"
```
> **Importante**: NO hacer `modprobe uvcvideo` después del reset. El SDK de la cámara (ascamera) usa su propio libuvc; si el módulo del kernel `uvcvideo` está cargado, bloquea el acceso con error "Access denied". Solo se hace `rmmod` para liberar el dispositivo.

### Paso 3: Lanzar cámara de profundidad
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_depth camera_app.launch.py' > /tmp/camera.log 2>&1 &"
```
> **Nota**: Se DEBEN sourcear 3 workspaces: ros humble + software/library_ws (ascamera) + yahboomcar_ws.

### Paso 4: Esperar ~8 segundos y verificar cámara
```bash
sleep 8
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && ros2 topic list 2>/dev/null | grep rgb"
```
Debe mostrar:
```
/ascamera_hp60c/camera_publisher/rgb0/camera_info
/ascamera_hp60c/camera_publisher/rgb0/image
```

### Paso 5: Lanzar sistema de navegación (lane detection + controlador + web servers)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch navigation_control navigation_without_obstacles_launch.py' > /tmp/navigation.log 2>&1 &"
```

### Paso 6: Verificar todos los nodos
```bash
sleep 5
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && ros2 daemon stop && ros2 daemon start && sleep 2 && ros2 node list"
```
Debe mostrar:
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
> **Nota**: El driver del chasis (`/driver_node`, `/joy_ctrl`, `/joy_node`) se lanza automáticamente al bootear vía `sh-1.desktop`.

### Paso 7: Activar el controlador
Ir a `http://192.168.1.168:8082` y presionar **START**, o por terminal:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "source /opt/ros/humble/setup.bash && ros2 param set /master_control enabled true"
```

## Interfaces Web
- **Vista de cámara + debug + tuning detección**: `http://192.168.1.168:8081`
- **Tuning del controlador**: `http://192.168.1.168:8082`

## Nodos del Sistema

| Nodo | Función |
|------|---------|
| `/ascamera_hp60c/camera_publisher` | Cámara de profundidad HP60C |
| `/line_detection` | Detección de carriles (bird-eye + RANSAC) |
| `/master_control` | Controlador (CTE + heading) |
| `/web_video_server` | Stream MJPEG debug + tuning detección en puerto 8081 |
| `/control_tuning_server` | Web UI de tuning controlador en puerto 8082 |
| `/image_compressor` | Compresión de imagen para web |
| `/driver_node` | Driver del chasis Ackermann (motores + servo) |

## Parámetros Calibrados

### Controlador (Master)
| Parámetro | Valor | Función |
|-----------|-------|---------|
| kp_cte | 0.85 | Corrección lateral (centrado) |
| kp_heading | 0.6 | Alineación angular (anti-zigzag) |
| kff | 0.0 | Feedforward de curvatura (desactivado) |
| max_speed | 0.22 | Velocidad máxima en recta (m/s) |
| kv_curve | 0.85 | Reducción de velocidad en curvas |
| max_angular | 1.0 | Límite de steering |

### Geometría
| Parámetro | Valor |
|-----------|-------|
| lane_width_px | 235 |
| center_offset_px | 22 |
| sliding_margin | 45 |

### Trapecio (Perspectiva)
| Parámetro | Valor |
|-----------|-------|
| persp_top_left_pct | 16 |
| persp_top_right_pct | 84 |
| persp_top_y_pct | 80 |
| persp_bot_left_pct | 0 |
| persp_bot_right_pct | 100 |
| persp_bot_y_pct | 95 |

### Detección (Threshold/RANSAC)
| Parámetro | Valor |
|-----------|-------|
| adaptive_c | -35 |
| ransac_min_inliers | 5 |
| ransac_min_points | 15 |
| use_color_filter | 1 |
| max_curvature_radius | 80.0 |

## Troubleshooting

### La cámara se colgó / no envía imagen
**IMPORTANTE**: Al reiniciar la cámara, SIEMPRE relanzar también la navegación (Paso 5). `line_detection` pierde la suscripción al topic de imagen cuando la cámara se reinicia, y el controlador deja de actuar aunque `enabled=true`.

Procedimiento correcto:
1. Matar **todo** — cámara Y navegación (Paso 1)
2. Reset USB + recargar driver (Paso 2) — incluir el reset sysfs
3. Relanzar desde Paso 3 (cámara → verificar → navegación → verificar → activar)
4. Si sigue fallando: desconectar y reconectar USB de la cámara físicamente

### El robot no se mueve
- Verificar que `/driver_node` esté en `ros2 node list`
- Verificar que `enabled=true`: `ros2 param get /master_control enabled`
- Verificar `cmd_vel`: `ros2 topic echo /cmd_vel --once`
- Si `enabled=true` pero no hay `cmd_vel`: probablemente `line_detection` perdió la suscripción — relanzar todo desde Paso 1
- Si `cmd_vel` tiene valores pero `vel_raw` muestra `x=0.0`: el driver del chasis está trabado. Reiniciar:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "pkill -9 -f '[A]ckman_driver' || true; pkill -9 -f '[j]oy_ctrl' || true; pkill -9 -f '[j]oy_node' || true"
# Esperar 3s y relanzar (no se relanza solo):
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py' > /tmp/driver.log 2>&1 &"
```

### Nodos duplicados en ros2 node list
- Reiniciar el daemon: `ros2 daemon stop && ros2 daemon start`
- Si persiste, matar todo (Paso 1) y relanzar

### FPS bajo (<15)
- Verificar que no hay otros procesos pesados en la Jetson
- Normal: 25-28 FPS a 320x240

## Compilar cambios y desplegar
```bash
# Copiar archivos modificados
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/image_subscriber.cpp \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/src/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/scripts/web_video_server.py \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/scripts/

# Compilar en el robot
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select lane_detection"

# Para navigation_control:
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/Master.cpp \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/control_tuning_server.py \
  jetson@192.168.1.168:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.1.168 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control"
```
