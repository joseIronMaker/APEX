# Lanzar Robot — Deteccion de Objetos (LiDAR)

## Requisitos
- Robot Yahboom ROSMASTER-A1 con Jetson Nano encendido
- SSH: `jetson@192.168.0.187` (password: `yahboom`)
- `sshpass` instalado en WSL
- LiDAR Slamtec C1 conectado en `/dev/rplidar`

---

## Procedimiento (copiar y pegar en orden)

### Paso 1: Matar procesos anteriores de object detection
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[o]bject_detection_pcl' || true; pkill -9 -f '[o]bject_detection_web' || true; pkill -9 -f '[s]llidar_ros2' || true; pkill -9 -f '[o]bject_detection_launch' || true; sleep 2; echo 'Procesos de object detection eliminados'"
```
> **IMPORTANTE**: Usar `[x]` bracket trick en cada patron de `pkill -f` para evitar que mate la propia sesion SSH.
> NO usar `killall python3` — mata el driver del chasis.

### Paso 2: Lanzar LiDAR driver (Slamtec C1)
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && ros2 launch sllidar_ros2 sllidar_c1_launch.py' > /tmp/lidar.log 2>&1 &"
```

### Paso 3: Verificar LiDAR (~5s)
```bash
sleep 5 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 5 ros2 topic hz /scan 2>&1 | head -3"
```
Debe mostrar `average rate: ~7-10`. Si NO muestra rate:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[s]llidar' || true; sleep 2"
```
Verificar que `/dev/rplidar` exista:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "ls -la /dev/rplidar 2>/dev/null || echo 'ERROR: /dev/rplidar no encontrado — revisar conexion USB del LiDAR'"
```
Si existe, repetir Paso 2. Si no existe, reconectar USB del LiDAR fisicamente.

### Paso 4: Lanzar object detection + web server
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch object_detection object_detection_launch.py' > /tmp/object_detection.log 2>&1 &"
```

### Paso 5: Verificar nodos (~5s)
```bash
sleep 5 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && echo '=== NODOS ===' && ros2 node list 2>/dev/null | grep -E 'object_detection|sllidar' && echo '=== DEBUG IMAGE ===' && timeout 5 ros2 topic hz /object_detection/debug_image 2>&1 | head -3"
```
Debe mostrar:
```
=== NODOS ===
/object_detection_pcl
/object_detection_web_server
/sllidar_ros2
=== DEBUG IMAGE ===
average rate: ~7-10
```

### Paso 6: Abrir web UI
Abrir en navegador: **http://192.168.0.187:8083**

Se muestra:
- Vista radar LiDAR con sectores cada 10 grados (configurable)
- Origen 0 (FWD) marcado con flecha amarilla
- Clusters coloreados con distancia y angulo
- Panel de sliders para ajustar parametros en tiempo real

---

## Interfaces Web
- **Deteccion de objetos (LiDAR)**: `http://192.168.0.187:8083`
- **Debug de deteccion de linea**: `http://192.168.0.187:8081` (si navegacion esta activa)
- **Tuning del controlador**: `http://192.168.0.187:8082` (si navegacion esta activa)

---

## Troubleshooting

### El LiDAR no publica /scan
1. Verificar USB: `ls -la /dev/rplidar`
2. Si no existe, reconectar fisicamente el cable USB del LiDAR
3. Si existe pero no publica, matar y relanzar desde Paso 1

### Web server no muestra imagen
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && ros2 topic list | grep object_detection"
```
Debe mostrar `/object_detection/debug_image`. Si no aparece, verificar logs:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "tail -20 /tmp/object_detection.log"
```

### Detener todo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[o]bject_detection_pcl' || true; pkill -9 -f '[o]bject_detection_web' || true; pkill -9 -f '[s]llidar' || true; sleep 2; echo 'Todo detenido'"
```

---

## Compilar y desplegar cambios

### Primer deploy (paquete completo)
```bash
# Crear directorios en el robot
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "mkdir -p /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/{src,scripts,launch}"

# Copiar archivos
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

# Compilar en el robot
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select object_detection"
```

### Deploy rapido (solo cambios)
```bash
# Solo C++ (requiere recompilar)
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/src/object_detection_pcl.cpp \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/src/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select object_detection"

# Solo web server (NO requiere recompilar, solo reiniciar)
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/scripts/web_video_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/object_detection/scripts/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && source /opt/ros/humble/setup.bash && colcon build --packages-select object_detection"
```
