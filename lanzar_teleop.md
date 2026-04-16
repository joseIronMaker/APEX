# Lanzar Robot — Control Remoto (Teleop)

Web UI para manejar el robot a distancia. Puerto **8087**.
Controles: WASD/flechas + botones touch. Auto-stop si se pierde conexión (0.5s).

## Requisitos
- Robot encendido, SSH: `jetson@192.168.0.187` (password: `yahboom`)
- `sshpass` instalado en WSL/PC

---

## Uso normal (ya desplegado)

Si ya corriste el pipeline antes (teleop ya instalado en el Jetson), **empezar en Paso 1**. NO hace falta re-copiar ni recompilar para usarlo otra vez.

---

## Paso 0: Desplegar y compilar — **SOLO PRIMERA VEZ** o cuando modifiques `teleop_server.py`

Si es la primera vez o cambiaste el script, hay que copiarlo al workspace del robot y recompilar el paquete `navigation_control` (el CMakeLists.txt ya lo registra para instalarlo). **Si ya está desplegado, saltar a Paso 1.**

### Copiar script + CMakeLists al Jetson:
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/teleop_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/

sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/CMakeLists.txt \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/
```

### Compilar (rebuild limpio para que colcon copie el nuevo script a install/):
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cd /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws && rm -rf build/navigation_control install/navigation_control && source /opt/ros/humble/setup.bash && colcon build --packages-select navigation_control --cmake-args -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -3"
```
> **OJO**: `rm -rf build/ install/` del paquete es necesario. Un build incremental NO vuelve a copiar scripts si no cambió el CMakeLists.

### Verificar que el script quedó instalado:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "ls /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/ | grep teleop"
```
Debe mostrar `teleop_server.py`.

### Deploy rapido (solo cambiaste el script, sin recompilar):
```bash
sshpass -p 'yahboom' scp -o StrictHostKeyChecking=no \
  /home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/scripts/teleop_server.py \
  jetson@192.168.0.187:/home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "chmod +x /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/teleop_server.py"
```

---

## Paso 1: Matar todo lo anterior
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[t]eleop_server' || true; pkill -9 -f '[a]ckman_watchdog' || true; pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; sleep 2; rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null; echo 'Limpio'"
```

## Paso 2: Lanzar driver del chasis con auto-restart
```bash
# Wrapper: relanza Ackman_driver_A1 si sale (crash o kill)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "setsid /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/run_ackman.sh > /tmp/ackman.log 2>&1 < /dev/null &"

# Watchdog: vigila /vel_raw, mata el driver si no publica (el wrapper relanza)
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/ackman_watchdog.py' > /tmp/ackman_watchdog.log 2>&1 &"
```
Verificar (debe mostrar ~10 Hz):
```bash
sleep 6 && sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2"
```
> **OJO**: NO usar `ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py` desde SSH (env vars de `~/.bashrc` no se cargan, mata `yahboom_joy_A1`). NO exportar `ROS_DOMAIN_ID=62` (pipeline corre en domain 0). Detalles en `lanzar_obstaculos_dl.md` Paso 6b.

## Paso 3: Lanzar teleop server
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/teleop_server.py' > /tmp/teleop.log 2>&1 &"
```

Verificar que esté corriendo:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "sleep 2 && tail -3 /tmp/teleop.log"
```
Debe mostrar `HTTP server started on 0.0.0.0:8087`.

## Paso 4: Abrir web
> **http://192.168.0.187:8087**

Controles:
- **W/flecha arriba**: avanzar
- **S/flecha abajo**: retroceder
- **A/flecha izq**: girar izquierda
- **D/flecha der**: girar derecha
- **Espacio**: stop de emergencia
- **Sliders**: ajustar velocidad max y giro max
- **Botones touch**: para celular/tablet

---

## Troubleshooting

### El script no se encuentra al lanzar (ImportError, FileNotFoundError)
El script no está en `install/`. Ejecutar **Paso 0** completo (copiar + rebuild limpio).

### El robot no se mueve cuando presiono teclas
Verificar que el driver del chasis publica `/vel_raw`:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "source /opt/ros/humble/setup.bash && timeout 4 ros2 topic hz /vel_raw 2>&1 | head -2"
```
Si dice "does not appear to be published", el driver está caído — repetir **Paso 2**.

**Antes de asumir que el chasis esta muerto**, verificar que el MCU responde a nivel serial:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[A]ckman'; sleep 2; python3 -c \"import serial,time; s=serial.Serial('/dev/myserial',115200,timeout=2); time.sleep(0.5); d=s.read(200); print('bytes:',len(d),'hex:',d.hex()[:80]); s.close()\""
```
Si recibe ~100-200 bytes con header `fffb...` → MCU vivo, relanzar driver con Paso 2. Si recibe 0 bytes → power-cycle el robot.

### Ver logs
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo '=== TELEOP ==='; tail -20 /tmp/teleop.log; echo '=== ACKMAN ==='; tail -10 /tmp/ackman.log"
```

---

## Matar todo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[t]eleop_server' || true; pkill -9 -f '[a]ckman_watchdog' || true; pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; echo 'Teleop detenido'"
```
