# Lanzar Robot — Control Remoto (Teleop)

Web UI para manejar el robot a distancia. Puerto **8087**.
Controles: WASD/flechas + botones touch. Auto-stop si se pierde conexión (0.5s).

## Requisitos
- Robot encendido, SSH: `jetson@192.168.0.187` (password: `yahboom`)
- Driver del chasis corriendo (Paso 2)

---

## Paso 1: Matar todo lo anterior
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[t]eleop_server' || true; pkill -9 -f '[a]ckman_watchdog' || true; pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; sleep 2; echo 'Limpio'"
```

## Paso 2: Lanzar driver del chasis con auto-restart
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

## Paso 3: Lanzar teleop server
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && python3 /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/navigation_control/share/navigation_control/scripts/teleop_server.py' > /tmp/teleop.log 2>&1 &"
```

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

## Matar todo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[t]eleop_server' || true; pkill -9 -f '[a]ckman_watchdog' || true; pkill -9 -f '[r]un_ackman' || true; pkill -9 -f '[A]ckman_driver_A1' || true; echo 'Teleop detenido'"
```
