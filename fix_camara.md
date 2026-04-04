# Fix Camara USB — Ascamera HP60C en Jetson Nano

## Problema

La Ascamera HP60C (vendor `3482`, product `6723`) se cuelga frecuentemente en el Jetson Nano:
- Desaparece de `lsusb` (no enumera en USB)
- Deja de publicar en `/ascamera_hp60c/camera_publisher/rgb0/image`
- Requiere reconexion fisica o multiples reboots para recuperar

### Causa raiz
1. **USB autosuspend**: el kernel suspende puertos USB para ahorrar energia. La camara no sabe recuperarse del suspend.
2. **Buffer USBFS insuficiente**: el default es 16 MB, insuficiente para streams de video.
3. **Conflicto uvcvideo vs libuvc**: la Ascamera usa su propia `libuvc`, pero el kernel carga `uvcvideo` y compite por el dispositivo.

---

## Instalacion de los fixes

> Todos los comandos se ejecutan desde WSL via SSH al Jetson.

### Fix 1: Desactivar USB autosuspend + aumentar buffer USBFS

Agrega los parametros del kernel al bootloader:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S sed -i '/LABEL JetsonIO/,/APPEND/{s|console=tty0$|console=tty0 usbcore.autosuspend=-1 usbcore.usbfs_memory_mb=1000|}' /boot/extlinux/extlinux.conf"
```

Verificar que quedo bien:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "grep -A5 'LABEL JetsonIO' /boot/extlinux/extlinux.conf"
```
La linea APPEND debe terminar en `... console=tty0 usbcore.autosuspend=-1 usbcore.usbfs_memory_mb=1000`.

### Fix 2: Blacklist driver uvcvideo

Crea el archivo de blacklist:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S bash -c 'cat > /etc/modprobe.d/blacklist-uvcvideo.conf << EOF
blacklist uvcvideo
install uvcvideo /bin/true
EOF'"
```

### Fix 3: udev rule para desactivar power management de la camara

Crea la regla udev:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S bash -c 'cat > /etc/udev/rules.d/99-ascamera-no-suspend.rules << EOF
ACTION==\"add\", SUBSYSTEM==\"usb\", ATTR{idVendor}==\"3482\", ATTR{idProduct}==\"6723\", TEST==\"power/control\", ATTR{power/control}=\"on\"
ACTION==\"add\", SUBSYSTEM==\"usb\", ATTR{idVendor}==\"3482\", ATTR{idProduct}==\"6723\", TEST==\"power/autosuspend\", ATTR{power/autosuspend}=\"-1\"
ACTION==\"add\", SUBSYSTEM==\"usb\", ATTR{idVendor}==\"3482\", ATTR{idProduct}==\"6723\", TEST==\"power/autosuspend_delay_ms\", ATTR{power/autosuspend_delay_ms}=\"-1\"
EOF'"
```

### Activar los cambios

Reboot obligatorio (los parametros del kernel solo se aplican en boot):
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S reboot"
```

### Verificar despues del reboot

```bash
# 1. Parametros del kernel activos
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "cat /proc/cmdline | grep -o 'usbcore\.[^ ]*'"
# Debe mostrar:
#   usbcore.autosuspend=-1
#   usbcore.usbfs_memory_mb=1000

# 2. uvcvideo NO cargado
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "lsmod | grep uvcvideo || echo 'uvcvideo no cargado (OK)'"

# 3. Camara detectada en USB
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "lsusb | grep NOVATEK && echo 'Camara detectada'"
```

---

## Resumen de archivos modificados en el Jetson

| Fix | Que hace | Archivo |
|-----|----------|---------|
| USB autosuspend=-1 | Evita que el kernel suspenda puertos USB | `/boot/extlinux/extlinux.conf` |
| usbfs_memory_mb=1000 | Buffer de 1GB para transferencias USB (default 16MB) | `/boot/extlinux/extlinux.conf` |
| Blacklist uvcvideo | Evita que el driver del kernel compita con libuvc | `/etc/modprobe.d/blacklist-uvcvideo.conf` |
| udev rule | Desactiva power management especifico para la camara | `/etc/udev/rules.d/99-ascamera-no-suspend.rules` |

---

## Recovery cuando la camara se cuelga

Si a pesar de los fixes la camara deja de publicar, escalar en orden:

### Level 1 — Reset dispositivo USB
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; sleep 2; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 3; echo 'Reset OK'"
```

### Level 2 — Reset hub USB completo
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "pkill -9 -f '[a]scamera_node' || true; pkill -9 -f '[c]amera_app' || true; sleep 1; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3.3/authorized' 2>/dev/null; sleep 2; echo 'yahboom' | sudo -S sh -c 'echo 0 > /sys/bus/usb/devices/1-2.3/authorized'; sleep 3; echo 'yahboom' | sudo -S sh -c 'echo 1 > /sys/bus/usb/devices/1-2.3/authorized'; sleep 5; lsusb | grep NOVATEK && echo 'Camara detectada'"
```
> **OJO**: Level 2 resetea el hub USB completo, lo que mata tambien el LiDAR y el driver del chasis. Despues de recuperar la camara, hay que relanzarlos:
> ```bash
> # Relanzar LiDAR
> sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
>   "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash && ros2 launch sllidar_ros2 sllidar_c1_launch.py' > /tmp/lidar.log 2>&1 &"
> # Relanzar driver del chasis
> sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
>   "nohup bash -c 'source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash && ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py' > /tmp/driver.log 2>&1 &"
> ```

### Level 3 — Reboot
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S reboot"
```
Esperar ~60s.

### Level 4 — Reconexion fisica
Si despues de reboot `lsusb` no muestra `NOVATEK`, desconectar y reconectar el cable USB de la camara en el robot.

> **IMPORTANTE**: Despues de recuperar la camara, SIEMPRE relanzar todo el pipeline de navegacion — `line_detection` pierde la suscripcion al topic de la camara.

---

## Watchdog automatico

El nodo `camera_watchdog` (parte del launch de navegacion) monitorea el topic de la camara y ejecuta Level 1 automaticamente si no recibe frames por 3 segundos. Ver `navigation_control/scripts/camera_watchdog.py`.

---

## Fixes adicionales pendientes (si el problema persiste)

### USB quirks por dispositivo
Agregar al APPEND de `/boot/extlinux/extlinux.conf`:
```bash
sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no jetson@192.168.0.187 \
  "echo 'yahboom' | sudo -S sed -i '/LABEL JetsonIO/,/APPEND/{s|usbcore.usbfs_memory_mb=1000|usbcore.usbfs_memory_mb=1000 usbcore.quirks=3482:6723:jkm|}' /boot/extlinux/extlinux.conf"
```
- `j` = ignora remote wakeup
- `k` = desactiva Link Power Management (USB 3.0)
- `m` = previene disconnect durante suspend

### Hub USB con alimentacion externa
Conectar la camara a traves de un hub USB con fuente propia para aislar el consumo de corriente del bus del Jetson.

### Alimentacion por barrel jack
Usar fuente 5V/4A por barrel jack (jumper J48 instalado). La alimentacion por micro-USB esta limitada a 2A, insuficiente con multiples perifericos USB.
