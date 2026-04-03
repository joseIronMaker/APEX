# Solución: Cámara USB se cuelga (HP60C en Jetson Orin Nano)

## Problema

La cámara Angstrong HP60C (USB 2.0, puerto `1-2.3.3`) se desconecta periódicamente a nivel hardware.
El kernel Linux reconecta el dispositivo en ~300ms, pero el **SDK de Angstrong no detecta la reconexión** — deja de publicar frames y el robot queda ciego.

```
dmesg:
[  806.873] usb 1-2.3.3: USB disconnect, device number 8
[  807.153] usb 1-2.3.3: new high-speed USB device number 10   ← kernel reconecta OK
```
Pero el nodo `ascamera_node` nunca reanuda el streaming.

## Causa raíz

1. **Bug del SDK Angstrong**: al reconectarse el USB, el SDK dice "this camera exist, ignore" y nunca reabre el dispositivo. Requiere kill + restart completo.
2. **Contención USB**: la cámara comparte hub `1-2.3` (USB 2.0, 480Mbps) con LiDAR (CP210x), driver del chasis (CH340), y un dispositivo Billboard inútil.
3. **Link Power Management**: el controlador XHCI del Jetson suspende/despierta los links USB agresivamente.

## Solución aplicada (todo persistente al boot)

### 1. Boot params — `/boot/extlinux/extlinux.conf`

```
usbcore.autosuspend=-1          # Desactiva autosuspend global
usbcore.usbfs_memory_mb=1000   # Buffer USB grande para streaming
usbcore.quirks=3482:6723:jkm   # HP60C: no wakeup, no Link PM, no disconnect en suspend
xhci_hcd.link_quirk=1          # Estabiliza link training del controlador XHCI
```

**Efecto**: redujo drásticamente la frecuencia de USB disconnects. Antes ocurrían cada 30s-3min, ahora cada 5-10min o menos.

### 2. Buffers DDS 8MB — `/etc/sysctl.d/10-ros2-dds.conf`

```
net.core.rmem_max=8388608
net.core.rmem_default=8388608
net.core.wmem_max=8388608
net.core.wmem_default=8388608
net.ipv4.ipfrag_time=3
net.ipv4.ipfrag_high_thresh=134217728
```

**Efecto**: cada frame 640x480 BGR8 = 921KB. El buffer default de 212KB causaba overflow UDP → backpressure → timeout USB. Con 8MB no hay desbordamiento.

### 3. Reglas udev — `/etc/udev/rules.d/99-usb-camera-fix.rules`

```bash
# Hubs USB: nunca autosuspend
ACTION=="add", SUBSYSTEM=="usb", ATTR{bDeviceClass}=="09", ATTR{power/control}="on"

# Cámara HP60C: nunca autosuspend
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="3482", ATTR{idProduct}=="6723", ATTR{power/control}="on"

# Permisos para que el watchdog pueda hacer unbind/bind sin sudo
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="3482", ATTR{idProduct}=="6723", RUN+="/bin/chmod 0666 /sys/bus/usb/devices/1-2.3.3/authorized"
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="2109", ATTR{idProduct}=="2817", RUN+="/bin/chmod 0666 /sys/bus/usb/devices/1-2.3/authorized"

# Deshabilitar Billboard USB (VIA Labs) — compite por ancho de banda en el mismo hub
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="2109", ATTR{idProduct}=="8817", ATTR{authorized}="0"
```

### 4. Blacklist uvcvideo — `/etc/modprobe.d/blacklist-uvcvideo.conf`

```
blacklist uvcvideo
```

**Efecto**: evita que el driver UVC del kernel compita con el SDK propietario de Angstrong (libuvc).

### 5. Watchdog en el nodo DL — `image_subscriber_dl.cpp`

```cpp
// Chequea cada 1s. Si no hay frames por 2s → lanza recovery.
// Si recovery falla después de 15s → reintenta automáticamente.
watchdog_timer_ = create_wall_timer(std::chrono::seconds(1), ...);
if (no_frame_secs < 2) return;
if (watchdog_recovering_ && recovery_secs > 15) {
    watchdog_recovering_ = false;  // retry
}
```

**Efecto**: detección en 2s (antes 8s). Reintento automático si la recovery falla.

### 6. Inertial fallback — `image_subscriber_dl.cpp`

Timer a 10Hz que detecta si no hay frames por >500ms. Durante el dropout:
- Publica el último `control_ref` con CTE decayendo gradualmente
- Heading y curvatura se mantienen (el robot sigue la última curva)
- El robot **no se detiene** — sigue navegando hasta 9s (90 frames inerciales)

### 7. Recovery script — `/home/jetson/camera_recovery.sh`

```bash
#!/bin/bash
# SIEMPRE hace unbind/bind — el SDK NO funciona sin esto.
# Lock file previene ejecuciones concurrentes.

LOCKFILE=/tmp/camera_recovery.lock
exec 9>"$LOCKFILE"
if ! flock -n 9; then exit 0; fi

pkill -9 -f 'camera_app.launch'
pkill -9 -f '[a]scamera_node'
pkill -9 -f '[c]amera_app'
pkill -9 -f '[i]mage_compressor'
sleep 0.5

echo "1-2.3.3" > /sys/bus/usb/drivers/usb/unbind
sleep 0.5
echo "1-2.3.3" > /sys/bus/usb/drivers/usb/bind
sleep 1.5
echo on > /sys/bus/usb/devices/1-2.3.3/power/control

source /opt/ros/humble/setup.bash
source /home/jetson/yahboomcar_ros2_ws/software/library_ws/install/setup.bash
source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash
ros2 launch yahboomcar_depth camera_app.launch.py > /tmp/camera.log 2>&1 &

flock -u 9
```

**Tiempo total de recovery**: ~5s (2s detección + 3s script). Inertial fallback cubre ese tiempo.

## Timeline de un dropout con la solución

```
T=0.0s  USB disconnect (hardware)
T=0.3s  Kernel reconecta dispositivo (automático)
T=0.5s  DL node detecta dropout → inertial navigation ON (robot sigue moviéndose)
T=2.0s  Watchdog dispara → recovery script
T=2.5s  Kill cámara vieja + unbind USB
T=3.5s  Bind USB + relanzar cámara
T=5.0s  SDK inicializado, frames llegan
T=5.0s  DL node: "Camera recovered" → navegación normal
```

El robot **nunca se detiene** durante todo este proceso.

## Archivos en el robot (NO en git)

| Archivo | Propósito |
|---------|-----------|
| `/boot/extlinux/extlinux.conf` | Boot params USB |
| `/etc/sysctl.d/10-ros2-dds.conf` | Buffers DDS |
| `/etc/udev/rules.d/99-usb-camera-fix.rules` | Power mgmt + billboard |
| `/etc/modprobe.d/blacklist-uvcvideo.conf` | Blacklist UVC |
| `/home/jetson/camera_recovery.sh` | Script de recovery |

## Archivos en git (APEX repo)

| Archivo | Cambios |
|---------|---------|
| `lane_detection_dl/src/image_subscriber_dl.cpp` | Watchdog 2s + retry 15s + inertial fallback |

## Si el robot se re-imagea

Reaplicar en orden:
```bash
# 1. Boot params
sudo sed -i 's/APPEND.*/& usbcore.autosuspend=-1 usbcore.usbfs_memory_mb=1000 usbcore.quirks=3482:6723:jkm xhci_hcd.link_quirk=1/' /boot/extlinux/extlinux.conf

# 2. DDS buffers
sudo tee /etc/sysctl.d/10-ros2-dds.conf << 'EOF'
net.core.rmem_max=8388608
net.core.rmem_default=8388608
net.core.wmem_max=8388608
net.core.wmem_default=8388608
net.ipv4.ipfrag_time=3
net.ipv4.ipfrag_high_thresh=134217728
EOF
sudo sysctl --system

# 3. Udev rules
sudo tee /etc/udev/rules.d/99-usb-camera-fix.rules << 'EOF'
ACTION=="add", SUBSYSTEM=="usb", ATTR{bDeviceClass}=="09", ATTR{power/control}="on"
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="3482", ATTR{idProduct}=="6723", ATTR{power/control}="on"
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="3482", ATTR{idProduct}=="6723", RUN+="/bin/chmod 0666 /sys/bus/usb/devices/1-2.3.3/authorized"
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="2109", ATTR{idProduct}=="2817", RUN+="/bin/chmod 0666 /sys/bus/usb/devices/1-2.3/authorized"
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="2109", ATTR{idProduct}=="8817", ATTR{authorized}="0"
EOF
sudo udevadm control --reload-rules

# 4. Blacklist uvcvideo
echo "blacklist uvcvideo" | sudo tee /etc/modprobe.d/blacklist-uvcvideo.conf

# 5. Recovery script
# Copiar camera_recovery.sh a /home/jetson/ y chmod +x

# 6. Reboot
sudo reboot
```
