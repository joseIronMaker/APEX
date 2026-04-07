# APEX — Autonomous Perception & Execution

Sistema de navegacion autonoma basado en ROS2 para el robot Yahboom ROSMASTER-A1 (Jetson Orin Nano Super). Implementa deteccion de lineas con Deep Learning (U-Net + TensorRT), deteccion de obstaculos con LiDAR, y estacionamiento autonomo.

## Hardware

| Componente | Especificacion |
|---|---|
| Robot | Yahboom ROSMASTER-A1, Ackermann steering, 30cm x 21cm |
| Compute | Jetson Orin Nano Super |
| Camara | Ascamera HP60C USB (RGB, 10-15 fps) |
| LiDAR | Slamtec C1 (360°, 7-10 Hz, rango 0.08-16m) |
| Conectividad | WiFi 192.168.0.187, SSH: `jetson@192.168.0.187` |

## Arquitectura General

```
                    ┌─────────────────────────────────┐
                    │         Sensores                │
                    │  ┌──────────┐  ┌─────────────┐  │
                    │  │ Camara   │  │ LiDAR C1    │  │
                    │  │ HP60C    │  │ /scan       │  │
                    │  └────┬─────┘  └──────┬──────┘  │
                    └───────┼───────────────┼─────────┘
                            │               │
                    ┌───────▼───────┐ ┌─────▼──────────┐
                    │  Percepcion   │ │   Percepcion   │
                    │  de Lineas    │ │  de Obstaculos │
                    │               │ │                │
                    │ U-Net v3      │ │ PCL clustering │
                    │ TensorRT FP16 │ │ DBSCAN         │
                    │ 0.6ms/frame   │ │                │
                    └───────┬───────┘ └──────┬─────────┘
                            │                │
                    /control_ref      /obstacle_summary
                    /lane_state       /obstacle_zones
                    /confidence
                            │                │
                    ┌───────▼────────────────▼─────────┐
                    │        Controlador               │
                    │                                  │
                    │  MasterObstacles (obstaculos)    │
                    │  MasterParking   (estacionamiento)│
                    │                                  │
                    └───────────────┬──────────────────┘
                                   │
                               /cmd_vel
                                   │
                            ┌──────▼──────┐
                            │  Ackermann  │
                            │   Driver    │
                            └─────────────┘
```

## Sentido de Circulacion (CW / CCW)

Los tres modos soportan **sentido horario** (CW, por defecto) y **antihorario** (CCW).
El juez puede pedir cambiar de sentido en cualquier momento desde el Web UI (boton CW/CCW con confirmacion).

| | CW (horario) | CCW (antihorario) |
|---|---|---|
| Carril | Derecho | Izquierdo |
| Rebase | Por izquierda | Por derecha |
| `steer_bias` | -0.04 | +0.08 |
| Scan parking | Lado derecho (zona 70-150°) | Lado izquierdo (zona 210-290°) |
| `turn_steer` (parking) | 0.765 | 0.825 |

Al cambiar direccion, `steer_bias` y `turn_steer` se intercambian automaticamente. Valores tuneados por slider se preservan por direccion.

---

## Tres Modos de Operacion

### 1. Conduccion con Obstaculos (Puerto 8084)

Navegacion autonoma siguiendo lineas con esquiva de obstaculos.

```
Pipeline: lanzar_obstaculos_dl.md
Web UI:   http://192.168.0.187:8084
```

**Maquina de estados (MasterObstacles):**

```
                    ┌──────────────┐
                    │ LANE_DRIVING │ ◄── Sigue lineas a max_speed
                    └──────┬───────┘
                           │ front < slow_dist
                    ┌──────▼───────┐
                    │   SLOWING    │ ◄── Reduce velocidad
                    └──────┬───────┘
                           │ front < stop_dist
                    ┌──────▼───────┐
                    │   STOPPED    │ ◄── Para, evalua lado libre
                    └──────┬───────┘
                           │ lado libre detectado
                    ┌──────▼───────┐
                    │   PASSING    │ ◄── Cambia de carril, rodea obstaculo
                    └──────┬───────┘
                           │ obstaculo atras
                    ┌──────▼───────┐
                    │  RETURNING   │ ◄── Regresa al carril original
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │ LANE_DRIVING │
                    └──────────────┘
```

**Parametros clave:**
- `kp_cte=1.7`, `kp_heading=0.35`, `steer_bias=-0.04` — control de linea
- `max_speed=0.25`, `min_speed=0.08` — velocidades
- `slow_dist=1.0m`, `stop_dist=0.6m`, `clear_dist=0.65m` — umbrales de obstaculo
- `lane_change_steer=0.4`, `lane_change_time=3.25s` — cambio de carril
- `clockwise=true` — sentido de circulacion (toggle desde Web UI)

---

### 2. Estacionamiento Autonomo (Puerto 8085)

Detecta un gap entre dos objetos y se estaciona de reversa.

```
Pipeline: lanzar_parking.md
Web UI:   http://192.168.0.187:8085
```

**Maquina de estados (MasterParking):**

```
    ┌──────────┐
    │ SCANNING │ ◄── Sigue linea, detecta gap en lado de scan
    └────┬─────┘     (CW=derecho, CCW=izquierdo)
         │ gap detectado
    ┌────▼─────┐
    │ PASSING  │ ◄── Sigue avanzando hasta que car2 sale del rango LiDAR
    └────┬─────┘     (zona de scan se despeja)
         │ scan side libre
    ┌────▼─────┐
    │ PULL_OUT │ ◄── 0.3s servo recto → arco reversa hacia el gap
    └────┬─────┘     CW: +steer (der), CCW: -steer (izq)
         │           Para cuando ambos lados < 0.80m o timeout 8s
    ┌────▼─────┐
    │ DRIVE_IN │ ◄── 0.3s servo recto → reversa recta
    └────┬─────┘     Para cuando ambos lados < 0.30m (entre los objetos)
         │ L < 0.30 && R < 0.30
    ┌────▼─────┐
    │  PARKED  │
    └──────────┘
```

**Parametros clave:**
- `scan_dist_max=0.40m` — rango de deteccion de objetos (cercano)
- `approach_speed=0.10` — velocidad durante maniobra
- `turn_steer=0.765` (CW), `ccw_turn_steer=0.825` (CCW) — arco en PULL_OUT
- `steer_bias=-0.04` (CW), `ccw_steer_bias=0.08` (CCW)
- `min_gap=0.15m` — gap minimo entre objetos
- `clockwise=true` — sentido de circulacion (toggle desde Web UI)
- Gap: 30cm ancho x 60cm profundo, Robot: 21cm x 30cm

---

### 3. Conduccion sin Obstaculos (Puerto 8084)

Navegacion autonoma siguiendo lineas sin esquiva.

```
Pipeline: lanzar_sin_obstaculos.md (si existe) o launch directo
```

Solo usa lane detection + control proporcional. Sin object detection.

---

## Deep Learning — U-Net Lane Detection

### Arquitectura

```
    Input (1x1x128x128 grayscale)
            │
    ┌───────▼───────┐
    │   Encoder     │  4 bloques conv (16→32→64→128 canales)
    │   (downsampl) │  BatchNorm + ReLU + MaxPool
    └───────┬───────┘
            │
    ┌───────▼───────┐
    │  Bottleneck   │  256 canales
    └───────┬───────┘
            │
    ┌───────▼───────┐
    │   Decoder     │  4 bloques upconv + skip connections
    │  (upsample)   │  + Attention Gates
    └───────┬───────┘
            │
    ┌───────▼───────┐
    │  3-class      │  Background | Linea izquierda | Linea derecha
    │  segmentation │
    └───────────────┘
```

### Especificaciones

| Propiedad | Valor |
|---|---|
| Version | U-Net v3: 3 Attention Gates + Deep Supervision |
| Input | 128x128 grayscale (bird-eye + CLAHE) |
| Output | 3 clases (fondo, linea izq, linea der) |
| Parametros | 1.96M |
| Loss | Focal Tversky + CrossEntropy |
| Datos | 104,364 imagenes (5,798 base x 18 augmentaciones, 3 datasets) |
| Mean IoU | 0.856 (evaluado sobre 5,798 imgs originales) |
| Inferencia | 0.6ms GPU (TensorRT FP16) |
| FPS | ~480 teorico, limitado por camara a 10-15 fps |

### Pipeline de Inferencia

```
  Camara RGB (320x240)
       │
  ┌────▼────────────┐
  │ Preprocess      │  Grayscale → Bird-eye perspective
  │                 │  → CLAHE → Resize 128x128
  │                 │  → Normalize [0,1] → CUDA buffer
  └────┬────────────┘
       │
  ┌────▼────────────┐
  │ TensorRT FP16   │  U-Net v3 forward pass (0.6ms)
  │ unet_v3_lane    │
  │ _fp16.engine    │
  └────┬────────────┘
       │
  ┌────▼────────────┐
  │ Postprocess     │  Argmax → mask por clase
  │                 │  → centroid por fila
  │                 │  → polynomial fit (grado 2)
  │                 │  → CTE, heading, curvature
  └────┬────────────┘
       │
  /control_ref (Vector3: CTE, heading, curvature)
  /lane_state  (UInt8: 0=both, 1=left, 2=none, 3=right)
  /confidence  (Float32: 0.0-1.0)
```

### Entrenamiento

```bash
# Auto-labeling en el robot (usa detector clasico como ground truth)
ros2 param set /line_detection auto_label_enabled true
# Guarda en ~/lane_data/images/ y ~/lane_data/masks/

# Augmentaciones: mirror + 8 variaciones de luz
python3 unet_training/tools/augment_dataset.py

# Entrenamiento
python3 unet_training/train_v3.py

# Export ONNX → TensorRT (en Jetson)
trtexec --onnx=unet_v3_lane.onnx --saveEngine=unet_v3_lane_fp16.engine --fp16
```

---

## Deteccion de Obstaculos — LiDAR PCL

### Pipeline

```
  LiDAR /scan (LaserScan, 7-10 Hz)
       │
  ┌────▼────────────────┐
  │ Polar → Cartesian   │  Filtro de rango [0.08m, 2.0m]
  │ ROI: 70° - 290°     │  (excluye zona trasera)
  └────┬────────────────┘
       │
  ┌────▼────────────────┐
  │ Statistical Outlier │  mean_k=8, stddev=0.5
  │ Removal             │
  └────┬────────────────┘
       │
  ┌────▼────────────────┐
  │ Euclidean Cluster   │  tolerance=0.08m (parking)
  │ Extraction (DBSCAN) │  min_size=3, max_size=5000
  └────┬────────────────┘
       │
  ┌────▼────────────────┐
  │ Temporal Persistence│  Filtro: cluster visto en ≥2 de
  │ Filter              │  ultimos 5 frames (reduce ruido)
  └────┬────────────────┘
       │
  ┌────▼────────────────┐
  │ Zone Classification │  RIGHT [70°-160°]
  │ & Summary           │  FRONT [160°-200°]
  │                     │  LEFT  [200°-290°]
  └────┬────────────────┘
       │
  /obstacle_summary (Vector3: front_dist, left_dist, right_dist)
  /obstacle_zones   (Float32MultiArray: dist, angle, zone, npts, bbox per cluster)
```

---

## Topics ROS2

| Topic | Tipo | Hz | Descripcion |
|---|---|---|---|
| `/scan` | LaserScan | 7-10 | LiDAR raw |
| `/ascamera_hp60c/.../rgb0/image` | Image | 10-15 | Camara raw |
| `/lane_detection/control_ref` | Vector3 | 10-15 | CTE, heading, curvature |
| `/lane_detection/lane_state` | UInt8 | 10-15 | Estado de lineas detectadas |
| `/lane_detection/confidence` | Float32 | 10-15 | Confianza de deteccion |
| `/obstacle_summary` | Vector3 | 7-10 | Distancias min F/L/R |
| `/obstacle_zones` | Float32MultiArray | 7-10 | Clusters detallados |
| `/cmd_vel` | Twist | 20 | Comando de movimiento |
| `/lane_detection/debug_image` | Image | 10-15 | Vista debug lane (MJPEG) |
| `/object_detection/debug_image` | Image | 7-10 | Vista debug LiDAR (MJPEG) |

---

## Estructura del Proyecto

```
APEX/
├── CLAUDE.md                          # Guia para Claude Code
├── README.md                          # Este archivo
├── PENDIENTES.md                      # Tareas TMR 2026
├── reglamento.md                      # Reglas TMR
├── lanzar_obstaculos_dl.md            # Pipeline P2/P3: obstaculos + DL
├── lanzar_senales_dl.md               # Pipeline P1: señales + DL
├── lanzar_parking.md                  # Pipeline P4: estacionamiento
├── lanzar_entrenamiento_datos.md      # Recoleccion datos para retraining
├── arduino/direccionales/             # Firmware Arduino Nano (LEDs)
├── estacionamiento2.png               # Diagrama de estacionamiento
│
├── unet_training/                     # Entrenamiento U-Net
│   ├── models/v3/                     # Modelo v3 (actual)
│   ├── tools/                         # Augmentacion, evaluacion, QC
│   └── train_v3.py
│
└── yahboomcar_ros2_ws/
    ├── software/library_ws/src/
    │   └── sllidar_ros2/              # Driver LiDAR Slamtec C1
    │
    └── yahboomcar_ws/src/
        ├── lane_detection/            # Deteccion de lineas (clasico + DL)
        │   ├── image_subscriber.cpp   # Clasico: gradiente + scanline
        │   └── image_subscriber_dl.cpp # DL: U-Net TensorRT
        │
        ├── object_detection/          # Deteccion de obstaculos LiDAR
        │   ├── object_detection_pcl.cpp    # General (obstaculos)
        │   └── object_detection_parking.cpp # Parking (corto rango)
        │
        └── navigation_control/        # Control de navegacion
            ├── src/
            │   ├── MasterObstacles.cpp # FSM obstaculos
            │   └── MasterParking.cpp   # FSM estacionamiento
            ├── scripts/
            │   ├── obstacle_avoidance_server.py # Web UI 8084
            │   └── parking_server.py            # Web UI 8085
            └── launch/
                ├── navigation_parking_launch.py
                └── navigation_dl_obstacles_launch.py
```

## Web UI

### Obstaculos (Puerto 8084)
- Streams MJPEG: vista camara + lineas | vista LiDAR clusters
- Distancias F/L/R en vivo (rojo < 0.4m, naranja < 0.8m, verde)
- Botones START/STOP + **toggle CW/CCW** (con confirmacion)
- Sliders: slow_dist, stop_dist, clear_dist, lane_change_time, max_speed, steer_bias

### Parking (Puerto 8085)
- Streams MJPEG: vista camara + lineas | vista LiDAR clusters
- Estado de parking: SCANNING / PASSING / PULL_OUT / DRIVE_IN / PARKED
- Distancias F/L/R en vivo
- Botones START/STOP + **toggle CW/CCW** (con confirmacion)
- Sliders: min_gap, approach_speed, turn_steer, scan_dist_max, max_speed

---

## Compilar y Desplegar

```bash
# Compilar todo en el robot
ssh jetson@192.168.0.187
cd ~/yahboomcar_ros2_ws/yahboomcar_ws
source /opt/ros/humble/setup.bash
colcon build

# Compilar paquete especifico
colcon build --packages-select navigation_control

# Desplegar desde PC (ejemplo: parking)
sshpass -p 'yahboom' scp MasterParking.cpp jetson@192.168.0.187:~/yahboomcar_ros2_ws/yahboomcar_ws/src/navigation_control/src/
```

## Convencion de Steering Ackermann

```
pub(-speed, +steer) → CW yaw   (reversa, gira derecha)   ✓ probado
pub(-speed, -steer) → CCW yaw  (reversa, gira izquierda)  ✓ probado
pub(+speed, +steer) → CCW yaw  (adelante, gira izquierda) ✓ probado
pub(+speed, -steer) → CW yaw   (adelante, gira derecha)   ✓ probado
```

LiDAR: 0°=atras, 90°=derecha, 180°=adelante, 270°=izquierda.
FOV del detector: 70°-290° (zona trasera ciega).

---

## Resiliencia de Camara (competencia)

La camara USB se desconecta periodicamente. El `camera_watchdog.py` (proceso ROS, lanzado en cada pipeline) detecta la falta de heartbeat (`/lane_detection/confidence`) y reinicia el proceso de la camara. Para fallas mas profundas existen los Levels 1/2/3 manuales documentados en `lanzar_obstaculos_dl.md`.

### Recovery de 2 niveles (`camera_recovery.sh`)

| Nivel | Condicion | Accion | Tiempo |
|---|---|---|---|
| Level 1 | Device `1-2.3.3` existe | unbind/bind USB | ~2s |
| Level 2 | Device desaparecio del bus | Reset hub `1-2.3` + relaunch LiDAR + driver | ~7s |

### Estrategia de parada segura

```
T=0.0s  Camara se cae
T=0.5s  Inertial ON → robot sigue con ultimo rumbo (20 frames = 2s)
T=2.0s  Watchdog lanza camera_recovery.sh
T=2.5s  Inertial expira → STOP master (robot se detiene en carril)
T=4-9s  Recovery completa (Level 1 o Level 2)
T=9s    Frames llegan → re-enable master → robot reanuda
```

El robot **nunca se sale del carril** durante recovery. Se detiene en lugar de conducir a ciegas.
