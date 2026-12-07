# Simulación de APEX en Gazebo (FreeCAD → URDF → Gazebo Harmonic)

Gemelo digital del robot **APEX** (Yahboom ROSMASTER-A1, Ackermann, TMR 2026) en
la **pista real TMR 2026** para probar la **navegación en pista sin obstáculos** con
el mismo software que corre en el Jetson. El detector de carril y el controlador
son los paquetes reales del robot y no se modificaron.

```
FreeCAD (apex_model.py) ──► APEX.FCStd ──► freecad_to_urdf.py ──► URDF + mallas STL
                                                                      │
track_geometry.py ──► textura 12×8 m + track.json (ground truth)      ▼
                                   └──────────────► Gazebo Harmonic (mundo tmr2026)
                                                        │  ros_gz_bridge
   cámara HP60C sim ─► lane_detection/image_subscriber ─► navigation_control/master
                                                        │  /cmd_vel (Ackermann)
                                         lane_metrics.py ◄─ /ground_truth/odom
```

## Estructura

| Ruta | Qué es |
|---|---|
| `apex_sim_ws/src/apex_description/config/apex_params.yaml` | **Única fuente** de dimensiones, masas y sensores (con el origen de cada dato) |
| `apex_sim_ws/src/apex_description/freecad/apex_model.py` | Modelo paramétrico en FreeCAD (un `App::Part` por eslabón) → `APEX.FCStd` |
| `apex_sim_ws/src/apex_description/freecad/freecad_to_urdf.py` | Convertidor FreeCAD → URDF: juntas, mallas por color, masa/COM/inercia calculados de los sólidos |
| `apex_sim_ws/src/apex_description/freecad/apply_colors.FCMacro` | Macro para ver los colores al abrir `APEX.FCStd` en FreeCAD con GUI |
| `apex_sim_ws/src/apex_description/urdf/` | `apex.urdf.xacro` (principal), `apex_geometry.urdf.xacro` (generado), `apex.gazebo.xacro` (sensores/plugins) |
| `apex_sim_ws/src/apex_gazebo/scripts/track_geometry.py` | Pista TMR 2026 (círculos + tangentes) → textura PNG y `track.json` |
| `apex_sim_ws/src/apex_gazebo/worlds/tmr2026.sdf` | Mundo: carpeta 12×8 m sobre piso de concreto |
| `apex_sim_ws/src/apex_gazebo/launch/sim.launch.py` | Gazebo + robot + bridge |
| `apex_sim_ws/src/apex_gazebo/launch/lane_following.launch.py` | Sim + detector clásico + `master` + métricas |
| `apex_sim_ws/src/apex_gazebo/scripts/lane_metrics.py` | Error lateral/orientación, salidas de carril, tiempo de vuelta (CSV/JSON) |
| `apex_sim_ws/src/lane_detection`, `navigation_control` | *symlinks* a los paquetes reales del robot |
| `cmake/` | Shims **solo para la PC**: OpenCV 4.10→4.x del sistema y `cv_bridge.h`→`.hpp` |

## Requisitos (PC / WSL2)

- Ubuntu 24.04, **ROS 2 Jazzy** y **Gazebo Harmonic** (`ros-jazzy-ros-gz`), ya instalados.
- **FreeCAD 26.3** (solo para regenerar el modelo). Sin `sudo`, como AppImage:
  ```bash
  mkdir -p ~/tools/freecad && cd ~/tools/freecad
  curl -LO https://github.com/FreeCAD/FreeCAD/releases/download/26.3/FreeCAD_26.3-Linux-x86_64.AppImage
  chmod +x FreeCAD_*.AppImage && ./FreeCAD_*.AppImage --appimage-extract
  ```

## Uso

```bash
cd ~/APEX/simulation
./build.sh                                    # compila los 4 paquetes
source apex_sim_ws/install/setup.bash

# 1) Solo el mundo con el robot (teleoperar publicando /cmd_vel)
ros2 launch apex_gazebo sim.launch.py                       # con GUI (WSLg)
ros2 launch apex_gazebo sim.launch.py gui:=false rviz:=true

# 2) Navegación en pista sin obstáculos (pipeline real) + métricas
ros2 launch apex_gazebo lane_following.launch.py
ros2 launch apex_gazebo lane_following.launch.py gui:=false laps:=1 \
     direction:=cw lane:=right max_speed:=0.25 output_dir:=/tmp/apex_cw
```

Argumentos: `direction` (`ccw`/`cw`), `lane` (`right`/`left` respecto al avance),
`start_s` (posición inicial en m sobre la línea central), `max_speed`, `kp_cte`,
`kp_heading`, `kff`, `steer_bias`, `center_offset_px`, `laps` (0 = infinito; >0
termina solo y cierra Gazebo), `label`, `debug_image` (publica `/lane_detection/debug_image`).

Para correr varias simulaciones a la vez sin que se mezclen, usa una partición de
Gazebo y un dominio ROS distintos en cada terminal:
`GZ_PARTITION=run2 ROS_DOMAIN_ID=12 ros2 launch apex_gazebo lane_following.launch.py ...`

Resultados en `output_dir`: `samples.csv` (50 Hz: pose real, `e_y`, `e_psi`,
comandos, estado del detector y la referencia que *percibe* el detector),
`laps.csv` y `summary.json`. Figura y tabla comparativa de varias corridas:

```bash
apex_sim_ws/src/apex_gazebo/scripts/plot_runs.py --track apex_sim_ws/src/apex_gazebo/config/track.json \
    --out comparacion.png /tmp/apex_ccw /tmp/apex_cw > metricas.md
```

## Resultados de referencia (controlador actual, `master` + detector clásico)

`results/2026-12-07_baseline_master_clasico/` (una vuelta por corrida, carril derecho,
`max_speed` 0.25 m/s, mismas ganancias que el robot; salida parcial = |e_y| > 9.8 cm,
total = |e_y| > 30.2 cm, con el ancho del robot y el carril de 40 cm):

| corrida | vuelta (s) | e_y RMS (cm) | e_y máx (cm) | e_y medio (cm) | e_ψ RMS (°) | salidas parc./tot. |
|---|---|---|---|---|---|---|
| CCW, `center_offset_px=0` | 231.6 | 4.9 | 10.9 | +0.8 | 3.2 | 2/0 |
| CW,  `center_offset_px=0` | 208.3 | 6.8 | 11.2 | −4.2 | 3.3 | 6/0 |
| CCW, `center_offset_px=24` (valor del robot) | 227.1 | 8.4 | 12.4 | +6.0 | 3.3 | 9/0 |
| CW,  `center_offset_px=24` (valor del robot) | 211.9 | 6.1 | 12.4 | +0.3 | 3.4 | 2/0 |

En las rectas el error es de 1–2 cm. En las curvas el robot se **cierra hacia el
interior** con un error casi constante: unos 5 cm en curvas a la izquierda y unos
10 cm en curvas a la derecha, donde el carril derecho es el interior y el más cerrado.
Ahí ocurren las salidas parciales. Es el error en estado estacionario que se espera
de la ley proporcional sin *feedforward* de curvatura (`kff = 0`), y es la referencia
contra la que se comparará el controlador neuronal.

### Regenerar modelo y pista

```bash
# después de editar config/apex_params.yaml
apex_sim_ws/src/apex_description/freecad/regenerate.sh      # FreeCAD -> URDF + STL
# pista (textura + ground truth)
cd apex_sim_ws/src/apex_gazebo/scripts && python3 track_geometry.py --out /tmp/track \
  && cp /tmp/track/track_tmr2026.png ../models/tmr2026_track/materials/textures/ \
  && cp /tmp/track/track.json ../config/
./build.sh
```

## La pista

Reconstruida del esquema oficial de la pista TMR 2026 (no es la del Rulebook TMR2025):
carpeta de **12 × 8 m**, **carriles de 40 cm** (igual que el reglamento) y cinta
blanca de 5 cm. Es un circuito cerrado de un solo trazo con **un cruce**, formado
por 11 arcos (radio de la línea central de 1.4 m; 1.1 m en la "ola" superior) y
sus tangentes comunes. Longitud de la línea central: **53.6 m**. El trazo se
comprobó superponiéndolo al esquema (error de ~1 px del esquema, ≈6 cm).

`ccw` es el sentido en el que se muestrea `track.json` (giro neto +720°) y `cw` el
inverso. Dentro de la caja del cruce no hay líneas, como en la pista real.

## Cámara: verificación contra el robot real

La pose de la cámara se dedujo de la calibración *bird-eye* que usa el robot
(`persp_*`, `lane_width_px = 235` ⇔ 40 cm), con el FOV de la HP60C en 640×480
(~65°): altura de 0.19 m e inclinación de ~1°. Con esa pose, la vista de pájaro de
la cámara simulada da un **carril de 236.5 px** (235 px en el robot) y líneas
paralelas, así que el detector real recibe la misma geometría que en la pista.

## Control neuronal (proyecto final)

`neural/` contiene la CNN de trayectoria, el simulador neuronal NARX y el controlador por
aprendizaje por refuerzo, entrenados y evaluados sobre este gemelo digital (ver
`neural/README.md`). El artículo está en `paper/` y el video explicativo en
https://youtu.be/SLQ97R2FYGg.

```bash
ros2 launch apex_gazebo drive.launch.py controller:=ppo gui:=true     # CNN + PPO
ros2 launch apex_gazebo drive.launch.py controller:=master            # controlador actual + modelo de actuadores
```

## Datos por verificar en el robot físico

En `apex_params.yaml`, cada dato trae su origen. Los marcados `[E]` son estimados y
conviene medirlos: distancia entre ejes y entre ruedas (de fotos), ángulo máximo de
dirección, masa total, posición de la cámara sobre el toldo y del LiDAR. Después
de cambiarlos, ejecuta `regenerate.sh` y `build.sh`.

## Diferencias conocidas con el robot real

- `steer_bias = 0`: el sesgo mecánico del servo (−0.04 CW / +0.08 CCW) no existe en la simulación.
- `center_offset_px = 0`: en el robot vale 24 px (≈4 cm) y compensa el montaje de la cámara;
  en la simulación la cámara está centrada en el eje. Con 24 px el robot circula
  ~5 cm a la izquierda de donde debería (ver tabla).
- El plugin Ackermann sigue `angular.z` como velocidad de guiñada (igual que
  `Ackman_driver_A1`), pero sin retardo del servo ni del enlace serial (67–100 ms
  en el robot real). El retardo se puede inyectar para estudiar la brecha sim-real.
- Iluminación uniforme; la carpeta real es brillante y tiene arrugas.
- La U-Net con TensorRT (`lane_detection_dl`) no corre en la PC; aquí se usa el
  detector clásico, que publica los mismos tópicos.
