# Pendientes para TMR 2026 — AutoModelCar

## Estado actual del sistema

| Prueba | Estado | Peso |
|--------|--------|------|
| P1: Señales de tránsito | **CALIBRADO LIVE** (stop sign + cruce peatonal funcionando) | x1.0 |
| P2: Obstáculos estáticos | FUNCIONAL (direccionales OK) | x1.5 |
| P3: Obstáculos en movimiento | FUNCIONAL (direccionales OK) | x2.0 |
| P4: Estacionamiento | LISTA | x1.0 |

---

## 1. Direccionales (LEDs intermitentes)

**Prioridad: ALTA** — Afecta P1, P2 y P3

- [x] Conectar 4 LEDs ámbar al Arduino Nano (D2..D5) y Arduino a USB del Jetson
- [x] Firmware Arduino: protocolo UART 115200 (L/R/H/0), parpadeo no bloqueante 500ms
- [x] Nodo ROS2 `direccionales_node.py`: subscribe `/direccionales/cmd` (UInt8 0/1/2/3), bridge a serial, auto-reconnect
- [x] `MasterSignals`: HAZARD durante WAITING (stop sign + cruce) — TRACKING_STOP sin parpadeo
- [x] `MasterObstacles`: L/R según dirección CW/CCW al entrar PASSING/RETURNING (P2/P3)
- [x] Integrado en los 3 launch files (signals_dl, obstacles classical, obstacles_dl)
- [x] Test en vivo: parpadeo de LEDs validado
- [x] Test en vivo P1: HAZARD al detenerse en stop sign / cruce
- [ ] Test en vivo P2/P3: comprobar L durante rebase y R al regresar

**Penalización por no tener:** -1 metro por cada cambio de carril sin señal en P2 y P3.
**Recompensa por tener:** -5 segundos en P1 al detenerse en ALTO con intermitentes.

### Topic protocol
| Valor (UInt8) | Acción Arduino | Byte serial |
|---------------|----------------|-------------|
| 0 | OFF (todos apagados) | `0` |
| 1 | LEFT (izq frente+trasero parpadeo) | `L` |
| 2 | RIGHT (der frente+trasero parpadeo) | `R` |
| 3 | HAZARD (los 4 parpadeo) | `H` |

---

## 2. Detección de señales de ALTO — CALIBRADO LIVE

**Enfoque:** YOLOv8n pre-entrenado COCO (clase 11 = stop sign), TensorRT FP16

- [x] YoloEngine C++ con TensorRT (yolo_engine.hpp/cpp)
- [x] Filtro por clase 11 + NMS + confianza configurable
- [x] Confirmación temporal (3 de 5 frames)
- [x] Estimación de distancia (bbox y2 → metros) → `/traffic/stop_distance`
- [x] FSM `TRACKING_STOP`: drop a `approach_speed=0.10` constante, sin parpadeo, hasta lost_sight 2s o approach_time 10s
- [x] HAZARD solo en WAITING (5s con parpadeo) per reglamento
- [x] Exportar YOLOv8n a ONNX + convertir a TensorRT en Jetson
- [x] Deploy y compilar en Jetson
- [x] Test en vivo con la señal 3D impresa
- [x] Defaults calibrados: `yolo_conf_thresh=0.15`, `sign_min_area_pct=0.30`

---

## 3. Detección de cruces peatonales — CALIBRADO LIVE

**Enfoque:** Nodo separado `crosswalk_detector` (NO toca image_subscriber_dl). Replica
bird-eye warp + CLAHE del lane node y aplica frequency analysis sobre el bird-eye 128x128.
Distingue cebra (8-20 transiciones blanco-negro/row) de líneas sólidas (~2 trans/row).

- [x] Nodo `crosswalk_detector` standalone en `traffic_detection` package
- [x] Replica `persp_matrix` + HLS + CLAHE del lane node (mismas defaults)
- [x] `cv::adaptiveThreshold` para auto-adaptar a luz cambiante (oscuro/brillante)
- [x] Frequency analysis (transiciones/row) + density check
- [x] Confirmación temporal (3 de 5 frames)
- [x] Estimación de distancia (lineal en bird-eye y) → `/traffic/crosswalk_distance`
- [x] Trigger de parada por DISTANCE en MasterSignals
- [x] Debug image `/traffic/crosswalk_debug` (256x256 binary annotated)
- [x] Picture-in-picture overlay en `signals_server` (esquina superior izq)
- [x] Test en vivo
- [x] Defaults calibrados: `trans=12, row=25, density=0.18, roi_bot=126, adaptive_c=-12`
- [x] `crosswalk_distance_target=0.12` (calibrado al ras del cruce)

---

## 4. Teleoperación

**Prioridad: MEDIA** — Obligatorio para competir (tu robot se usa como obstáculo de otros)

- [ ] Implementar nodo de teleop (joystick, control, o web)
- [ ] Verificar que funcione con el hardware actual
- [ ] Probar control remoto básico: avance, retroceso, giro

---

## 5. Carcasa

**Prioridad: OBLIGATORIA** — Sin carcasa = descalificación

- [ ] Diseñar/conseguir carcasa tipo sedán, hatchback o SUV a escala 1:10
- [ ] Verificar dimensiones finales: max 45x25x25 cm (toldo), max 45 cm con sensores
- [ ] Cámara puede ir sobre el toldo, LiDAR y demás dentro de la carcasa
- [ ] Verificar que el robot parezca un auto real a escala

---

## 6. Poster A1

**Prioridad: OBLIGATORIA** — Sin poster no se puede competir en ninguna prueba

- [ ] Preparar poster A1 con: descripción del equipo, hardware, métodos, resultados
- [ ] Imprimir antes de la competencia

---

## Resumen de impacto

| Pendiente | Sin implementar | Con implementar |
|-----------|----------------|-----------------|
| Direccionales | -1m por rebase (P2/P3), sin recompensa P1 | Elimina penalizaciones, -5s recompensa |
| Señales ALTO | P1 = 0 puntos | Hasta 50 puntos x1.0 |
| Cruces peatonales | P1 = 0 puntos | Necesario junto con ALTO para aprobar P1 |
| Teleop | No puedes competir como obstáculo | Cumples reglamento |
| Carcasa | Descalificación | Puedes competir |
| Poster | No compites | Puedes competir |
