# Pendientes para TMR 2026 — AutoModelCar

## Estado actual del sistema

| Prueba | Estado | Peso |
|--------|--------|------|
| P1: Señales de tránsito | EN PROGRESO (código listo, falta deploy+test) | x1.0 |
| P2: Obstáculos estáticos | FUNCIONAL (faltan direccionales) | x1.5 |
| P3: Obstáculos en movimiento | FUNCIONAL (faltan direccionales) | x2.0 |
| P4: Estacionamiento | LISTA | x1.0 |

---

## 1. Direccionales (LEDs intermitentes)

**Prioridad: ALTA** — Afecta P1, P2 y P3

- [x] Conectar 4 LEDs ámbar al Arduino Nano (D2..D5) y Arduino a USB del Jetson
- [x] Firmware Arduino: protocolo UART 115200 (L/R/H/0), parpadeo no bloqueante 500ms
- [x] Nodo ROS2 `direccionales_node.py`: subscribe `/direccionales/cmd` (UInt8 0/1/2/3), bridge a serial, auto-reconnect
- [x] `MasterSignals`: HAZARD durante APPROACHING+WAITING (Prueba 1 stop sign / cruces) → recompensa -5s
- [x] `MasterObstacles`: L/R según dirección CW/CCW al entrar PASSING/RETURNING (P2/P3)
- [x] Integrado en los 3 launch files (signals_dl, obstacles classical, obstacles_dl)
- [ ] Test en vivo: enviar `/direccionales/cmd` y verificar parpadeo de LEDs
- [ ] Test en vivo P1: comprobar HAZARD al detenerse en stop sign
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

## 2. Detección de señales de ALTO — IMPLEMENTADO

**Enfoque:** YOLOv8n pre-entrenado COCO (clase 11 = stop sign), TensorRT FP16

- [x] YoloEngine C++ con TensorRT (yolo_engine.hpp/cpp)
- [x] Filtro por clase 11 + NMS + confianza configurable
- [x] Confirmación temporal (3 de 5 frames)
- [ ] Exportar YOLOv8n a ONNX (`yolo export model=yolov8n.pt format=onnx imgsz=320`)
- [ ] Convertir a TensorRT en Jetson (`trtexec --onnx --fp16`)
- [ ] Deploy y compilar en Jetson
- [ ] Test en vivo con la señal 3D impresa
- [ ] Tunear yolo_conf_thresh y sign_min_area_pct

---

## 3. Detección de cruces peatonales — IMPLEMENTADO

**Enfoque:** Classical CV (threshold blanco + row projection + peak counting), 100% CPU

- [x] Binary threshold white on black
- [x] Row projection: contar pixeles blancos por fila
- [x] Detectar bandas horizontales (stripes) con ancho minimo
- [x] Confirmar >= 3 stripes = crosswalk
- [x] Confirmación temporal (3 de 5 frames)
- [ ] Deploy y compilar en Jetson
- [ ] Test en vivo con cinta blanca
- [ ] Tunear white_thresh, stripe_min_white_pct, ROI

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
