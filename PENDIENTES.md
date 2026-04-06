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

- [ ] Conectar LEDs al Jetson (GPIO o placa Yahboom)
- [ ] Nodo ROS2 para control de LEDs (izquierda, derecha, intermitentes)
- [ ] Activar direccional izquierda antes de salir del carril (rebase)
- [ ] Activar direccional derecha al reincorporarse al carril
- [ ] Activar intermitentes al detenerse ante señal de ALTO (recompensa -5s)
- [ ] Integrar con obstacle_avoidance_server (P2/P3)

**Penalización por no tener:** -1 metro por cada cambio de carril sin señal en P2 y P3.
**Recompensa por tener:** -5 segundos en P1 al detenerse en ALTO con intermitentes.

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
