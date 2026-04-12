# Crosswalk Detector — Status (2026-04-11)

Detector de **cruce de cebra** con bounding box, NO segmentación.
Independiente de U-Net lanes pero usa el mismo input (128×128 bird-eye grayscale).

---

## Objetivo

Modelo DL chico que toma el bird-eye 128×128 (mismo que ya procesa
`image_subscriber_dl` para lanes) y devuelve un bbox que encierra la zona
de franjas de cebra. Sustituye al eventual reemplazo de
`crosswalk_detector.cpp` por un clasificador más robusto + bbox (el clásico
hoy solo da yes/no + distancia, sin bbox).

---

## Estrategia elegida (evaluada y descartadas alternativas)

| Modelo | Descartado porque |
|---|---|
| U-Net segmentación | Overkill — no necesito pixels por franja, solo el encierre |
| YOLOv8n / YOLOv5n | Overkill — diseñado para multi-clase multi-instancia |
| MobileNetV3 + head | Pretrain ImageNet (RGB) no ayuda con gris bird-eye |
| Heatmap CenterNet | Complejo sin ganancia en single-instance |

**Ganadora: Tiny CNN regresora de bbox single-class single-instance**

```
Input  1×128×128
  Conv16 3x3 + BN + ReLU + MaxPool   → 16×64×64
  Conv32 3x3 + BN + ReLU + MaxPool   → 32×32×32
  Conv64 3x3 + BN + ReLU + MaxPool   → 64×16×16
  Conv128 3x3 + BN + ReLU + MaxPool  → 128×8×8
  GlobalAvgPool                       → 128
  FC → 5   [conf, cx, cy, w, h]      (sigmoid en todos)
```

- ~200k params, <1 MB FP32
- Loss: `BCE(conf) + 1[conf>0.5] · SmoothL1(bbox)`
- Latencia estimada Jetson TRT FP16: 0.2–0.4 ms (más rápido que U-Net lanes)
- Entrenamiento: ~5 min CPU, ~30 s GPU

---

## Estructura de carpetas

```
/home/jose/APEX/crosswalk_training/
├── README.md                          ← este archivo
├── data/
│   ├── images/      *.png  128×128 gray (hardlinks desde unet_training/data)
│   └── labels/      *.txt  "conf cx cy w h" normalizado 0-1
├── tools/
│   ├── auto_label_crosswalk.py        ← pseudo-labels del detector clásico
│   └── bbox_reviewer.py               ← visualizador/editor web (:8091)
└── models/                            ← (vacío, salida de entrenamiento)
```

Las imágenes son **hardlinks** de `/home/jose/APEX/unet_training/data/images`
(614 originales). Borrar en una carpeta no afecta la otra — las 614 originales
siguen intactas como backup.

---

## Estado de los datos

- **614** originales (unet_training/data/images, sin tocar)
- **441** tras primer review con `bbox_reviewer.py`
  - **440 positivos**, **1 negativo**
- **Desbalanceado** — falta colectar negativos para entrenar

### Labels

Formato por imagen: un `.txt` con una línea de 5 floats normalizados 0-1:

```
conf cx cy w h
```

- `conf=1.0` → hay crosswalk, bbox válido
- `conf=0.0` → no hay crosswalk, bbox ignorado

---

## Tools

### `auto_label_crosswalk.py`

Replica en Python la lógica del detector clásico C++
(`traffic_detection/src/crosswalk_detector.cpp`). Para cada imagen 128×128:

1. Adaptive threshold gaussiano (block=25, C=-12)
2. Morphological open 3×3
3. Por fila en ROI `[20-126, 10-118]`, cuenta transiciones
4. Si `transitions > 12` en ≥ `25` filas y densidad `> 0.18` → positivo
5. Extrae bbox de los pixels blancos en filas high-freq

Parámetros (calibrados 2026-04-08):
```
trans_thresh=12  row_thresh=25  density_thresh=0.18
roi=[20-126, 10-118]  adaptive_block=25  adaptive_c=-12
```

Uso:
```bash
python3 crosswalk_training/tools/auto_label_crosswalk.py
# agregar --force para sobreescribir labels existentes
```

Primera corrida: 614 → 311 pos / 303 neg (50.7% positivos).
Muchos "neg" eran falsos negativos del clásico (confirmado en review manual).

### `bbox_reviewer.py`

Web UI de revisión/edición. **Puerto 8091** (no choca con label_reviewer en 8090).

```bash
python3 crosswalk_training/tools/bbox_reviewer.py
# http://localhost:8091
```

Features:
- Filtros: All / Positives / Negatives
- Ver imagen 512×512 (upscale 4×) con bbox amarillo
- Keys: `←→` nav · `P` pos · `N` neg · `D` del · `F` filter · `G` jump
- **Click-drag sobre imagen** → redibuja bbox y auto-guarda
- `Mark POS` reintenta auto-detect; si falla pone placeholder central (hay que click-drag)

---

## Pipeline del detector clásico (referencia)

Archivo: `/home/jose/APEX/yahboomcar_ros2_ws/yahboomcar_ws/src/traffic_detection/src/crosswalk_detector.cpp`

Subscribe: `/ascamera_hp60c/camera_publisher/rgb0/image`
Publica:
- `/traffic/crosswalk` (Bool)
- `/traffic/crosswalk_distance` (Float32)
- `/traffic/crosswalk_debug` (Image)

Pipeline interno:
```
BGR 320x240 → warpPerspective (bird-eye) → HLS → L → CLAHE → resize 128x128
  → adaptiveThreshold + morphOpen → frequency+density analysis (filas)
```

El preprocesamiento hasta el 128×128 gris es **idéntico al lane node**, por eso
las imágenes guardadas de lanes sirven directo como input del crosswalk model.

---

## Pendiente (orden sugerido)

1. **Revisar bbox placeholders** en el reviewer
   - Muchos de los 440 pos tienen bbox colocado por defecto (centro), porque
     `Mark POS` no pudo auto-detectar. Click-drag para corregirlos.
   - Si no se corrigen, el modelo aprende bbox aleatorios → garbage.

2. **Colectar negativos** (~200-300)
   - Grabar bagfile recorriendo track 5-10 min SIN crosswalks
   - Extraer frames bird-eye 128×128 (mismo pipeline que `image_subscriber_dl`)
   - Agregar a `data/images/` con label `0.0 0 0 0 0`
   - Evita que el modelo colapse a "siempre positivo"

3. **Escribir `train_crosswalk_detector.py`**
   - PyTorch, arquitectura de arriba
   - Split 80/10/10 train/val/test estratificado pos/neg
   - Augmentación online: shift ±15 px, flip horizontal, brillo ±20%, ruido gauss σ=5
   - **NO rotación** — deforma el axis-aligned bbox
   - Loss: BCE(conf) + λ·SmoothL1(bbox | conf>0.5), λ=2.0
   - Early stopping en val_loss paciencia 5
   - Guardar `best.pt` en `models/`

4. **Export ONNX → TensorRT**
   - `torch.onnx.export(..., opset=13, dynamic_axes=None)` (fija batch=1)
   - `trtexec --onnx=model.onnx --saveEngine=model.engine --fp16`
   - Copiar al Jetson en el mismo path que el modelo de lanes

5. **Node ROS C++** (`crosswalk_detector_dl`)
   - Subscribe al mismo input 128×128 gris que `image_subscriber_dl`
   - TRT inferencia → publica `/traffic/crosswalk_bbox` (Float32MultiArray [cx,cy,w,h])
   - Correr en paralelo al clásico durante validación; cambiar cuando ganamos

6. **Comparar en vivo** DL vs clásico
   - Métricas: tasa de detección, precisión distancia, robustez a iluminación

---

## Comandos útiles

```bash
# Generar/regenerar labels automáticos
python3 /home/jose/APEX/crosswalk_training/tools/auto_label_crosswalk.py --force

# Abrir revisor
python3 /home/jose/APEX/crosswalk_training/tools/bbox_reviewer.py
# → http://localhost:8091

# Contar pos/neg actual
python3 -c "
import os
d='/home/jose/APEX/crosswalk_training/data/labels'
pos=neg=0
for f in os.listdir(d):
    with open(os.path.join(d,f)) as fp: conf=float(fp.readline().split()[0])
    if conf>0: pos+=1
    else: neg+=1
print(f'pos={pos} neg={neg} total={pos+neg}')
"
```

---

## Notas de diseño

- **Por qué no rotar en augmentación**: el bbox axis-aligned rotado ya no
  encierra el objeto correctamente. Si se quisiera rotar, habría que usar
  *rotated bbox* (5 valores: cx, cy, w, h, theta) y esa complicación no vale
  la pena para un track donde la cámara ve el crosswalk casi siempre
  frontal.
- **Por qué sigmoid en todos los outputs**: mantiene salidas en [0,1] y
  evita que el modelo prediga coordenadas fuera de la imagen.
- **Por qué loss condicional en bbox**: si no hay crosswalk (conf<0.5) los
  valores de cx/cy/w/h son irrelevantes y no deben penalizar.
- **Por qué NO usar pretrained weights**: el dominio (gris bird-eye 128)
  es tan distinto de ImageNet (RGB natural 224) que pretrain no acelera.
  Entrenar desde cero es de hecho más limpio.
