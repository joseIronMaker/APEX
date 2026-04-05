# U-Net Lane Detection — Entrenamiento

Red neuronal U-Net para segmentacion de lineas de carril en vista de pajaro (bird-eye).
Entrenada con datos auto-etiquetados por el detector clasico de APEX.

- **Input**: imagen grayscale 128x128 (bird-eye, CLAHE)
- **Output**: mascara 128x128 con 3 clases (0=fondo, 1=linea_izq, 2=linea_der)
- **Modelo actual**: V3 — 2.0M params, IoU 0.856, 104K imagenes (3 datasets)

## Comparativa V1 vs V2 vs V3

![Comparativa V1 vs V2 vs V3](v1_v2_v3_comparison.png)

### Rendimiento (evaluados sobre las mismas 5,798 imagenes)

| Metrica | V1 | V2 | V3 (actual) | V1→V2 | V1→V3 |
|---------|----|----|-------------|--------|--------|
| Mean IoU | 0.377 | 0.769 | **0.856** | +104% | **+127%** |
| Left IoU | 0.377 | 0.817 | **0.902** | | |
| Right IoU | 0.377 | 0.722 | **0.810** | | |

### Velocidad

| Metrica | V1 | V2 | V3 |
|---------|----|----|-----|
| Latencia (CUDA) | 2.03ms | 2.08ms | Pendiente (benchmark en Jetson) |
| FPS | 494 | 480 | Pendiente |
| Parametros | 1,942,323 | 1,959,065 | 1,964,233 |

### Arquitectura

| | V1 | V2 | V3 |
|---|---|---|---|
| Base | U-Net vanilla | U-Net + 1 AG + Deep Supervision | U-Net + 3 AG + Deep Supervision |
| Loss | CrossEntropy | Dice + CrossEntropy | Focal Tversky + CrossEntropy |
| Optimizer | Adam + ReduceLROnPlateau | AdamW + Cosine Warmup | AdamW + Cosine Warmup |
| Best model by | val_loss | mean_IoU | mean_IoU |
| Gradient clipping | No | Si (max_norm=1.0) | Si (max_norm=1.0) |
| Dropout | No | Bottleneck + skip | Solo bottleneck |

### Dataset

| | V1 | V2 | V3 |
|---|---|---|---|
| Imagenes originales | ~1,600 | 2,832 (2 datasets) | 5,798 (3 datasets: bolsa+lona+sin_lineas) |
| Augmentacion | Ninguna offline | Espejo + 8 variaciones de luz | Espejo + 8 variaciones de luz |
| Total imagenes | ~1,600 | 50,976 | 104,364 |
| Split | random_split (con data leak) | Por imagen base (sin data leak) | Por imagen base (sin data leak) |

### Que mejoro V2 sobre V1

1. **Dice + CE Loss**: mide overlap directo de las lineas, no pixel a pixel
2. **50K imagenes con variaciones de luz**: dark, bright, fog, noise, blur
3. **Attention Gate en nivel profundo**: filtra ruido del encoder
4. **Deep Supervision**: fuerza capas intermedias a aprender (0ms en inferencia)
5. **Cosine Warmup LR**: V1 se estancaba en epoch ~25
6. **Split sin data leak**: en V1 una imagen y su variante podian quedar en train y val

### Que cambio V3 sobre V2

1. **Focal Tversky + CE Loss**: reemplaza Dice+CE, penaliza FN 1.5x mas que FP (recall-biased para lineas finas)
2. **3 Attention Gates** (16x16, 32x32, 64x64): vs solo 1 en V2
3. **Dropout solo en bottleneck**: no en skip connections (preserva senal de lineas finas)
4. **104K imagenes de 3 datasets**: bolsa, lona, y sin lineas (negatives)
5. **Weight decay 5e-3**: mayor regularizacion

### Nota sobre evaluacion

Los IoU reportados en entrenamiento (V1=0.735, V2=0.804, V3=0.763) eran sobre
datasets de validacion diferentes. Al evaluar los 3 modelos sobre las mismas 5,798
imagenes originales, V3 es claramente el mejor (0.856 vs 0.769 vs 0.377).

### Compatibilidad

- Misma entrada/salida ONNX en las 3 versiones (compatible con unet_inference_node.py)
- Mismo tamano de modelo (~2M params)

## Estructura de archivos

```
unet_training/
├── README.md                      # Este archivo (comparativa V1 vs V2 vs V3)
├── v1_v2_v3_comparison.png        # Grafica comparativa
├── v1_vs_v2_comparison.png        # Grafica comparativa legacy
│
├── models/
│   ├── v1/                        # Modelo V1 (deprecado)
│   │   ├── README.md
│   │   ├── unet_model.py          # Arquitectura V1
│   │   ├── train_unet.py          # Entrenamiento V1
│   │   ├── unet_best.pth          # Pesos PyTorch
│   │   ├── unet_lane.onnx         # ONNX opset 11
│   │   ├── training_metrics.png
│   │   ├── model_predictions.png
│   │   ├── pred_frame498_bright.png
│   │   └── class_metrics.png
│   ├── v2/                        # Modelo V2
│   │   ├── README.md
│   │   ├── unet_model_v2.py       # Arquitectura V2
│   │   ├── train_unet_v2.py       # Entrenamiento V2
│   │   ├── unet_inference_node.py # Nodo ROS2 de inferencia
│   │   ├── unet_v2_best.pth       # Pesos PyTorch
│   │   ├── unet_v2_lane.onnx      # ONNX opset 18
│   │   ├── training_metrics.png
│   │   ├── model_predictions.png
│   │   └── pred_bright_sample.png
│   └── v3/                        # Modelo V3 (actual)
│       ├── unet_model_v3.py       # Arquitectura V3 (3 AG + bottleneck dropout)
│       ├── train_unet_v3.py       # Entrenamiento V3
│       └── output/
│           ├── unet_v3_best.pth   # Pesos PyTorch
│           └── unet_v3_lane.onnx  # ONNX opset 18
│
├── tools/
│   ├── augment_dataset.py         # Augmentacion offline (espejo + luz)
│   ├── evaluate_v2.py             # Evaluacion y graficas comparativas
│   ├── label_reviewer.py          # QC tool web para revisar/limpiar datos
│   └── birdeye.py                 # Transformacion perspectiva -> bird-eye
│
├── data/                          # Dataset completo (originales + augmentados)
│   ├── images/                    # 104,364 imagenes bird-eye 128x128
│   └── masks/                     # 104,364 mascaras (0=fondo, 1=izq, 2=der)
├── data_full/                     # Datasets originales sin mezclar
│   ├── data_bolsa/                # 2,726 imgs
│   ├── data_lona/                 # 2,522 imgs
│   └── data_without_lanes/        # 550 imgs (negativos)
├── data_1/                        # Dataset original 1 (backup, 1,512 imgs)
└── data_2/                        # Dataset original 2 (backup, 1,320 imgs)
```

## Quick start

### Entrenar V3 desde cero

```bash
# 1. Revisar/limpiar datos (web UI en localhost:8090)
python tools/label_reviewer.py ./data

# 2. Augmentar dataset (espejo + variaciones de luz)
python tools/augment_dataset.py --data_dir ./data

# 3. Entrenar
cd models/v3
python train_unet_v3.py --data_dir ../../data --epochs 80 --batch 16 --no_trt
```

### Deploy en Jetson Orin Nano

```bash
# Copiar ONNX
scp models/v3/output/unet_v3_lane.onnx jetson@192.168.1.171:~/lane_model/

# Convertir a TensorRT FP16 (en el Jetson)
trtexec --onnx=unet_v3_lane.onnx --saveEngine=unet_v3_lane_fp16.engine --fp16

# Lanzar nodo ROS2
python3 unet_inference_node.py --ros-args \
    -p engine_path:=$HOME/lane_model/unet_v3_lane_fp16.engine
```

## Compatibilidad con APEX

El ONNX es compatible con `unet_inference_node.py`:
- Input name: `input`, shape: `[1, 1, 128, 128]`
- Output name: `output`, shape: `[1, 3, 128, 128]`
- El nodo hace `argmax(output, axis=0)` -> mascara -> polinomios -> control
- Publica los mismos topics que el detector clasico:
  - `/lane_detection/control_ref` (Vector3: CTE, heading, curvature en [-1,1])
  - `/lane_detection/lane_state` (UInt8: 0=BOTH, 1=ONE, 2=NONE)
  - `/lane_detection/confidence` (Float32: 0.0-1.0)
- Nombre del nodo: `line_detection` (Master.cpp no nota diferencia)

## Datos de entrenamiento

Generados automaticamente por el detector clasico de APEX (`auto_label_enabled=true`).
Para recolectar mas datos en el robot:

```bash
ros2 param set /line_detection auto_label_enabled true   # activar
ros2 param set /line_detection auto_label_enabled false  # desactivar
```

Los datos se guardan en `~/lane_data/images/` y `~/lane_data/masks/`.

## Requisitos

```bash
pip install torch torchvision opencv-python numpy matplotlib onnx
```

GPU recomendada para entrenar (NVIDIA con CUDA). Sin GPU funciona pero tarda mas.
