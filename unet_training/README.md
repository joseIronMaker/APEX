# U-Net Lane Detection — Entrenamiento

Red neuronal U-Net para segmentacion de lineas de carril en vista de pajaro (bird-eye).
Entrenada con datos auto-etiquetados por el detector clasico de APEX.

- **Input**: imagen grayscale 128x128 (bird-eye, CLAHE)
- **Output**: mascara 128x128 con 3 clases (0=fondo, 1=linea_izq, 2=linea_der)
- **Modelo actual**: V2 — 2.0M params, ~2ms en CUDA, IoU 0.804

## Comparativa V1 vs V2

![Comparativa V1 vs V2](v1_vs_v2_comparison.png)

### Rendimiento

| Metrica | V1 | V2 (actual) | Cambio |
|---------|----|----|--------|
| Mean IoU | 0.735 | **0.804** | **+9.4%** |
| Left IoU | -- | 0.803 | |
| Right IoU | -- | 0.804 | |

### Velocidad

| Metrica | V1 | V2 (actual) | Cambio |
|---------|----|----|--------|
| Latencia (CUDA) | 2.03ms | 2.08ms | +2.9% |
| FPS | 494 | 480 | |
| Parametros | 1,942,323 | 1,959,065 | +17K |

### Arquitectura

| | V1 | V2 |
|---|---|---|
| Base | U-Net vanilla | U-Net + Attention Gate + Deep Supervision |
| Loss | CrossEntropy | Dice + CrossEntropy |
| Optimizer | Adam + ReduceLROnPlateau | AdamW + Cosine Warmup |
| Best model by | val_loss | mean_IoU |
| Gradient clipping | No | Si (max_norm=1.0) |

### Dataset

| | V1 | V2 |
|---|---|---|
| Imagenes originales | ~1,600 | 2,832 (2 datasets limpios) |
| Augmentacion | Ninguna offline | Espejo + 8 variaciones de luz |
| Total imagenes | ~1,600 | 50,976 |
| Split | random_split (con data leak) | Por imagen base (sin data leak) |

### Que mejoro V2

1. **Dice + CE Loss**: mide overlap directo de las lineas, no pixel a pixel. Las lineas son ~2-3% de los pixels, CE sola permite "ignorarlas parcialmente"
2. **50K imagenes con variaciones de luz**: dark, bright, fog, noise, blur. V1 fallaba con brillo alto (frame 498), V2 ya vio miles de ejemplos similares
3. **Attention Gate en nivel profundo**: filtra ruido del encoder antes de pasar al decoder, lineas mas limpias
4. **Deep Supervision**: fuerza capas intermedias a aprender (0ms en inferencia)
5. **Cosine Warmup LR**: V1 se estancaba en epoch ~25 con ReduceLROnPlateau
6. **Split sin data leak**: en V1 una imagen y su variante podian quedar en train y val, inflando el IoU

### Que NO cambio

- Misma entrada/salida ONNX (compatible con unet_inference_node.py sin cambios)
- Casi misma velocidad (+0.05ms)
- Mismo tamano de modelo (~2M params)

## Estructura de archivos

```
unet_training/
├── README.md                      # Este archivo (comparativa V1 vs V2)
├── v1_vs_v2_comparison.png        # Grafica comparativa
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
│   └── v2/                        # Modelo V2 (actual)
│       ├── README.md
│       ├── unet_model_v2.py       # Arquitectura V2
│       ├── train_unet_v2.py       # Entrenamiento V2
│       ├── unet_inference_node.py # Nodo ROS2 de inferencia
│       ├── unet_v2_best.pth       # Pesos PyTorch
│       ├── unet_v2_lane.onnx      # ONNX opset 18
│       ├── training_metrics.png
│       ├── model_predictions.png
│       └── pred_bright_sample.png
│
├── tools/
│   ├── augment_dataset.py         # Augmentacion offline (espejo + luz)
│   ├── evaluate_v2.py             # Evaluacion y graficas comparativas
│   ├── label_reviewer.py          # QC tool web para revisar/limpiar datos
│   └── birdeye.py                 # Transformacion perspectiva -> bird-eye
│
├── data/                          # Dataset completo (originales + augmentados)
│   ├── images/                    # 50,976 imagenes bird-eye 128x128
│   └── masks/                     # 50,976 mascaras (0=fondo, 1=izq, 2=der)
├── data_1/                        # Dataset original 1 (backup, 1,512 imgs)
└── data_2/                        # Dataset original 2 (backup, 1,320 imgs)
```

## Quick start

### Entrenar V2 desde cero

```bash
# 1. Revisar/limpiar datos (web UI en localhost:8090)
python tools/label_reviewer.py ./data

# 2. Augmentar dataset (espejo + variaciones de luz)
python tools/augment_dataset.py --data_dir ./data

# 3. Entrenar
cd models/v2
python train_unet_v2.py --data_dir ../../data --output_dir . --epochs 80 --batch 16 --no_trt

# 4. Evaluar y comparar con V1
cd ../..
python tools/evaluate_v2.py
```

### Deploy en Jetson Orin Nano

```bash
# Copiar ONNX
scp models/v2/unet_v2_lane.onnx jetson@192.168.0.187:~/lane_model/

# Convertir a TensorRT FP16 (en el Jetson)
trtexec --onnx=unet_v2_lane.onnx --saveEngine=unet_v2_lane_fp16.engine --fp16

# Lanzar nodo ROS2
python3 unet_inference_node.py --ros-args \
    -p engine_path:=$HOME/lane_model/unet_v2_lane_fp16.engine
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
