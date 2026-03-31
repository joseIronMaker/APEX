# U-Net Lane Detection — Entrenamiento

## Que es esto

Red neuronal U-Net que segmenta lineas de carril en vista de pajaro (bird-eye).
Entrenada con datos auto-etiquetados por el detector clasico de APEX.

- **Input**: imagen grayscale 128x128 (bird-eye, CLAHE)
- **Output**: mascara 128x128 con 3 clases (0=fondo, 1=linea_izq, 2=linea_der)
- **Modelo**: ~1.9M parametros, <5ms en Jetson Orin Nano con TensorRT FP16

## Compatibilidad con APEX

El modelo exportado (.onnx) es compatible con `unet_inference_node.py` en el robot:
- ONNX input name: `input`, shape: `[1, 1, 128, 128]` (batch, channels, H, W)
- ONNX output name: `output`, shape: `[1, 3, 128, 128]` (batch, classes, H, W)
- El nodo de inferencia hace `argmax(output, axis=0)` para obtener la mascara
- De la mascara extrae polinomios (class 1 = left, class 2 = right)
- Publica los mismos topics que el detector clasico:
  - `/lane_detection/control_ref` (Vector3: CTE, heading, curvature en [-1,1])
  - `/lane_detection/lane_state` (UInt8: 0=BOTH, 1=ONE, 2=NONE)
  - `/lane_detection/confidence` (Float32: 0.0-1.0)
- Nombre del nodo: `line_detection` (identico al clasico — Master.cpp no nota diferencia)

## Requisitos

```bash
pip install torch torchvision opencv-python numpy
```

GPU recomendada para entrenar (NVIDIA con CUDA). Sin GPU funciona pero tarda mas.

## Estructura de archivos

```
unet_training/
├── train_unet.py        # Script de entrenamiento + export ONNX + TensorRT
├── unet_model.py        # Arquitectura LaneUNet
├── README.md            # Este archivo
└── data/
    ├── images/          # 1621 imagenes bird-eye grayscale 128x128 PNG
    └── masks/           # 1621 mascaras de segmentacion 128x128 PNG
                         #   pixel=0: fondo
                         #   pixel=1: linea izquierda
                         #   pixel=2: linea derecha
```

## Como entrenar

### 1. Entrenar el modelo
```bash
cd unet_training
python train_unet.py --data_dir ./data --output_dir ./output --epochs 50 --batch 16
```

Parametros opcionales:
- `--epochs 100` — mas epocas (default: 50, early stopping a 10)
- `--batch 32` — batch size mas grande si tienes RAM (default: 16)
- `--lr 0.001` — learning rate (default: 1e-3)
- `--patience 10` — epocas sin mejora antes de parar (default: 10)
- `--no_trt` — no intentar convertir a TensorRT (si no tienes trtexec)

### 2. Output esperado
```
output/
├── unet_best.pth           # Modelo PyTorch (mejor val_loss)
├── unet_lane.onnx          # Export ONNX (para deploy)
└── unet_lane_fp16.engine   # TensorRT FP16 (solo si trtexec disponible)
```

### 3. Que esperar durante el entrenamiento
```
Device: cuda
Dataset: 1621 total (1297 train, 324 val)
Model: 1,940,019 params
Epoch   1/50  train_loss=0.XXXX  val_loss=0.XXXX  line_IoU=0.XXX  lr=1.0e-03
Epoch   2/50  ...
```

- `train_loss` y `val_loss` deben bajar
- `line_IoU` debe subir (0.0 = malo, 1.0 = perfecto, >0.7 es bueno)
- El entrenamiento para automaticamente si no mejora en 10 epocas

## Deploy en el robot (Jetson Orin Nano)

### Opcion A: Si entrenaste en otra PC (solo tienes .onnx)
```bash
# Copiar ONNX al Jetson
scp output/unet_lane.onnx jetson@192.168.1.171:~/lane_model/

# En el Jetson: convertir a TensorRT (5 min)
ssh jetson@192.168.1.171
mkdir -p ~/lane_model
/usr/src/tensorrt/bin/trtexec \
    --onnx=~/lane_model/unet_lane.onnx \
    --saveEngine=~/lane_model/unet_lane_fp16.engine \
    --fp16
```

### Opcion B: Si entrenaste en el Jetson (ya tienes .engine)
```bash
# El .engine ya esta listo, solo lanzar
```

### Lanzar inferencia
```bash
# En el Jetson:
source /opt/ros/humble/setup.bash
source ~/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash

# El nodo de inferencia esta en:
cd ~/yahboomcar_ros2_ws/yahboomcar_ws/src/lane_detection/scripts/
python3 unet_inference_node.py --ros-args \
    -p engine_path:=$HOME/lane_model/unet_lane_fp16.engine \
    -p processing_enabled:=true
```

## Datos de entrenamiento

Los datos fueron generados automaticamente por el detector clasico de APEX
(image_subscriber.cpp) mientras el robot navegaba la pista:

- **Auto-labeling C++**: el parametro `auto_label_enabled=true` en el nodo
  `line_detection` guarda 1 frame/seg usando los polinomios reales del detector
- **Imagen**: canal L (lightness) del bird-eye despues de CLAHE, resize a 128x128
- **Mascara**: polinomios `polyleft_smooth`/`polyright_smooth` dibujados como
  lineas de 7px (class 1=izq, class 2=der)
- **Filtrado manual**: se eliminaron frames donde el robot se salia de la pista

## Para recolectar mas datos

En el robot con la navegacion clasica corriendo:
```bash
ros2 param set /line_detection auto_label_enabled true   # activar
ros2 param set /line_detection auto_label_enabled false  # desactivar
```
Los datos se guardan en `~/lane_data/images/` y `~/lane_data/masks/`.
