# U-Net V2 — Lane Detection (modelo actual)

## Arquitectura

LaneUNetV2: U-Net + Attention Gate en nivel profundo (16x16) + Deep Supervision.

- **Input**: 1x128x128 (grayscale bird-eye)
- **Output**: 3x128x128 (background, left_line, right_line)
- **Params**: 1,959,065 (~2.0M)
- **Latencia**: ~2.08ms en CUDA (480 FPS)

## Resultados

| Metrica | Valor |
|---------|-------|
| Mean IoU | **0.804** |
| Left IoU | 0.803 |
| Right IoU | 0.804 |
| Early stop | Epoch 57/80 |

## Detalles de arquitectura

- **Attention Gate** en el skip connection del nivel 4 (16x16). Filtra features irrelevantes del encoder antes de concatenar con el decoder
- **Deep Supervision** en decoder niveles 2 y 3. Auxiliary losses que fuerzan capas intermedias a aprender. Se desactivan en inferencia (0ms extra)
- **Dice + CE Loss**: Dice mide overlap directo de las lineas. CE da estabilidad en epochs tempranos. Combinacion 50/50
- **AdamW + Cosine Warmup**: 5 epochs de warmup lineal, luego cosine decay. Sin plateau prematuro
- **Gradient clipping**: max_norm=1.0 para estabilidad con Dice Loss
- **Best model por IoU**: guarda el mejor modelo segun mean_IoU, no val_loss

## Dataset

50,976 imagenes generadas en 2 pasos desde 2,832 originales:

1. **Espejo horizontal** con swap left/right labels (x2) = 5,664
2. **8 variaciones de luz** sobre todas (x9) = 50,976

| Variacion | Simula |
|-----------|--------|
| dark (brillo 0.6) | Tunel, noche |
| bright (brillo 1.4) | Sol directo |
| lowcon (contraste 0.6) | Neblina |
| highcon (contraste 1.4) | Sombras duras |
| gdark (gamma 1.5) | Subexposicion |
| gbright (gamma 0.7) | Sobreexposicion |
| noise (sigma 15) | Ruido de sensor |
| blur (k=3) | Vibracion, lente sucio |

Split: 80% train / 20% val agrupado por imagen base (sin data leak).

## Archivos

```
unet_v2_best.pth           # Pesos PyTorch
unet_v2_lane.onnx          # Export ONNX (opset 18)
training_metrics.png        # Curvas de entrenamiento
model_predictions.png       # Predicciones visuales
pred_bright_sample.png      # Frame con brillo alto
```

## Entrenamiento

```bash
# 1. Augmentar dataset (si no esta hecho)
python augment_dataset.py --data_dir ./data

# 2. Entrenar
python train_unet_v2.py --data_dir ./data --output_dir ./models/v2 --epochs 80 --batch 16 --no_trt
```

## Deploy en Jetson Orin Nano

```bash
# Copiar ONNX al Jetson
scp models/v2/unet_v2_lane.onnx jetson@192.168.1.171:~/lane_model/

# Convertir a TensorRT FP16
trtexec --onnx=unet_v2_lane.onnx --saveEngine=unet_v2_lane_fp16.engine --fp16

# Lanzar inferencia
python3 unet_inference_node.py --ros-args \
    -p engine_path:=$HOME/lane_model/unet_v2_lane_fp16.engine
```

## Codigo fuente

- Modelo: `unet_model_v2.py`
- Training: `train_unet_v2.py`
- Augmentacion: `augment_dataset.py`
- Evaluacion: `evaluate_v2.py`
