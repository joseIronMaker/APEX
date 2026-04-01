# U-Net V1 — Lane Detection

## Arquitectura

LaneUNet vanilla: encoder 4 niveles + bottleneck + decoder con skip connections.

- **Input**: 1x128x128 (grayscale bird-eye)
- **Output**: 3x128x128 (background, left_line, right_line)
- **Params**: 1,942,323 (~1.9M)
- **Latencia**: ~2.03ms en CUDA (494 FPS)

## Resultados

| Metrica | Valor |
|---------|-------|
| Mean IoU | 0.735 |
| Dataset | ~1,600 imagenes |
| Loss | CrossEntropy (weights: bg=0.1, lines=1.0) |
| Optimizer | Adam, lr=1e-3, ReduceLROnPlateau |
| Early stop | Epoch ~50 |
| Best by | val_loss |

## Limitaciones

- Lineas ruidosas/irregulares en las predicciones
- Falla con brillo alto (frame 498)
- Solo CrossEntropy — suboptimo para estructuras delgadas
- Dataset pequeno sin variaciones de iluminacion
- Superado por V2 en precision (+9.4% IoU) con casi misma velocidad

## Archivos

```
unet_best.pth             # Pesos PyTorch
unet_lane.onnx            # Export ONNX (opset 11)
training_metrics.png       # Curvas de entrenamiento
model_predictions.png      # Predicciones visuales
pred_frame498_bright.png   # Frame problematico con brillo
class_metrics.png          # Metricas por clase
```

## Entrenamiento

```bash
python train_unet.py --data_dir ./data --output_dir ./models/v1 --epochs 50 --batch 16
```

## Codigo fuente

- Modelo: `unet_model.py`
- Training: `train_unet.py`
